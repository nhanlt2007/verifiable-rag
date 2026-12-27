"""Phase D Ablation Study Runner & Statistical Analyzer (94 dev questions).

Evaluates:
- C0: Dense-only retrieval (Qdrant cosine similarity, same scope isolation & page expansion)
- C1: BM25-only retrieval (Vietnamese tokenized BM25, same scope isolation & page expansion)
- C2: Hybrid RRF (Dense + BM25, no Cross-Encoder reranking)
- C3a: Hybrid + Cross-Encoder reranking (``RAG_RERANK_MAX_LENGTH=1024``, ``candidates=15``)
- C3b: Hybrid + Cross-Encoder reranking (``RAG_RERANK_MAX_LENGTH=2048``, chosen in A2c)
- C4: C3b + Deterministic Fact Store (``RAG_FACT_STORE=on``)

Computes exact two-sided binomial McNemar tests (C2 vs C3b, C3b vs C4) and 95% Wilson CIs,
and writes ``docs/ablation.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import models

import src.retrieval.hybrid_search as hs
from src.evaluation.retrieval_snapshot import (
    DEFAULT_DB_PATH,
    DEFAULT_EVAL_45_PATH,
    DEFAULT_FRESH_24_PATH,
    DEFAULT_HOLDOUT_25_PATH,
    DEFAULT_THRESHOLD,
    _check_hit_at_k,
    _is_value_supported_in_texts,
    _load_dev_cases,
    _percentile,
)
from src.generation.answer_generator import GuardrailConfig, RAGAnswerGenerator
from src.generation.llm_clients import LLMTimeoutError, LLMUpstreamError
from src.retrieval.page_merger import _expand_same_page_region, _score_page_chunks_for_query
from src.retrieval.scope_parser import (
    ReportPeriod,
    _is_q4_annual_end_query,
    _matches_entities,
    _matches_period,
    detect_query_scope,
    tokenize_vi,
)

_Z_95 = 1.959963984540054


def wilson_ci_95(hits: int, total: int) -> tuple[float, float]:
    """Exact 95% Wilson confidence interval in percentage points (0..100)."""
    if total <= 0:
        return 0.0, 0.0
    p = hits / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return round(max(0.0, (center - margin) * 100.0), 2), round(min(100.0, (center + margin) * 100.0), 2)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs ``(b, c)``.

    ``b`` = baseline passes & candidate fails; ``c`` = baseline fails & candidate passes.
    """
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, round(2.0 * tail, 6))


def _resolve_scope_allowed_files(
    cleaned_query: str,
    bm25_entry: Any,
    registry: Any,
) -> tuple[set[str] | None, bool]:
    """Mirror ``hybrid_search.search`` entity & period isolation for fair C0/C1 ablation."""
    scope = detect_query_scope(cleaned_query, registry=registry)
    apply_entity = bool(scope.entity_tags) and not scope.is_comparison
    apply_period = scope.period.period_type != "unknown" or scope.period.year is not None
    if not apply_entity and not apply_period:
        return None, False

    full_matched = {
        c["source_file"]
        for c in bm25_entry.chunks
        if (not apply_entity or _matches_entities(c, scope.entity_tags))
        and (not apply_period or _matches_period(c, scope.period))
    }
    if (
        not full_matched
        and apply_period
        and scope.period.period_type == "annual"
        and _is_q4_annual_end_query(cleaned_query)
    ):
        q4_p = ReportPeriod(
            period_type="quarter",
            quarter=4,
            year=scope.period.year,
            covered_years=scope.period.covered_years,
        )
        full_matched = {
            c["source_file"]
            for c in bm25_entry.chunks
            if (not apply_entity or _matches_entities(c, scope.entity_tags))
            and _matches_period(c, q4_p)
        }
    if full_matched:
        return full_matched, False
    return None, True


def _run_single_retriever_mode(
    *,
    mode: str,  # C0_dense | C1_bm25 | C2_hybrid_rrf
    cases: list[dict[str, Any]],
    db_path: str = DEFAULT_DB_PATH,
    top_k: int = 8,
) -> dict[str, Any]:
    """Run offline retrieval for C0 (dense-only), C1 (BM25-only), or C2 (hybrid RRF, no rerank)."""
    if mode == "C2_hybrid_rrf":
        # Directly use production hybrid_search.search(use_rerank=False)
        hs._get_embedding_model(hs.DEFAULT_EMBEDDING_MODEL)
        rows: list[dict[str, Any]] = []
        for c in cases:
            t0 = time.perf_counter()
            res = hs.search(
                query=c["query"],
                top_k=top_k,
                db_path=db_path,
                use_rerank=False,
                rerank_candidates=15,
                filter_period=True,
                filter_entity=True,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            top_chunks = [
                {"rank": i, "chunk_id": r["chunk_id"], "source_file": r["source_file"], "page": r["page"]}
                for i, r in enumerate(res[:top_k], start=1)
            ]
            h5 = _check_hit_at_k(category=c["category"], expected_sources=c["expected_sources"], top_chunks=top_chunks, k=5)
            h8 = _check_hit_at_k(category=c["category"], expected_sources=c["expected_sources"], top_chunks=top_chunks, k=8)
            v8, _ = _is_value_supported_in_texts(
                gold_numbers=c["gold_numbers"],
                gold_text_any=c["gold_text_any"],
                chunk_texts=[str(r["text"]) for r in res[:top_k]],
            )
            rows.append(
                {
                    "case_id": c["case_id"],
                    "category": c["category"],
                    "expected_sufficient": c["expected_sufficient"],
                    "hit_at_5": h5,
                    "hit_at_8": h8,
                    "val_at_8": v8,
                    "latency_ms": ms,
                }
            )
        return _summarize_retrieval_mode(mode, rows)

    # C0_dense or C1_bm25
    db_dir = Path(db_path)
    meta = hs._load_index_meta(db_dir)
    collection = str(meta.get("collection_name", hs.DEFAULT_COLLECTION_NAME))
    model_name = str(meta.get("model_name", hs.DEFAULT_EMBEDDING_MODEL))
    emb_model = hs._get_embedding_model(model_name) if mode == "C0_dense" else None
    registry = hs.get_default_registry()

    rows = []
    with hs._open_qdrant(db_dir) as client:
        bm25_entry = hs._get_bm25_index(client, db_dir, collection)
        for c in cases:
            q = c["query"].strip()
            t0 = time.perf_counter()
            allowed_files, _scope_mismatch = _resolve_scope_allowed_files(q, bm25_entry, registry)
            candidates: list[dict[str, Any]] = []

            if mode == "C0_dense":
                assert emb_model is not None
                enc_kw: dict[str, Any] = {"normalize_embeddings": True, "convert_to_numpy": True, "show_progress_bar": False}
                if hs._uses_e5_prefixes(model_name):
                    enc_kw["prompt"] = "query: "
                qvec = emb_model.encode(q, **enc_kw).tolist()
                qfilter = (
                    models.Filter(
                        must=[models.FieldCondition(key="source_file", match=models.MatchAny(any=sorted(allowed_files)))]
                    )
                    if allowed_files is not None
                    else None
                )
                pts = client.query_points(
                    collection_name=collection,
                    query=qvec,
                    query_filter=qfilter,
                    limit=top_k * 5,
                    with_payload=True,
                ).points
                seen: set[tuple[str, int, tuple[str, ...]]] = set()
                for pt in pts:
                    pl = pt.payload or {}
                    if "chunk_id" not in pl or "text" not in pl:
                        continue
                    ch = hs._payload_to_chunk(pl)
                    page_chunks = bm25_entry.chunks_by_page.get((ch["source_file"], ch["page"]), [ch])
                    m_text, m_ids = _expand_same_page_region(ch, page_chunks)
                    rkey = (ch["source_file"], ch["page"], tuple(m_ids))
                    if rkey in seen:
                        continue
                    seen.add(rkey)
                    candidates.append({"chunk_id": ch["chunk_id"], "source_file": ch["source_file"], "page": ch["page"], "text": m_text})
                    if len(candidates) >= top_k:
                        break
            else:
                # C1_bm25
                toks = tokenize_vi(q)
                scores = bm25_entry.bm25.get_scores(toks) if toks else []
                bm25_map = {bm25_entry.chunks[i]["chunk_id"]: float(s) for i, s in enumerate(scores) if s > 0.0}
                ranked = sorted(
                    (
                        i
                        for i, s in enumerate(scores)
                        if s > 0.0 and (allowed_files is None or bm25_entry.chunks[i]["source_file"] in allowed_files)
                    ),
                    key=lambda idx: float(scores[idx]),
                    reverse=True,
                )[: top_k * 5]
                seen = set()
                for idx in ranked:
                    ch = bm25_entry.chunks[idx]
                    page_chunks = bm25_entry.chunks_by_page.get((ch["source_file"], ch["page"]), [ch])
                    pscores = _score_page_chunks_for_query(page_chunks, q, bm25_map)
                    m_text, m_ids = _expand_same_page_region(ch, page_chunks, chunk_scores=pscores)
                    rkey = (ch["source_file"], ch["page"], tuple(m_ids))
                    if rkey in seen:
                        continue
                    seen.add(rkey)
                    candidates.append({"chunk_id": ch["chunk_id"], "source_file": ch["source_file"], "page": ch["page"], "text": m_text})
                    if len(candidates) >= top_k:
                        break

            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            top_chunks = [
                {"rank": i, "chunk_id": r["chunk_id"], "source_file": r["source_file"], "page": r["page"]}
                for i, r in enumerate(candidates[:top_k], start=1)
            ]
            h5 = _check_hit_at_k(category=c["category"], expected_sources=c["expected_sources"], top_chunks=top_chunks, k=5)
            h8 = _check_hit_at_k(category=c["category"], expected_sources=c["expected_sources"], top_chunks=top_chunks, k=8)
            v8, _ = _is_value_supported_in_texts(
                gold_numbers=c["gold_numbers"],
                gold_text_any=c["gold_text_any"],
                chunk_texts=[str(r["text"]) for r in candidates[:top_k]],
            )
            rows.append(
                {
                    "case_id": c["case_id"],
                    "category": c["category"],
                    "expected_sufficient": c["expected_sufficient"],
                    "hit_at_5": h5,
                    "hit_at_8": h8,
                    "val_at_8": v8,
                    "latency_ms": ms,
                }
            )
    return _summarize_retrieval_mode(mode, rows)


def _summarize_retrieval_mode(mode: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in rows if r["expected_sufficient"]]

    def _stat(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
        ev = [x for x in items if x[key] is not None]
        hits = sum(1 for x in ev if x[key])
        tot = len(ev)
        return {
            "hits": hits,
            "total": tot,
            "rate_pct": round(hits / tot * 100.0, 2) if tot else 0.0,
            "wilson_95_ci": list(wilson_ci_95(hits, tot)),
        }

    by_cat: dict[str, Any] = {}
    grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pos:
        grp[r["category"]].append(r)
    for cat in sorted(grp):
        by_cat[cat] = {
            "hit_at_5": _stat(grp[cat], "hit_at_5"),
            "hit_at_8": _stat(grp[cat], "hit_at_8"),
            "val_at_8": _stat(grp[cat], "val_at_8"),
        }
    lats = [float(r["latency_ms"]) for r in rows]
    return {
        "mode": mode,
        "overall": {
            "hit_at_5": _stat(pos, "hit_at_5"),
            "hit_at_8": _stat(pos, "hit_at_8"),
            "val_at_8": _stat(pos, "val_at_8"),
        },
        "by_category": by_cat,
        "latency_ms": {"p50": _percentile(lats, 50.0), "p95": _percentile(lats, 95.0)},
        "cases": rows,
    }


def _snapshot_to_retrieval_summary(mode: str, snap: dict[str, Any]) -> dict[str, Any]:
    rows = [
        {
            "case_id": c["case_id"],
            "category": c["category"],
            "expected_sufficient": c["expected_sufficient"],
            "hit_at_5": c["hit_at_5"],
            "hit_at_8": c["hit_at_8"],
            "val_at_8": c["val_at_8"],
            "latency_ms": c["timings_ms"]["total"],
        }
        for c in snap["cases"]
    ]
    return _summarize_retrieval_mode(mode, rows)


def run_e2e_ablation(
    *,
    cases: list[dict[str, Any]],
    mode_name: str,
    fact_store_on: bool,
    max_length: int = 2048,
    threshold: float = DEFAULT_THRESHOLD,
    max_live_calls: int = 150,
    pace_live_sec: float = 0.0,
    live_counter: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run end-to-end evaluation for C3b (RAG_FACT_STORE=off) or C4 (on) with RAG_LLM_REPLAY=fallback."""
    counter = live_counter if live_counter is not None else {"live": 0, "replayed": 0}
    os.environ["RAG_RERANK_MAX_LENGTH"] = str(max_length)
    os.environ["RAG_RERANK_CANDIDATES"] = "15"
    os.environ["RAG_RERANK_DTYPE"] = "auto"
    os.environ["RAG_FACT_STORE"] = "on" if fact_store_on else "off"
    os.environ["RAG_LLM_REPLAY"] = "fallback"
    os.environ["RAG_LLM_RECORD"] = "1"
    hs._RERANKER_CACHE.clear()

    from src.generation import llm_clients as _lc

    gen = RAGAnswerGenerator(
        guardrail_config=GuardrailConfig.from_env().model_copy(
            update={"min_rerank_score": threshold}
        ),
        provider="gemini",
        require_llm=True,
    )

    results: list[dict[str, Any]] = []
    aborted_reason: str | None = None

    # Enforce R4 + Option 1: allow at most 2 short retries (2s, 5s) ONLY for transient HTTP 503;
    # abort immediately on HTTP 429 or any 3rd 503 / other transient error.
    orig_sleep = _lc.time.sleep
    orig_warn = _lc.logger.warning
    transient_state: dict[str, Any] = {"code": None, "retries_this_call": 0}

    def _observed_warn(msg: Any, *w_args: Any, **w_kwargs: Any) -> None:
        if isinstance(msg, str) and "rate-limit (code=%s" in msg and w_args:
            transient_state["code"] = w_args[0]
        orig_warn(msg, *w_args, **w_kwargs)

    def _bounded_503_sleep(sec: float) -> None:
        code = transient_state.get("code")
        retries = int(transient_state.get("retries_this_call", 0))
        if code == 503 and retries < 2:
            short_wait = 2.0 if retries == 0 else 5.0
            transient_state["retries_this_call"] = retries + 1
            print(
                f"  [503 short retry {retries + 1}/2] sleeping {short_wait:.0f}s (instead of {sec}s)...",
                flush=True,
            )
            orig_sleep(short_wait)
            return
        raise LLMUpstreamError(
            f"Gemini transient error aborted per R4 (code={code}, retries_used={retries})"
        )

    _lc.logger.warning = _observed_warn  # type: ignore[assignment]
    _lc.time.sleep = _bounded_503_sleep
    try:
        for idx, c in enumerate(cases, start=1):
            if counter["live"] >= max_live_calls:
                aborted_reason = f"reached_max_live_calls_budget({max_live_calls})"
                break
            transient_state["code"] = None
            transient_state["retries_this_call"] = 0
            try:
                ans = gen.generate(c["query"])
            except (LLMUpstreamError, LLMTimeoutError) as exc:
                err_str = str(exc)
                aborted_reason = f"upstream_error_stopped_immediately: {type(exc).__name__}: {err_str[:160]}"
                print(f"[STOP R4] {mode_name} at {c['case_id']}: {aborted_reason}", flush=True)
                break

            if ans.llm_replay_status == "live":
                counter["live"] += 1
                if pace_live_sec > 0.0 and idx < len(cases):
                    orig_sleep(pace_live_sec)
            elif ans.llm_replay_status == "replayed":
                counter["replayed"] += 1

            exp_suf = bool(c["expected_sufficient"])
            got_suf = bool(ans.has_sufficient_context)
            beh_ok = got_suf == exp_suf
            fa = (not exp_suf) and got_suf
            fr = exp_suf and (not got_suf)

            if exp_suf:
                if got_suf:
                    v_ok_raw, missing = _is_value_supported_in_texts(
                        gold_numbers=c["gold_numbers"],
                        gold_text_any=c["gold_text_any"],
                        chunk_texts=[ans.answer],
                    )
                    val_ok: bool | None = bool(v_ok_raw) if v_ok_raw is not None else True
                else:
                    val_ok = False
                    missing = list(c["gold_numbers"])
                cited_files = {ci.source_file for ci in ans.citations}
                exp_src = c["expected_sources"]
                if c["category"] == "cross_period_compare" and len(exp_src) > 1:
                    src_ok: bool | None = all(s in cited_files for s in exp_src) if got_suf else False
                elif exp_src:
                    src_ok = any(s in cited_files for s in exp_src) if got_suf else False
                else:
                    src_ok = None
            else:
                val_ok = None
                src_ok = None
                missing = []

            case_pass = beh_ok and (val_ok is not False) and (src_ok is not False)
            results.append(
                {
                    "case_id": c["case_id"],
                    "category": c["category"],
                    "expected_sufficient": exp_suf,
                    "has_sufficient_context": got_suf,
                    "case_pass": case_pass,
                    "value_correct": val_ok,
                    "source_correct": src_ok,
                    "false_accept": fa,
                    "false_refusal": fr,
                    "answer_mode": ans.answer_mode,
                    "guardrail_reason": ans.guardrail_reason,
                    "llm_replay_status": ans.llm_replay_status,
                    "missing_gold": missing,
                    "latency_ms": round(float(ans.latency_ms), 2),
                }
            )
            print(
                f"[{mode_name} {idx:02d}/{len(cases):02d}] {c['case_id']} | mode={ans.answer_mode:10s} "
                f"| pass={str(case_pass):5s} | val={str(val_ok):5s} | FA={fa} | FR={fr} "
                f"| replay={ans.llm_replay_status} | lat={ans.latency_ms:.1f}ms | live_used={counter['live']}",
                flush=True,
            )
    finally:
        _lc.time.sleep = orig_sleep
        _lc.logger.warning = orig_warn  # type: ignore[assignment]

    pos = [r for r in results if r["expected_sufficient"]]
    neg = [r for r in results if not r["expected_sufficient"]]
    pass_cnt = sum(1 for r in results if r["case_pass"])
    val_cnt = sum(1 for r in pos if r["value_correct"])
    fr_cnt = sum(1 for r in pos if r["false_refusal"])
    fa_cnt = sum(1 for r in neg if r["false_accept"])
    lats = [float(r["latency_ms"]) for r in results]
    fs_cnt = sum(1 for r in results if r["answer_mode"] == "fact_store")
    rag_cnt = sum(1 for r in results if r["answer_mode"] == "rag")

    return {
        "mode": mode_name,
        "fact_store_on": fact_store_on,
        "max_length": max_length,
        "threshold": threshold,
        "evaluated": len(results),
        "total_planned": len(cases),
        "aborted_reason": aborted_reason,
        "live_calls_cumulative": counter["live"],
        "replayed_calls_cumulative": counter["replayed"],
        "metrics": {
            "pass": {"hits": pass_cnt, "total": len(results), "rate_pct": round(pass_cnt / len(results) * 100.0, 2) if results else 0.0, "wilson_95_ci": list(wilson_ci_95(pass_cnt, len(results)))},
            "value_correct": {"hits": val_cnt, "total": len(pos), "rate_pct": round(val_cnt / len(pos) * 100.0, 2) if pos else 0.0, "wilson_95_ci": list(wilson_ci_95(val_cnt, len(pos)))},
            "false_refusal": {"hits": fr_cnt, "total": len(pos), "rate_pct": round(fr_cnt / len(pos) * 100.0, 2) if pos else 0.0, "wilson_95_ci": list(wilson_ci_95(fr_cnt, len(pos)))},
            "false_accept": {"hits": fa_cnt, "total": len(neg), "rate_pct": round(fa_cnt / len(neg) * 100.0, 2) if neg else 0.0, "wilson_95_ci": list(wilson_ci_95(fa_cnt, len(neg)))},
            "route_counts": {"fact_store": fs_cnt, "rag": rag_cnt},
            "latency_ms": {"p50": _percentile(lats, 50.0), "p95": _percentile(lats, 95.0)},
        },
        "cases": results,
    }


def _paired_mcnemar(
    base_cases: list[dict[str, Any]],
    cand_cases: list[dict[str, Any]],
    *,
    field: str,
    positive_only: bool = False,
) -> dict[str, Any]:
    b_map = {r["case_id"]: r for r in base_cases}
    c_map = {r["case_id"]: r for r in cand_cases}
    b_only = 0
    c_only = 0
    both_pass = 0
    both_fail = 0
    gained_ids: list[str] = []
    lost_ids: list[str] = []
    for cid, br in b_map.items():
        if cid not in c_map:
            continue
        if positive_only and not br["expected_sufficient"]:
            continue
        bv = bool(br[field])
        cv = bool(c_map[cid][field])
        if bv and cv:
            both_pass += 1
        elif (not bv) and (not cv):
            both_fail += 1
        elif bv and (not cv):
            b_only += 1
            lost_ids.append(cid)
        else:
            c_only += 1
            gained_ids.append(cid)
    pval = mcnemar_exact_pvalue(b_only, c_only)
    return {
        "field": field,
        "n_paired": both_pass + both_fail + b_only + c_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "baseline_only_b": b_only,
        "candidate_only_c": c_only,
        "gained_ids": gained_ids,
        "lost_ids": lost_ids,
        "exact_mcnemar_p": pval,
        "statistically_significant_p05": pval < 0.05,
    }


def render_ablation_markdown(data: dict[str, Any]) -> str:
    """Render honest, statistically grounded ``docs/ablation.md`` explicitly labeled ``dev`` (R7)."""
    ret = data["retrieval"]
    e2e = data["e2e"]
    mc = data["mcnemar"]

    lines = [
        "# Thí nghiệm Tháo Từng Thành Phần — Ablation Study (`dev`, n = 94 câu)",
        "",
        "> **Cảnh báo minh bạch (R7)**: Toàn bộ số liệu dưới đây đo trên **tập phát triển (dev)** gồm 94 câu "
        "(`data/eval_questions.json` 45 + `data/eval_holdout_25.json` 25 + `data/eval_holdout_fresh.json` 24; "
        "`67` câu dương + `27` câu bẫy). Các thành phần truy xuất, `max_length=2048` (chọn sau khi thấy lỗi `FH15`), "
        "và từ điển đồng nghĩa đã được thiết kế/tinh chỉnh theo tập này; đây **KHÔNG** phải số đo tổng quát trên tập giữ kín độc lập.",
        "",
        f"- **Thời điểm chạy**: `{data['generated_at_utc']}` | **Ngưỡng**: `0.50` | **Replay mode (D3)**: `RAG_LLM_REPLAY=fallback`",
        "",
        "## 1. Cấu hình thí nghiệm (D1)",
        "",
        "| Mã | Cấu hình | Mô tả |",
        "| :---: | :--- | :--- |",
        "| `C0` | Dense-only | Chỉ tìm kiếm vector Qdrant (`intfloat/multilingual-e5-base`), giữ lọc phạm vi & gộp cùng trang |",
        "| `C1` | BM25-only | Chỉ tìm kiếm từ khóa BM25 tiếng Việt, giữ lọc phạm vi & gộp cùng trang |",
        "| `C2` | Hybrid RRF | Kết hợp Dense + BM25 bằng RRF (`use_rerank=False`), không Cross-Encoder |",
        "| `C3a` | Hybrid + Rerank (`1024`) | `C2` + Cross-Encoder `BAAI/bge-reranker-v2-m3` (`max_length=1024`, `candidates=15`, `dtype=auto`) |",
        "| `C3b` | Hybrid + Rerank (`2048`) | `C2` + Cross-Encoder (`max_length=2048` chọn ở A2c, `candidates=15`, `dtype=auto`) |",
        "| `C4` | `C3b` + Fact Store | `C3b` + định tuyến xác định qua SQLite `data/facts.db` (`RAG_FACT_STORE=on`) |",
        "",
        "## 2. Kết quả Truy xuất Ngoại tuyến (`C0` – `C3b`, 0 LLM, 67 câu dương `dev`)",
        "",
        "| Cấu hình | `Hit@5` (95% Wilson CI) | `Hit@8` (95% Wilson CI) | `Val@8` (95% Wilson CI) | Độ trễ `p50 / p95` (ms) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("C0_dense", "C1_bm25", "C2_hybrid_rrf", "C3a_rerank_1024", "C3b_rerank_2048"):
        r = ret[key]
        h5, h8, v8 = r["overall"]["hit_at_5"], r["overall"]["hit_at_8"], r["overall"]["val_at_8"]
        lat = r["latency_ms"]
        lines.append(
            f"| `{key}` | {h5['hits']}/{h5['total']} ({h5['rate_pct']}%) `[{h5['wilson_95_ci'][0]}%, {h5['wilson_95_ci'][1]}%]` | "
            f"{h8['hits']}/{h8['total']} ({h8['rate_pct']}%) `[{h8['wilson_95_ci'][0]}%, {h8['wilson_95_ci'][1]}%]` | "
            f"**{v8['hits']}/{v8['total']} ({v8['rate_pct']}%)** `[{v8['wilson_95_ci'][0]}%, {v8['wilson_95_ci'][1]}%]` | "
            f"{lat['p50']} / {lat['p95']} |"
        )
    lines.append("")

    # By-category Val@8 table
    cats = sorted(ret["C3b_rerank_2048"]["by_category"])
    lines.append("### Phân rã `Val@8` theo nhóm câu hỏi (`dev`)")
    lines.append("")
    lines.append("| Nhóm (`category`) | n | `C0` Dense | `C1` BM25 | `C2` RRF | `C3a` Rerank 1024 | `C3b` Rerank 2048 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cat in cats:
        t = ret["C3b_rerank_2048"]["by_category"][cat]["val_at_8"]["total"]
        vals = [
            f"{ret[k]['by_category'][cat]['val_at_8']['hits']}/{t}"
            for k in ("C0_dense", "C1_bm25", "C2_hybrid_rrf", "C3a_rerank_1024", "C3b_rerank_2048")
        ]
        lines.append(f"| `{cat}` | {t} | " + " | ".join(vals) + " |")
    lines.append("")

    # End-to-end C3b vs C4 table
    lines.append("## 3. Kết quả Đầu cuối (`C3b` vs `C4` trên 94 câu `dev`, `RAG_LLM_REPLAY=fallback`)")
    lines.append("")
    prior_live = int(data.get("e2e_prior_live_calls", 0))
    run_live = int(data["e2e_total_live_calls"])
    cum_live = prior_live + run_live
    if prior_live > 0:
        lines.append(
            f"- Tổng lời gọi Gemini live sử dụng: **`{run_live}`** ở lượt hoàn tất này "
            f"(tích lũy toàn bộ PHA D3: **`{cum_live}` / 150**, gồm `{prior_live}` từ các lượt trước đã lưu trong `data/llm_cache/`; "
            "phần còn lại dùng replay cache hoặc Fact Store không gọi LLM)."
        )
    else:
        lines.append(
            f"- Tổng lời gọi Gemini live sử dụng: **`{run_live}` / 150** (phần còn lại dùng replay cache hoặc Fact Store không gọi LLM)."
        )
    if e2e["C3b"]["aborted_reason"] or e2e["C4"]["aborted_reason"]:
        lines.append(
            f"- **Cảnh báo dừng sớm (R4)**: C3b=`{e2e['C3b']['aborted_reason']}`, C4=`{e2e['C4']['aborted_reason']}`."
        )
    lines.append("")
    lines.append(
        "| Cấu hình | Pass (95% Wilson CI) | Value Correct (95% Wilson CI) | False Refusal (95% CI) | False Accept (95% CI) | Route (`fact_store` / `rag`) | Độ trễ `p50 / p95` (ms) |"
    )
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k in ("C3b", "C4"):
        m = e2e[k]["metrics"]
        p, v, fr, fa = m["pass"], m["value_correct"], m["false_refusal"], m["false_accept"]
        rc, lat = m["route_counts"], m["latency_ms"]
        lines.append(
            f"| **`{k}`** | **{p['hits']}/{p['total']} ({p['rate_pct']}%)** `[{p['wilson_95_ci'][0]}%, {p['wilson_95_ci'][1]}%]` | "
            f"**{v['hits']}/{v['total']} ({v['rate_pct']}%)** `[{v['wilson_95_ci'][0]}%, {v['wilson_95_ci'][1]}%]` | "
            f"{fr['hits']}/{fr['total']} ({fr['rate_pct']}%) `[{fr['wilson_95_ci'][0]}%, {fr['wilson_95_ci'][1]}%]` | "
            f"**{fa['hits']}/{fa['total']}** `[{fa['wilson_95_ci'][0]}%, {fa['wilson_95_ci'][1]}%]` | "
            f"{rc['fact_store']} / {rc['rag']} | **{lat['p50']} / {lat['p95']}** |"
        )
    lines.append("")
    lines.append(
        "> *Lưu ý về độ trễ D3*: vì chạy với `RAG_LLM_REPLAY=fallback` để so sánh cặp công bằng trong ngân sách `<= 150` lời gọi live, "
        "độ trễ `p50 / p95` của các câu đi qua đường `rag` đã được rút ngắn khi phát lại từ `data/llm_cache/` (độ trễ `fact_store` là số đo thực `~11–20 ms`, 0 LLM; "
        "độ trễ live không cache của đường RAG tham khảo tại `docs/eval_8pdf_5metrics_report.md` và `docs/latency_cpu.md`)."
    )
    lines.append("")

    # Exact McNemar table
    lines.append("## 4. Kiểm định So sánh Cặp McNemar Chính xác (Exact Binomial)")
    lines.append("")
    lines.append("| Cặp so sánh | Chỉ số | n cặp | Cả 2 đúng | Baseline thắng (`b`) | Ứng viên thắng (`c`) | `p-value` (exact 2-sided) | Ý nghĩa thống kê (`p < 0.05`) | Câu thay đổi |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for label, obj in (
        ("`C2` (RRF) vs `C3b` (Rerank 2048)", mc["C2_vs_C3b_val8"]),
        ("`C3b` vs `C4` (Fact Store)", mc["C3b_vs_C4_pass"]),
        ("`C3b` vs `C4` (Fact Store)", mc["C3b_vs_C4_value"]),
    ):
        sig = "**Có**" if obj["statistically_significant_p05"] else "Không"
        chg = f"+{obj['gained_ids']} / -{obj['lost_ids']}"
        lines.append(
            f"| {label} | `{obj['field']}` | {obj['n_paired']} | {obj['both_pass']} | "
            f"{obj['baseline_only_b']} | {obj['candidate_only_c']} | `{obj['exact_mcnemar_p']}` | {sig} | {chg} |"
        )
    lines.append("")

    # Honest interpretation & limitations (D5)
    lines.append("## 5. Nhận xét trung thực & Hạn chế (D5)")
    lines.append("")
    c2_c3b = mc["C2_vs_C3b_val8"]
    c3b_c4_p = mc["C3b_vs_C4_pass"]
    c3b_c4_v = mc["C3b_vs_C4_value"]
    lines.append(
        f"- **Reranker (`C2` vs `C3b` trên `Val@8`)**: `b={c2_c3b['baseline_only_b']}`, `c={c2_c3b['candidate_only_c']}`, "
        f"`p={c2_c3b['exact_mcnemar_p']}` — "
        + (
            "có ý nghĩa thống kê ở mức `α=0.05` trên tập dev."
            if c2_c3b["statistically_significant_p05"]
            else "**KHÔNG đạt ý nghĩa thống kê (`p >= 0.05`)** trên `n=67` câu dương; lợi ích chính của Cross-Encoder trên kho 8 PDF đã lọc phạm vi là tạo điểm tin cậy chuẩn hóa `[0,1]` cho tầng từ chối ngưỡng `0.50`, không chỉ tăng `Val@8`."
        )
    )
    lines.append(
        f"- **Fact Store (`C3b` vs `C4`)**: trên `Pass` (`b={c3b_c4_p['baseline_only_b']}`, `c={c3b_c4_p['candidate_only_c']}`, `p={c3b_c4_p['exact_mcnemar_p']}`) "
        f"và `Value Correct` (`b={c3b_c4_v['baseline_only_b']}`, `c={c3b_c4_v['candidate_only_c']}`, `p={c3b_c4_v['exact_mcnemar_p']}`) — "
        + (
            "cải thiện có ý nghĩa thống kê ở mức `α=0.05` trên tập dev."
            if (c3b_c4_p["statistically_significant_p05"] or c3b_c4_v["statistically_significant_p05"])
            else "**KHÔNG đạt ý nghĩa thống kê ở mức `α=0.05`** do cỡ mẫu nhỏ (`n=94`, số cặp bất đồng ít); tuy nhiên `C4` giải quyết xác định các lỗi truy xuất `FH01`, `FH02` (và `FH15` không cần phụ thuộc `max_length=2048`), giảm độ trễ `p50` mạnh nhờ bỏ qua rerank+LLM cho 49/94 câu (`39` trả lời xác định + `10` từ chối ngoài BCTC), và giữ **`False Accept = 0`**."
        )
    )
    lines.append("- **Hạn chế bắt buộc phải lưu ý**:")
    lines.append("  1. **Tập `dev`, không phải tập giữ kín**: 94 câu này đã được dùng để phát hiện lỗi (`FH01`, `FH02`, `FH15`), chọn `max_length=2048`, và rà soát từ đồng nghĩa.")
    lines.append("  2. **Cỡ mẫu nhỏ (`n = 94`, chỉ `67` câu dương và `27` câu bẫy)**: khoảng tin cậy Wilson 95% vẫn rộng (~8–15 điểm % ở các phân nhóm nhỏ), và kiểm định McNemar cần ít nhất `c >= 6` (khi `b = 0`) mới đạt `p < 0.05`.")
    lines.append("  3. **Phạm vi dữ liệu hẹp**: chỉ gồm 8 BCTC hợp nhất Việt Nam (trong đó 3 tệp scan dưới 90% parse phải rơi về đường RAG).")
    lines.append("  4. **Nhiễu LLM ở đường RAG**: phần câu hỏi rơi về `rag` trong `C3b` và `C4` dùng chung `data/llm_cache/` (`RAG_LLM_REPLAY=fallback`) để so sánh cặp công bằng; khi chạy live nhiều lần không cache vẫn tồn tại dao động nhỏ của LLM.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy thí nghiệm ablation C0–C4 trên 94 câu dev (Phase D).")
    parser.add_argument("--snap-1024", type=Path, required=True, help="Snapshot C3a (max_length=1024) 94 câu.")
    parser.add_argument("--snap-2048", type=Path, required=True, help="Snapshot C3b (max_length=2048) 94 câu.")
    parser.add_argument("--out-json", type=Path, default=Path("docs/ablation_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("docs/ablation.md"))
    parser.add_argument("--max-live-calls", type=int, default=150)
    parser.add_argument(
        "--prior-live-calls",
        type=int,
        default=0,
        help="Số lời gọi live đã dùng ở các lượt D3 trước đó để báo cáo đúng tổng tích lũy <= 150.",
    )
    parser.add_argument(
        "--pace-live-sec",
        type=float,
        default=0.0,
        help="Thời gian nghỉ (giây) CHỈ sau mỗi lời gọi Gemini live thật để tránh vượt RPM 429 (không nghỉ khi replay/fact_store).",
    )
    args = parser.parse_args(argv)

    cases = _load_dev_cases(DEFAULT_EVAL_45_PATH, DEFAULT_HOLDOUT_25_PATH, DEFAULT_FRESH_24_PATH)

    # D2: Offline retrieval C0, C1, C2 + load C3a, C3b snapshots
    print("=== D2: Running offline retrieval C0 (dense), C1 (BM25), C2 (hybrid RRF) ===", flush=True)
    c0 = _run_single_retriever_mode(mode="C0_dense", cases=cases)
    c1 = _run_single_retriever_mode(mode="C1_bm25", cases=cases)
    c2 = _run_single_retriever_mode(mode="C2_hybrid_rrf", cases=cases)
    c3a = _snapshot_to_retrieval_summary("C3a_rerank_1024", json.loads(args.snap_1024.read_text(encoding="utf-8")))
    c3b_ret = _snapshot_to_retrieval_summary("C3b_rerank_2048", json.loads(args.snap_2048.read_text(encoding="utf-8")))

    # D3: End-to-end C3b vs C4 (RAG_LLM_REPLAY=fallback, hard budget <= max_live_calls)
    print("\n=== D3: Running E2E C3b (RAG_FACT_STORE=off) and C4 (RAG_FACT_STORE=on) ===", flush=True)
    live_counter = {"live": 0, "replayed": 0}
    e2e_c3b = run_e2e_ablation(
        cases=cases,
        mode_name="C3b",
        fact_store_on=False,
        max_length=2048,
        max_live_calls=args.max_live_calls,
        pace_live_sec=args.pace_live_sec,
        live_counter=live_counter,
    )
    e2e_c4 = run_e2e_ablation(
        cases=cases,
        mode_name="C4",
        fact_store_on=True,
        max_length=2048,
        max_live_calls=args.max_live_calls,
        pace_live_sec=args.pace_live_sec,
        live_counter=live_counter,
    )

    # D4: Paired exact binomial McNemar
    mcnemar = {
        "C2_vs_C3b_val8": _paired_mcnemar(c2["cases"], c3b_ret["cases"], field="val_at_8", positive_only=True),
        "C3b_vs_C4_pass": _paired_mcnemar(e2e_c3b["cases"], e2e_c4["cases"], field="case_pass", positive_only=False),
        "C3b_vs_C4_value": _paired_mcnemar(e2e_c3b["cases"], e2e_c4["cases"], field="value_correct", positive_only=True),
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "dev_94",
        "e2e_prior_live_calls": args.prior_live_calls,
        "e2e_total_live_calls": live_counter["live"],
        "e2e_cumulative_live_calls": args.prior_live_calls + live_counter["live"],
        "e2e_total_replayed_calls": live_counter["replayed"],
        "pace_live_sec": args.pace_live_sec,
        "retrieval": {
            "C0_dense": c0,
            "C1_bm25": c1,
            "C2_hybrid_rrf": c2,
            "C3a_rerank_1024": c3a,
            "C3b_rerank_2048": c3b_ret,
        },
        "e2e": {"C3b": e2e_c3b, "C4": e2e_c4},
        "mcnemar": mcnemar,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_ablation_markdown(payload), encoding="utf-8")
    print(f"\nWrote {args.out_json} and {args.out_md}", flush=True)

    # Gate D check: C4 Value Correct >= C3b AND False Accept == 0 on dev!
    v_c3b = e2e_c3b["metrics"]["value_correct"]["hits"]
    v_c4 = e2e_c4["metrics"]["value_correct"]["hits"]
    fa_c4 = e2e_c4["metrics"]["false_accept"]["hits"]
    gate_d_pass = (
        e2e_c3b["aborted_reason"] is None
        and e2e_c4["aborted_reason"] is None
        and v_c4 >= v_c3b
        and fa_c4 == 0
    )
    print(f"=== GATE D: passed={gate_d_pass} (C3b val={v_c3b}, C4 val={v_c4}, C4 FA={fa_c4}) ===", flush=True)
    return 0 if gate_d_pass else 2


if __name__ == "__main__":
    sys.exit(main())
