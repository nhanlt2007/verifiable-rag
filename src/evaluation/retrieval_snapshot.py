"""Deterministic retrieval & rerank snapshot tool (no LLM calls).

Runs all 70 development queries (``data/eval_questions.json`` + ``data/eval_holdout_25.json``)
through scope detection, hybrid search, Cross-Encoder reranking, and pre-LLM early guardrail
checks. Supports:

1. Behavior-invariance regression comparison (e.g., ``v2-frozen`` worktree vs ``HEAD``):
   exact top-8 ``chunk_id`` order match and ``|rerank_score_diff| <= 1e-4``.
2. Retrieval quality & rerank optimization gating:
   ``Hit@5``, ``Hit@8``, ``Val@8`` (overall and by category), early-refusal deltas at
   ``min_rerank_score=0.50``, in-scope vs trap score separation, and stage latency stats.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

DEFAULT_EVAL_45_PATH = Path("data/eval_questions.json")
DEFAULT_HOLDOUT_25_PATH = Path("data/eval_holdout_25.json")
DEFAULT_FRESH_24_PATH = Path("data/eval_holdout_fresh.json")
DEFAULT_DB_PATH = "data/qdrant_db"
DEFAULT_THRESHOLD = 0.50
DEFAULT_TOP_K = 8

# Gold numeric / qualitative facts for data/eval_questions.json (mirrors run_baseline.py
# without importing newer modules so this script also runs cleanly against tag v2-frozen).
_EVAL_45_GOLD_NUMBERS: dict[str, tuple[str, ...]] = {
    "D01": ("1.326.890",),
    "D02": ("56.993.245",),
    "D03": ("2.225.944",),
    "D04": ("37.410.722",),
    "D05": ("5.634.710",),
    "D06": ("6.881.598.773.220",),
    "D07": ("7.501.622.007.883",),
    "D08": ("344.564.590.159",),
    "D09": ("1.872.220.663.401",),
    "D10": ("4.916.798.550.819",),
    "D11": ("5.982.237.494.606",),
    "D12": ("31.486.491.849.567",),
    "D13": ("902.437.167.555",),
    "D14": ("6.088.418.691.414",),
    "D15": ("26.034.159.348.392",),
    "C01": ("56.993.245", "54.232.491", "2.760.754"),
    "C02": ("37.165.930", "35.783.726", "1.382.204"),
    "C03": ("7.501.622.007.883", "6.725.005.588.094", "776.616.419.789"),
    "C04": ("89.829.559.000", "52.998.236.557", "36.831.322.443"),
    "C05": ("902.973.572.442", "21.281.314.442"),
    "C06": ("31.486.491.849.567", "27.105.812.022.449", "4.380.679.827.118"),
    "C07": ("1.326.890", "89.829.559.000"),
    "C08": ("1.872.220.663.401", "26.034.159.348.392"),
    "Q06": ("0104128565",),
    "Q07": ("0306731335",),
}

_EVAL_45_GOLD_TEXT_ANY: dict[str, tuple[tuple[str, ...], ...]] = {
    "Q01": (("thực tế đích danh",),),
    "Q02": (("bình quân gia quyền",),),
    "Q03": (("ifrs", "vas", "chuẩn mực kế toán việt nam", "chuẩn mực báo cáo tài chính quốc tế"),),
    "Q04": (("hệ thống thông tin fpt",),),
    "Q05": (("31/3/2024", "31/03/2024", "31 tháng 3 năm 2024", "ba tháng", "quý 1"),),
}

_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)*(?![A-Za-z0-9_])")


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    pos = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return round(float(ordered[low]), 2)
    return round(float(ordered[low] + (pos - low) * (ordered[high] - ordered[low])), 2)


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "mean": round(sum(values) / len(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def _canonicalize_num(raw: str) -> str | None:
    """Normalize Vietnamese/English grouped numeric strings into a canonical decimal string."""
    token = raw.strip().replace(" ", "")
    if not token:
        return None
    dots = token.count(".")
    commas = token.count(",")
    if dots > 0 and commas > 0:
        if token.rfind(",") > token.rfind("."):
            cleaned = token.replace(".", "").replace(",", ".")
        else:
            cleaned = token.replace(",", "")
    elif dots > 1:
        cleaned = token.replace(".", "")
    elif commas > 1:
        cleaned = token.replace(",", "")
    elif dots == 1:
        left, right = token.split(".")
        cleaned = f"{left}{right}" if len(right) == 3 and left != "0" else token
    elif commas == 1:
        left, right = token.split(",")
        cleaned = f"{left}{right}" if len(right) == 3 and left != "0" else f"{left}.{right}"
    else:
        cleaned = token
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def _extract_number_set(text: str) -> set[str]:
    found: set[str] = set()
    for match in _NUMBER_TOKEN_RE.finditer(text):
        raw = match.group(0)
        found.add(raw)
        canon = _canonicalize_num(raw)
        if canon is not None:
            found.add(canon)
    return found


def _parse_decimal_set(canon_tokens: set[str]) -> list[Decimal]:
    out: list[Decimal] = []
    for tok in canon_tokens:
        try:
            out.append(Decimal(tok))
        except InvalidOperation:
            continue
    return out


def _is_value_supported_in_texts(
    *,
    gold_numbers: tuple[str, ...],
    gold_text_any: tuple[tuple[str, ...], ...],
    chunk_texts: list[str],
) -> tuple[bool | None, list[str]]:
    """Check whether top-K chunk texts contain all gold values (or derived diffs from raw values)."""
    if not gold_numbers and not gold_text_any:
        return None, []
    combined_text = "\n".join(chunk_texts)
    norm_text = unicodedata.normalize("NFC", combined_text).lower()
    num_set = _extract_number_set(combined_text)

    # First check direct presence of every gold number
    present_gold_decimals: list[Decimal] = []
    missing_nums: list[str] = []
    for raw_num in gold_numbers:
        canon = _canonicalize_num(raw_num)
        if raw_num in num_set or (canon is not None and canon in num_set):
            if canon is not None:
                try:
                    present_gold_decimals.append(Decimal(canon))
                except InvalidOperation:
                    pass
        else:
            missing_nums.append(raw_num)

    # For cross-period comparison cases (e.g., C01..C06, H16..H19), the 3rd gold value is
    # often a derived difference (|a - b|) or sum (a + b) computed from the two raw numbers
    # already present in the retrieved chunks. Treat a derived gold value as supported when
    # both raw operands are already present in the retrieved chunks.
    still_missing: list[str] = []
    for raw_num in missing_nums:
        canon = _canonicalize_num(raw_num)
        derived_ok = False
        if canon is not None and len(present_gold_decimals) >= 2:
            try:
                target = Decimal(canon)
                for idx_a in range(len(present_gold_decimals)):
                    for idx_b in range(idx_a + 1, len(present_gold_decimals)):
                        a_val = present_gold_decimals[idx_a]
                        b_val = present_gold_decimals[idx_b]
                        if abs(a_val - b_val) == target or (a_val + b_val) == target:
                            derived_ok = True
                            break
                    if derived_ok:
                        break
            except InvalidOperation:
                pass
        if not derived_ok:
            still_missing.append(raw_num)

    for synonyms in gold_text_any:
        if not any(unicodedata.normalize("NFC", s).lower() in norm_text for s in synonyms):
            still_missing.append(" / ".join(synonyms))

    return len(still_missing) == 0, still_missing


def _check_hit_at_k(
    *,
    category: str,
    expected_sources: list[str],
    top_chunks: list[dict[str, Any]],
    k: int,
) -> bool | None:
    if not expected_sources:
        return None
    retrieved_sources = {c["source_file"] for c in top_chunks[:k]}
    # Multi-company comparisons require all listed sources; qualitative dual-file labels (Q01/Q02/Q07)
    # accept either equivalent filing.
    if category == "cross_period_compare" and len(expected_sources) > 1:
        return all(src in retrieved_sources for src in expected_sources)
    return any(src in retrieved_sources for src in expected_sources)


def _load_dev_cases(
    eval_45_path: Path,
    holdout_25_path: Path,
    fresh_24_path: Path | None = None,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    suites: list[tuple[str, Path]] = [("eval_45", eval_45_path), ("holdout_25", holdout_25_path)]
    if fresh_24_path is not None:
        suites.append(("fresh_24", fresh_24_path))
    for suite_name, path in suites:
        raw_obj = json.loads(path.read_text(encoding="utf-8"))
        rows = raw_obj["cases"] if isinstance(raw_obj, dict) and "cases" in raw_obj else raw_obj
        for row in rows:
            cid = str(row["case_id"])
            if suite_name == "eval_45":
                gold_numbers = _EVAL_45_GOLD_NUMBERS.get(cid, ())
                gold_text_any = _EVAL_45_GOLD_TEXT_ANY.get(cid, ())
            else:
                gold_numbers = tuple(str(v) for v in (row.get("gold_values") or []))
                gold_text_any = ()
            cases.append(
                {
                    "case_id": cid,
                    "suite": suite_name,
                    "category": str(row["category"]),
                    "query": str(row["query"]),
                    "expected_sufficient": bool(row["expected_sufficient"]),
                    "expected_sources": [str(s) for s in (row.get("expected_sources") or [])],
                    "gold_numbers": gold_numbers,
                    "gold_text_any": gold_text_any,
                }
            )
    return cases


def _git_info(repo_dir: Path) -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(args, cwd=repo_dir, stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except Exception:  # noqa: BLE001
            return "unknown"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "short_commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "describe": _run(["git", "describe", "--tags", "--always"]),
    }


def _summarize_snapshot(cases_out: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    positives = [c for c in cases_out if c["expected_sufficient"]]
    negatives = [c for c in cases_out if not c["expected_sufficient"]]

    def _rate(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
        evaluable = [r for r in rows if r[field] is not None]
        hits = sum(1 for r in evaluable if r[field])
        return {
            "hits": hits,
            "total": len(evaluable),
            "rate_pct": round((hits / len(evaluable)) * 100.0, 2) if evaluable else 0.0,
        }

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cases_out:
        by_category[row["category"]].append(row)

    category_metrics: dict[str, Any] = {}
    for cat in sorted(by_category):
        rows = by_category[cat]
        refusal_counts: dict[str, int] = defaultdict(int)
        for r in rows:
            refusal_counts[r["early_refusal_reason"] or "pass_to_llm"] += 1
        category_metrics[cat] = {
            "total": len(rows),
            "hit_at_5": _rate(rows, "hit_at_5"),
            "hit_at_8": _rate(rows, "hit_at_8"),
            "val_at_8": _rate(rows, "val_at_8"),
            "early_refusals": dict(sorted(refusal_counts.items())),
        }

    overall_refusals: dict[str, int] = defaultdict(int)
    for r in cases_out:
        overall_refusals[r["early_refusal_reason"] or "pass_to_llm"] += 1

    pos_scores = [
        float(c["best_rerank_score"])
        for c in positives
        if c["best_rerank_score"] is not None
    ]
    neg_all_scores = [
        float(c["best_rerank_score"])
        for c in negatives
        if c["best_rerank_score"] is not None
    ]
    neg_non_scope_scores = [
        float(c["best_rerank_score"])
        for c in negatives
        if not c["scope_mismatch"] and c["best_rerank_score"] is not None
    ]
    neg_non_scope_above_threshold = [
        c["case_id"]
        for c in negatives
        if not c["scope_mismatch"]
        and c["best_rerank_score"] is not None
        and float(c["best_rerank_score"]) >= threshold
    ]
    pos_blocked_early = [
        {"case_id": c["case_id"], "reason": c["early_refusal_reason"], "best_rerank_score": c["best_rerank_score"]}
        for c in positives
        if c["early_refusal_reason"] is not None
    ]

    separation: dict[str, Any] = {
        "in_scope_scores": _stats(pos_scores),
        "trap_all_scored": _stats(neg_all_scores),
        "trap_non_scope_mismatch_scored": _stats(neg_non_scope_scores),
        "min_in_scope": round(min(pos_scores), 6) if pos_scores else None,
        "max_trap_non_scope": round(max(neg_non_scope_scores), 6) if neg_non_scope_scores else None,
        "median_gap_in_scope_vs_trap_non_scope": (
            round(_percentile(pos_scores, 50.0) - _percentile(neg_non_scope_scores, 50.0), 6)
            if pos_scores and neg_non_scope_scores
            else None
        ),
        "strict_margin_min_pos_minus_max_trap_non_scope": (
            round(min(pos_scores) - max(neg_non_scope_scores), 6)
            if pos_scores and neg_non_scope_scores
            else None
        ),
        "traps_non_scope_above_threshold": neg_non_scope_above_threshold,
        "in_scope_blocked_early": pos_blocked_early,
    }

    return {
        "total_cases": len(cases_out),
        "positives_total": len(positives),
        "negatives_total": len(negatives),
        "threshold": threshold,
        "overall": {
            "hit_at_5": _rate(positives, "hit_at_5"),
            "hit_at_8": _rate(positives, "hit_at_8"),
            "val_at_8": _rate(positives, "val_at_8"),
            "early_refusals": dict(sorted(overall_refusals.items())),
        },
        "by_category": category_metrics,
        "score_separation": separation,
        "latency_ms": {
            "retrieval": _stats([c["timings_ms"]["retrieval"] for c in cases_out]),
            "rerank": _stats([c["timings_ms"]["rerank"] for c in cases_out]),
            "total": _stats([c["timings_ms"]["total"] for c in cases_out]),
        },
    }


def compare_snapshots(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    score_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compare two retrieval snapshots for both strict invariance and optimization gates."""
    base_by_id = {c["case_id"]: c for c in baseline["cases"]}
    cand_by_id = {c["case_id"]: c for c in candidate["cases"]}
    common_ids = [c["case_id"] for c in baseline["cases"] if c["case_id"] in cand_by_id]

    threshold = float(candidate["summary"]["threshold"])
    chunk_order_diffs: list[dict[str, Any]] = []
    score_diffs: list[dict[str, Any]] = []
    max_score_diff = 0.0
    scope_diffs: list[dict[str, Any]] = []
    refusal_diffs: list[dict[str, Any]] = []
    newly_crossed_traps: list[dict[str, Any]] = []
    newly_blocked_in_scope: list[dict[str, Any]] = []

    for cid in common_ids:
        b = base_by_id[cid]
        c = cand_by_id[cid]

        if b["top_chunk_ids"] != c["top_chunk_ids"]:
            chunk_order_diffs.append(
                {
                    "case_id": cid,
                    "baseline": b["top_chunk_ids"],
                    "candidate": c["top_chunk_ids"],
                }
            )

        b_scores = b["top_rerank_scores"]
        c_scores = c["top_rerank_scores"]
        if len(b_scores) != len(c_scores):
            score_diffs.append({"case_id": cid, "reason": "length_mismatch"})
        else:
            for rank_idx, (bs, cs) in enumerate(zip(b_scores, c_scores, strict=True), start=1):
                if bs is None and cs is None:
                    continue
                if bs is None or cs is None:
                    score_diffs.append(
                        {"case_id": cid, "rank": rank_idx, "baseline": bs, "candidate": cs}
                    )
                    continue
                diff = abs(float(bs) - float(cs))
                if diff > max_score_diff:
                    max_score_diff = diff
                if diff > score_tol:
                    score_diffs.append(
                        {
                            "case_id": cid,
                            "rank": rank_idx,
                            "baseline": bs,
                            "candidate": cs,
                            "diff": round(diff, 6),
                        }
                    )

        if b["scope_mismatch"] != c["scope_mismatch"]:
            scope_diffs.append(
                {
                    "case_id": cid,
                    "baseline": b["scope_mismatch"],
                    "candidate": c["scope_mismatch"],
                }
            )

        if b["early_refusal_reason"] != c["early_refusal_reason"]:
            refusal_diffs.append(
                {
                    "case_id": cid,
                    "expected_sufficient": b["expected_sufficient"],
                    "baseline": b["early_refusal_reason"],
                    "candidate": c["early_refusal_reason"],
                    "baseline_score": b["best_rerank_score"],
                    "candidate_score": c["best_rerank_score"],
                }
            )

        # Optimization gate: any negative trap newly crossing >= threshold (when not scope-mismatched)
        if not b["expected_sufficient"] and not c["scope_mismatch"]:
            b_above = (
                not b["scope_mismatch"]
                and b["best_rerank_score"] is not None
                and float(b["best_rerank_score"]) >= threshold
            )
            c_above = (
                c["best_rerank_score"] is not None
                and float(c["best_rerank_score"]) >= threshold
            )
            if c_above and not b_above:
                newly_crossed_traps.append(
                    {
                        "case_id": cid,
                        "baseline_score": b["best_rerank_score"],
                        "candidate_score": c["best_rerank_score"],
                    }
                )

        # Optimization gate: any positive in-scope case newly blocked early by rerank
        if b["expected_sufficient"]:
            if b["early_refusal_reason"] is None and c["early_refusal_reason"] == "low_rerank_score":
                newly_blocked_in_scope.append(
                    {
                        "case_id": cid,
                        "baseline_score": b["best_rerank_score"],
                        "candidate_score": c["best_rerank_score"],
                    }
                )

    b_ov = baseline["summary"]["overall"]
    c_ov = candidate["summary"]["overall"]
    hit5_delta = c_ov["hit_at_5"]["hits"] - b_ov["hit_at_5"]["hits"]
    hit8_delta = c_ov["hit_at_8"]["hits"] - b_ov["hit_at_8"]["hits"]
    val8_delta = c_ov["val_at_8"]["hits"] - b_ov["val_at_8"]["hits"]

    strict_invariance_passed = (
        len(common_ids) == len(base_by_id) == len(cand_by_id)
        and len(chunk_order_diffs) == 0
        and len(score_diffs) == 0
        and len(scope_diffs) == 0
        and len(refusal_diffs) == 0
    )

    optimization_gate_passed = (
        hit8_delta >= 0
        and val8_delta >= 0
        and len(newly_crossed_traps) == 0
        and len(newly_blocked_in_scope) == 0
    )

    return {
        "compared_cases": len(common_ids),
        "strict_invariance": {
            "passed": strict_invariance_passed,
            "score_tolerance": score_tol,
            "exact_chunk_order_matches": len(common_ids) - len(chunk_order_diffs),
            "chunk_order_diffs": chunk_order_diffs,
            "max_rerank_score_diff": round(max_score_diff, 8),
            "score_diffs_exceeding_tol": score_diffs,
            "scope_mismatch_diffs": scope_diffs,
            "early_refusal_diffs": refusal_diffs,
        },
        "optimization_gate": {
            "passed": optimization_gate_passed,
            "hit5_delta": hit5_delta,
            "hit8_delta": hit8_delta,
            "val8_delta": val8_delta,
            "early_refusal_reason_changes": len(refusal_diffs),
            "refusal_diffs": refusal_diffs,
            "newly_crossed_traps_above_threshold": newly_crossed_traps,
            "newly_blocked_in_scope_by_rerank": newly_blocked_in_scope,
        },
    }


def run_snapshot(
    *,
    src_root: Path,
    eval_45_path: Path,
    holdout_25_path: Path,
    fresh_24_path: Path | None = None,
    db_path: str,
    top_k: int,
    rerank_candidates: int | None,
    threshold: float,
    case_ids_filter: set[str] | None,
) -> dict[str, Any]:
    resolved_src = str(src_root.resolve())
    if resolved_src not in sys.path:
        sys.path.insert(0, resolved_src)
    elif sys.path[0] != resolved_src:
        sys.path.remove(resolved_src)
        sys.path.insert(0, resolved_src)

    import src.retrieval.hybrid_search as hs

    # Measure rerank duration cleanly across both v2-frozen and HEAD by instrumenting predict()
    reranker_elapsed_bucket = {"sec": 0.0}
    orig_get_reranker = hs.get_reranker
    wrapped_ids: set[int] = set()

    def _timed_get_reranker(*args: Any, **kwargs: Any) -> Any:
        model = orig_get_reranker(*args, **kwargs)
        if id(model) not in wrapped_ids:
            orig_predict = model.predict

            def _wrapped_predict(*p_args: Any, **p_kwargs: Any) -> Any:
                t0 = time.perf_counter()
                try:
                    return orig_predict(*p_args, **p_kwargs)
                finally:
                    reranker_elapsed_bucket["sec"] += time.perf_counter() - t0

            model.predict = _wrapped_predict
            wrapped_ids.add(id(model))
        return model

    hs.get_reranker = _timed_get_reranker  # type: ignore[assignment]

    # Explicit warm-up (models + BM25 cache) so latency stats reflect steady-state execution
    hs._get_embedding_model(hs.DEFAULT_EMBEDDING_MODEL)
    _timed_get_reranker(hs.DEFAULT_RERANKER_MODEL)
    hs.search(
        query="Tổng tài sản của Vinamilk tại ngày 31/12/2024 theo IFRS là bao nhiêu?",
        top_k=top_k,
        db_path=db_path,
        use_rerank=True,
    )

    all_cases = _load_dev_cases(eval_45_path, holdout_25_path, fresh_24_path)
    if case_ids_filter:
        all_cases = [c for c in all_cases if c["case_id"] in case_ids_filter]

    registry = hs.get_default_registry()
    effective_rerank_candidates = (
        rerank_candidates if rerank_candidates is not None else hs.DEFAULT_RERANK_CANDIDATES
    )

    cases_out: list[dict[str, Any]] = []
    for idx, case in enumerate(all_cases, start=1):
        query = case["query"]
        scope = hs.detect_query_scope(query, registry=registry)

        reranker_elapsed_bucket["sec"] = 0.0
        t0 = time.perf_counter()
        results = hs.search(
            query=query,
            top_k=top_k,
            db_path=db_path,
            use_rerank=True,
            rerank_candidates=effective_rerank_candidates,
            filter_period=True,
            filter_entity=True,
        )
        total_sec = time.perf_counter() - t0
        rerank_sec = reranker_elapsed_bucket["sec"]
        retrieval_sec = max(0.0, total_sec - rerank_sec)

        top_chunks: list[dict[str, Any]] = []
        for rank, item in enumerate(results, start=1):
            top_chunks.append(
                {
                    "rank": rank,
                    "chunk_id": item["chunk_id"],
                    "source_file": item["source_file"],
                    "page": int(item.get("page", 1)),
                    "score": round(float(item["score"]), 6),
                    "rrf_score": round(float(item.get("rrf_score", item["score"])), 6),
                    "rerank_score": (
                        round(float(item["rerank_score"]), 6)
                        if item.get("rerank_score") is not None
                        else None
                    ),
                    "rerank_skipped": bool(item.get("rerank_skipped", False)),
                }
            )

        scope_mismatch = bool(results and results[0].get("scope_mismatch"))
        scope_mismatch_reason = results[0].get("scope_mismatch_reason") if results else None
        rerank_skipped = bool(results and results[0].get("rerank_skipped", False))
        best_rerank_score = top_chunks[0]["rerank_score"] if top_chunks else None
        best_score = top_chunks[0]["score"] if top_chunks else None

        if not top_chunks:
            early_refusal_reason: str | None = "no_candidates"
        elif scope_mismatch:
            early_refusal_reason = "scope_or_period_mismatch"
        else:
            gate_score = best_rerank_score if best_rerank_score is not None else (best_score or 0.0)
            early_refusal_reason = "low_rerank_score" if gate_score < threshold else None

        hit_at_5 = _check_hit_at_k(
            category=case["category"],
            expected_sources=case["expected_sources"],
            top_chunks=top_chunks,
            k=5,
        )
        hit_at_8 = _check_hit_at_k(
            category=case["category"],
            expected_sources=case["expected_sources"],
            top_chunks=top_chunks,
            k=8,
        )
        val_at_8, missing_gold = _is_value_supported_in_texts(
            gold_numbers=case["gold_numbers"],
            gold_text_any=case["gold_text_any"],
            chunk_texts=[str(r["text"]) for r in results[:8]],
        )

        cases_out.append(
            {
                "case_id": case["case_id"],
                "suite": case["suite"],
                "category": case["category"],
                "expected_sufficient": case["expected_sufficient"],
                "expected_sources": case["expected_sources"],
                "detected_scope": {
                    "entity_tags": list(scope.entity_tags),
                    "period_type": scope.period.period_type,
                    "quarter": scope.period.quarter,
                    "year": scope.period.year,
                    "is_comparison": bool(scope.is_comparison),
                },
                "top_chunks": top_chunks,
                "top_chunk_ids": [c["chunk_id"] for c in top_chunks],
                "top_rerank_scores": [c["rerank_score"] for c in top_chunks],
                "best_rerank_score": best_rerank_score,
                "scope_mismatch": scope_mismatch,
                "scope_mismatch_reason": scope_mismatch_reason,
                "rerank_skipped": rerank_skipped,
                "early_refusal_reason": early_refusal_reason,
                "hit_at_5": hit_at_5,
                "hit_at_8": hit_at_8,
                "val_at_8": val_at_8,
                "missing_gold_items": missing_gold,
                "timings_ms": {
                    "retrieval": round(retrieval_sec * 1000.0, 2),
                    "rerank": round(rerank_sec * 1000.0, 2),
                    "total": round(total_sec * 1000.0, 2),
                },
            }
        )
        print(
            f"[{idx:02d}/{len(all_cases):02d}] {case['case_id']} ({case['category']}) | "
            f"top1={best_rerank_score} | mismatch={scope_mismatch} | skip={rerank_skipped} | "
            f"refusal={early_refusal_reason} | hit8={hit_at_8} | val8={val_at_8} | "
            f"ret={retrieval_sec*1000:.1f}ms | rerank={rerank_sec*1000:.1f}ms",
            flush=True,
        )

    detected_device = hs._detect_device()
    summary = _summarize_snapshot(cases_out, threshold=threshold)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(src_root),
        "config": {
            "src_root": str(src_root.resolve()),
            "db_path": db_path,
            "device": detected_device,
            "top_k": top_k,
            "rerank_candidates": effective_rerank_candidates,
            "threshold": threshold,
            "env_device": os.getenv("RAG_DEVICE", "auto"),
            "env_max_length": os.getenv("RAG_RERANK_MAX_LENGTH"),
            "env_dtype": os.getenv("RAG_RERANK_DTYPE"),
            "env_skip_rerank_on_scope_mismatch": os.getenv("RAG_SKIP_RERANK_ON_SCOPE_MISMATCH"),
        },
        "summary": summary,
        "cases": cases_out,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run deterministic retrieval & rerank snapshot on 70 dev queries (no LLM)."
    )
    parser.add_argument("--src-root", type=Path, default=Path.cwd())
    parser.add_argument("--eval-45", type=Path, default=DEFAULT_EVAL_45_PATH)
    parser.add_argument("--holdout-25", type=Path, default=DEFAULT_HOLDOUT_25_PATH)
    parser.add_argument("--fresh-24", type=Path, default=None)
    parser.add_argument("--include-fresh-24", action="store_true")
    parser.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rerank-candidates", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--case-ids",
        type=str,
        default=None,
        help="Optional comma-separated subset of case IDs (e.g., D01,D06,...).",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--score-tol", type=float, default=1e-4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    case_ids_filter = (
        {item.strip() for item in args.case_ids.split(",") if item.strip()}
        if args.case_ids
        else None
    )
    fresh_path = args.fresh_24 or (DEFAULT_FRESH_24_PATH if args.include_fresh_24 else None)
    snapshot = run_snapshot(
        src_root=args.src_root,
        eval_45_path=args.eval_45,
        holdout_25_path=args.holdout_25,
        fresh_24_path=fresh_path,
        db_path=args.db_path,
        top_k=args.top_k,
        rerank_candidates=args.rerank_candidates,
        threshold=args.threshold,
        case_ids_filter=case_ids_filter,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved snapshot -> {args.output}", flush=True)

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(snapshot["summary"], ensure_ascii=False, indent=2), flush=True)

    if args.compare is not None:
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        cmp = compare_snapshots(baseline, snapshot, score_tol=args.score_tol)
        print("\n=== COMPARISON VS BASELINE ===", flush=True)
        print(json.dumps(cmp, ensure_ascii=False, indent=2), flush=True)
        if not cmp["strict_invariance"]["passed"]:
            return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
