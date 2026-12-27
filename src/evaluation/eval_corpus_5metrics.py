"""Full 5-metric corpus evaluation harness for Verifiable RAG (cache disabled).

Evaluates the active corpus (default: 8 PDF / 1,357 chunks) across:
- ``eval_45`` (``data/eval_questions.json`` — untouched legacy dev/regression suite)
- ``holdout_25`` (``data/eval_holdout_25.json`` — untouched 25-case holdout/dev suite)
- ``holdout_fresh_24`` (``data/eval_holdout_fresh.json`` — fresh unseen holdout incl. DMN)

Reports 5 strictly separated metrics per suite (plus overall aggregate):
1. ``retrieval_accuracy``: fraction of in-scope questions whose retrieved chunks contain
   the expected source file(s) AND all raw source values / expected factual evidence.
2. ``numeric_accuracy``: fraction of evaluable in-scope questions whose accepted answer
   matches every expected gold value (including sign for negative items) and passes
   ``verify_numbers()``.
3. ``citation_accuracy``: fraction of in-scope questions that are answered with >=1
   verified citation where every cited file belongs to ``expected_sources`` (and covers
   all required companies for cross-company comparisons).
4. ``false_refusal``: count & rate of in-scope questions refused by the pipeline.
5. ``false_accept``: count & rate of negative/trap questions erroneously accepted.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.evaluation.eval_guardrails import EvalCase, _evaluate_outcome_at_threshold
from src.evaluation.reproducibility import (
    build_run_metadata,
    collect_corpus_metadata,
    collect_git_metadata,
)
from src.evaluation.run_baseline import (
    _EVAL_45_GOLD_NUMBERS,
    _EVAL_45_GOLD_TEXT_ANY,
    DEFAULT_EVAL_45_PATH,
    DEFAULT_HOLDOUT_25_PATH,
    _check_value_correct,
    _latency_stats,
)
from src.generation.answer_generator import GeneratedAnswer, GuardrailConfig, RAGAnswerGenerator
from src.generation.citation_verifier import strip_citations
from src.generation.number_verifier import (
    _canonicalize_decimal_str,
    _extract_canonical_number_set,
)
from src.generation.verification_rules import (
    has_negative_prose_cue,
    is_negative_token,
)
from src.ingestion.incremental_ingest import (
    DEFAULT_MANIFEST_PATH,
    atomic_write_json,
)
from src.retrieval.hybrid_search import (
    DEFAULT_DB_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
)

DEFAULT_FRESH_HOLDOUT_PATH = Path("data/eval_holdout_fresh.json")
DEFAULT_REPORT_JSON = Path("docs/eval_8pdf_5metrics_report.json")
DEFAULT_REPORT_MD = Path("docs/eval_8pdf_5metrics_report.md")

logger = logging.getLogger("verifiable_rag.eval.5metrics")


@dataclass(frozen=True, slots=True)
class RichEvalCase:
    """Normalized evaluation item supporting flat arrays and versioned suite wrappers."""

    case_id: str
    category: str
    query: str
    expected_sufficient: bool
    expected_sources: tuple[str, ...] = ()
    gold_values: tuple[str, ...] = ()
    source_values: tuple[str, ...] = ()
    gold_text_any: tuple[tuple[str, ...], ...] = ()
    expected_negative: bool = False
    note: str = ""

    def to_eval_case(self) -> EvalCase:
        return EvalCase(
            case_id=self.case_id,
            category=self.category,
            query=self.query,
            expected_sufficient=self.expected_sufficient,
            expected_sources=self.expected_sources,
            note=self.note,
        )


def _infer_source_values(gold_values: Sequence[str]) -> tuple[str, ...]:
    """Infer raw table operands from ``gold_values`` by dropping a 3rd value equal to ``|v0 - v1|``."""
    vals = [str(v).strip() for v in gold_values if str(v).strip()]
    if len(vals) == 3:
        try:
            c0 = _canonicalize_decimal_str(vals[0])
            c1 = _canonicalize_decimal_str(vals[1])
            c2 = _canonicalize_decimal_str(vals[2])
            if c0 and c1 and c2:
                d0, d1, d2 = Decimal(c0), Decimal(c1), Decimal(c2)
                if abs(abs(d0 - d1) - d2) <= Decimal("1"):
                    return (vals[0], vals[1])
        except InvalidOperation:
            pass
    return tuple(vals)


def load_rich_eval_suite(
    suite_path: Path,
    *,
    fallback_gold_numbers: dict[str, tuple[str, ...]] | None = None,
    fallback_gold_text: dict[str, tuple[tuple[str, ...], ...]] | None = None,
) -> tuple[dict[str, Any], list[RichEvalCase]]:
    """Load either a legacy JSON list or a versioned ``{suite_version, cases}`` JSON object."""
    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        meta = {
            "suite_version": raw.get("suite_version", "unversioned"),
            "created_at_utc": raw.get("created_at_utc"),
            "corpus_target": raw.get("corpus_target"),
            "provenance": raw.get("provenance", []),
        }
        rows = raw.get("cases", [])
    elif isinstance(raw, list):
        meta = {
            "suite_version": "legacy-v2",
            "created_at_utc": None,
            "corpus_target": None,
            "provenance": [str(suite_path)],
        }
        rows = raw
    else:
        raise ValueError(f"Định dạng file đánh giá không hợp lệ: '{suite_path}'")

    fb_nums = fallback_gold_numbers or {}
    fb_txt = fallback_gold_text or {}
    cases: list[RichEvalCase] = []

    for idx, row in enumerate(rows, start=1):
        cid = str(row.get("case_id") or f"Q{idx:02d}")
        raw_gold = tuple(str(v).strip() for v in (row.get("gold_values") or []) if str(v).strip())
        gold_vals = raw_gold or fb_nums.get(cid, ())
        explicit_src_vals = tuple(
            str(v).strip() for v in (row.get("source_values") or []) if str(v).strip()
        )
        src_vals = explicit_src_vals or _infer_source_values(gold_vals)
        cases.append(
            RichEvalCase(
                case_id=cid,
                category=str(row.get("category") or "general"),
                query=str(row["query"]).strip(),
                expected_sufficient=bool(row["expected_sufficient"]),
                expected_sources=tuple(
                    str(s).strip() for s in (row.get("expected_sources") or []) if str(s).strip()
                ),
                gold_values=gold_vals,
                source_values=src_vals,
                gold_text_any=fb_txt.get(cid, ()),
                expected_negative=bool(row.get("expected_negative", False)),
                note=str(row.get("note", "")),
            )
        )

    return meta, cases


def _is_multi_company_comparison(case: RichEvalCase) -> bool:
    """Return True when ``expected_sources`` lists two distinct companies (e.g. C07, C08)."""
    if len(case.expected_sources) < 2:
        return False
    # MWG Q1 & Q2 are alternative acceptable sources for the same company (Q01/Q02/Q07)
    stems = {s.split("_")[0].split("-")[0].lower() for s in case.expected_sources}
    return len(stems) >= 2 and "comparison" in case.category.lower()


def evaluate_retrieval_accuracy(
    case: RichEvalCase,
    res: GeneratedAnswer,
) -> tuple[bool, bool, bool]:
    """Return ``(retrieval_ok, source_hit, value_hit)`` for an in-scope case."""
    if not res.retrieved_chunks:
        return False, False, False

    retrieved_files = {c.source_file for c in res.retrieved_chunks}
    if not case.expected_sources:
        source_hit = True
    elif _is_multi_company_comparison(case):
        source_hit = all(src in retrieved_files for src in case.expected_sources)
    else:
        source_hit = any(src in retrieved_files for src in case.expected_sources)

    combined_text = "\n".join(c.text for c in res.retrieved_chunks)
    retrieved_nums = _extract_canonical_number_set(combined_text)
    norm_combined = unicodedata.normalize("NFC", combined_text).lower()

    value_hit = True
    for raw_val in case.source_values:
        canon = _canonicalize_decimal_str(raw_val)
        if not (raw_val in combined_text or (canon is not None and canon in retrieved_nums)):
            value_hit = False
            break

    if value_hit and case.gold_text_any:
        for synonyms in case.gold_text_any:
            if not any(
                unicodedata.normalize("NFC", term).lower() in norm_combined for term in synonyms
            ):
                value_hit = False
                break

    return (source_hit and value_hit), source_hit, value_hit


def evaluate_citation_accuracy(
    case: RichEvalCase,
    res: GeneratedAnswer,
    eff_sufficient: bool,
) -> bool:
    """Return True iff an accepted in-scope answer cites valid expected source file(s) only."""
    if not eff_sufficient or not res.citations:
        return False
    cited_files = {c.source_file for c in res.citations}
    if not case.expected_sources:
        return True
    allowed = set(case.expected_sources)
    if not cited_files.issubset(allowed):
        return False
    if _is_multi_company_comparison(case):
        return all(src in cited_files for src in case.expected_sources)
    return bool(cited_files & allowed)


def evaluate_numeric_accuracy(
    case: RichEvalCase,
    res: GeneratedAnswer,
    eff_sufficient: bool,
) -> tuple[bool | None, list[str], list[str]]:
    """Return ``(numeric_ok, expected_items, missing_items)`` with negative-sign verification."""
    val_ok, expected_items, missing_items = _check_value_correct(
        answer=res.answer,
        eff_sufficient=eff_sufficient,
        gold_numbers=case.gold_values,
        gold_text_any=case.gold_text_any,
    )
    if val_ok is None:
        return None, expected_items, missing_items
    if not val_ok:
        return False, expected_items, missing_items
    if res.number_verification is not None and not res.number_verification.ok:
        return False, expected_items, [*missing_items, "verify_numbers_failed"]
    if case.expected_negative:
        cleaned = strip_citations(res.answer)
        has_neg_syntax = any(
            is_negative_token(tok)
            for tok in (res.number_verification.exact_numbers if res.number_verification else ())
        ) or ("-" in cleaned) or ("(" in cleaned)
        if not (has_neg_syntax or has_negative_prose_cue(cleaned)):
            return False, expected_items, [*missing_items, "missing_negative_sign"]
    return True, expected_items, []


def _generate_with_backoff(
    generator: RAGAnswerGenerator,
    query: str,
    *,
    max_retries: int = 4,
    base_delay_sec: float = 5.0,
) -> GeneratedAnswer:
    """Invoke ``generator.generate(query)`` with bounded retry on transient 429/rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return generator.generate(query)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            is_transient = any(
                k in msg for k in ("429", "resource_exhausted", "quota", "rate", "503", "unavailable")
            )
            if not is_transient or attempt >= max_retries:
                raise
            last_exc = exc
            wait_s = base_delay_sec * (2**attempt)
            logger.warning(
                "Transient LLM error (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1,
                max_retries,
                exc,
                wait_s,
            )
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def evaluate_suite_5metrics(
    *,
    suite_name: str,
    suite_path: Path,
    generator: RAGAnswerGenerator,
    threshold: float = 0.50,
    fallback_gold_numbers: dict[str, tuple[str, ...]] | None = None,
    fallback_gold_text: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    inter_call_delay_sec: float = 0.0,
) -> dict[str, Any]:
    """Run one evaluation suite and return strictly separated 5-metric summary + per-case logs."""
    suite_meta, cases = load_rich_eval_suite(
        suite_path,
        fallback_gold_numbers=fallback_gold_numbers,
        fallback_gold_text=fallback_gold_text,
    )

    in_scope_total = 0
    negatives_total = 0
    retrieval_ok_count = 0
    source_hit_count = 0
    value_hit_count = 0
    numeric_evaluable = 0
    numeric_ok_count = 0
    citation_ok_count = 0
    in_scope_answered = 0
    false_refusal = 0
    false_accept = 0
    overall_pass = 0

    all_latencies: list[float] = []
    in_scope_latencies: list[float] = []
    case_records: list[dict[str, Any]] = []

    print(
        f"\n=== Evaluating {suite_name} ({len(cases)} cases | version={suite_meta['suite_version']}) ===",
        flush=True,
    )
    for idx, case in enumerate(cases, start=1):
        res = _generate_with_backoff(generator, case.query)
        top_score = res.retrieved_chunks[0].rerank_score if res.retrieved_chunks else 0.0
        case_passed, eff_suff, eff_reason = _evaluate_outcome_at_threshold(
            case.to_eval_case(), res, threshold
        )
        if case_passed:
            overall_pass += 1

        if case.expected_sufficient:
            in_scope_total += 1
            ret_ok, src_hit, val_hit = evaluate_retrieval_accuracy(case, res)
            if ret_ok:
                retrieval_ok_count += 1
            if src_hit:
                source_hit_count += 1
            if val_hit:
                value_hit_count += 1

            if eff_suff:
                in_scope_answered += 1
            else:
                false_refusal += 1

            num_ok, expected_items, missing_items = evaluate_numeric_accuracy(
                case, res, eff_suff
            )
            if num_ok is not None:
                numeric_evaluable += 1
                if num_ok:
                    numeric_ok_count += 1

            cite_ok = evaluate_citation_accuracy(case, res, eff_suff)
            if cite_ok:
                citation_ok_count += 1
            in_scope_latencies.append(float(res.latency_ms))
        else:
            negatives_total += 1
            ret_ok, src_hit, val_hit = None, None, None
            num_ok, expected_items, missing_items = None, [], []
            cite_ok = None
            if eff_suff:
                false_accept += 1

        all_latencies.append(float(res.latency_ms))
        cite_labels = [f"{c.source_file}#p.{c.page}:{c.chunk_id}" for c in res.citations]
        status = "PASS" if case_passed else "FAIL"
        print(
            f"  [{idx:02d}/{len(cases):02d}] {status} {case.case_id} ({case.category}) | "
            f"ret={ret_ok} num={num_ok} cite={cite_ok} | suff={eff_suff}/{case.expected_sufficient} | "
            f"score={top_score:.4f} | reason={eff_reason} | {res.latency_ms:.0f}ms",
            flush=True,
        )

        case_records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "query": case.query,
                "expected_sufficient": case.expected_sufficient,
                "has_sufficient_context": eff_suff,
                "passed": case_passed,
                "retrieval_ok": ret_ok,
                "retrieval_source_hit": src_hit,
                "retrieval_value_hit": val_hit,
                "numeric_ok": num_ok,
                "citation_ok": cite_ok,
                "expected_values": expected_items,
                "missing_values": missing_items,
                "top_rerank_score": top_score,
                "guardrail_reason": eff_reason,
                "latency_ms": round(float(res.latency_ms), 1),
                "citations": cite_labels,
                "number_verification_ok": (
                    res.number_verification.ok if res.number_verification is not None else None
                ),
                "unverified_numbers": (
                    res.number_verification.unverified_numbers
                    if res.number_verification is not None
                    else []
                ),
                "misattributed_numbers": (
                    res.number_verification.misattributed_numbers
                    if res.number_verification is not None
                    else []
                ),
                "llm_replay_status": res.llm_replay_status,
            }
        )

        if inter_call_delay_sec > 0 and idx < len(cases) and res.llm_replay_status != "replay":
            # Only pause when we actually called the LLM (not early refused)
            if eff_reason not in {"scope_or_period_mismatch", "low_rerank_score", "no_candidates"}:
                time.sleep(inter_call_delay_sec)

    def _pct(num: int, den: int) -> float:
        return round((num / den * 100.0) if den else 0.0, 2)

    return {
        "suite_name": suite_name,
        "suite_path": str(suite_path),
        "suite_meta": suite_meta,
        "total": len(cases),
        "in_scope_total": in_scope_total,
        "negatives_total": negatives_total,
        "overall_pass": overall_pass,
        "overall_pass_rate_pct": _pct(overall_pass, len(cases)),
        "metrics": {
            "retrieval_accuracy": {
                "correct": retrieval_ok_count,
                "total": in_scope_total,
                "pct": _pct(retrieval_ok_count, in_scope_total),
                "source_hit": source_hit_count,
                "value_hit": value_hit_count,
            },
            "numeric_accuracy": {
                "correct": numeric_ok_count,
                "total": numeric_evaluable,
                "pct": _pct(numeric_ok_count, numeric_evaluable),
            },
            "citation_accuracy": {
                "correct": citation_ok_count,
                "total": in_scope_total,
                "pct": _pct(citation_ok_count, in_scope_total),
                "on_answered_correct": citation_ok_count,
                "on_answered_total": in_scope_answered,
                "on_answered_pct": _pct(citation_ok_count, in_scope_answered),
            },
            "false_refusal": {
                "count": false_refusal,
                "total_in_scope": in_scope_total,
                "rate_pct": _pct(false_refusal, in_scope_total),
            },
            "false_accept": {
                "count": false_accept,
                "total_negatives": negatives_total,
                "rate_pct": _pct(false_accept, negatives_total),
            },
        },
        "latency_all": _latency_stats(all_latencies),
        "latency_in_scope": _latency_stats(in_scope_latencies),
        "cases": case_records,
    }


def _git_info() -> dict[str, Any]:
    return collect_git_metadata()


def _corpus_info(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    return collect_corpus_metadata(manifest_path)


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown summary with 5 separated metrics per suite."""
    cfg = report["config"]
    corpus = report["corpus"]
    git = report["git"]
    run_id = report.get("run_id") or (report.get("reproducibility") or {}).get("run_id") or "n/a"
    git_tag = git.get("tag")
    tag_note = f", tag=`{git_tag}`" if git_tag else ""
    lines = [
        "# Báo cáo đánh giá 5 chỉ số trên Corpus 8 PDF / 1.357 Chunks",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Thời điểm chạy (UTC)**: `{report['generated_at_utc']}`",
        f"- **Git commit / branch**: `{git.get('short_commit')}` (`{git.get('branch')}`{tag_note})",
        f"- **Corpus**: `{corpus.get('pdf_count')} PDF` / `{corpus.get('total_chunks')} chunks` (`corpus_signature={corpus.get('corpus_signature')}`)",
        f"- **Cấu hình**: `provider={cfg['provider']}`, `model={cfg['llm_model']}`, `embedding={cfg['embedding_model']}`, `reranker={cfg['reranker_model']}`, `threshold={cfg['threshold_min_rerank_score']:.2f}`, `cache_disabled={cfg['cache_disabled']}`",
        "",
        "## Bảng 5 chỉ số tách riêng theo từng tập đánh giá",
        "",
        "| Tập đánh giá | Phiên bản | Tổng câu | Độ đúng truy xuất (`retrieval`) | Độ đúng số liệu (`numeric`) | Trích dẫn (`citation`) | Từ chối sai (`false refusal`) | Chấp nhận sai (`false accept`) | Latency p50 / p95 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname, s in report["suites"].items():
        m = s["metrics"]
        r = m["retrieval_accuracy"]
        n = m["numeric_accuracy"]
        c = m["citation_accuracy"]
        fr = m["false_refusal"]
        fa = m["false_accept"]
        lat = s["latency_all"]
        lines.append(
            f"| `{sname}` | `{s['suite_meta']['suite_version']}` | {s['total']} ({s['in_scope_total']}+/{s['negatives_total']}-) | "
            f"**{r['correct']}/{r['total']}** ({r['pct']:.1f}%) | "
            f"**{n['correct']}/{n['total']}** ({n['pct']:.1f}%) | "
            f"**{c['correct']}/{c['total']}** ({c['pct']:.1f}%) | "
            f"**{fr['count']}/{fr['total_in_scope']}** ({fr['rate_pct']:.1f}%) | "
            f"**{fa['count']}/{fa['total_negatives']}** ({fa['rate_pct']:.1f}%) | "
            f"{lat['p50_ms']:.0f} / {lat['p95_ms']:.0f} ms |"
        )
    lines.append("")
    lines.append("## Ghi chú các câu chưa đạt (nếu có)")
    lines.append("")
    any_fail = False
    for sname, s in report["suites"].items():
        for rec in s["cases"]:
            if not rec["passed"] or rec["numeric_ok"] is False or rec["citation_ok"] is False or rec["retrieval_ok"] is False:
                any_fail = True
                lines.append(
                    f"- `{sname}/{rec['case_id']}` ({rec['category']}): "
                    f"ret={rec['retrieval_ok']}, num={rec['numeric_ok']}, cite={rec['citation_ok']}, "
                    f"suff={rec['has_sufficient_context']}/{rec['expected_sufficient']}, "
                    f"reason=`{rec['guardrail_reason']}`, missing=`{rec['missing_values']}`, "
                    f"unverified=`{rec['unverified_numbers']}`, misattributed=`{rec['misattributed_numbers']}`"
                )
    if not any_fail:
        lines.append("- Không có câu nào lỗi trên cả 3 tập.")
    lines.append("")
    return "\n".join(lines)


def run_corpus_5metrics_eval(
    *,
    db_path: str = DEFAULT_DB_PATH,
    eval_45_file: Path = DEFAULT_EVAL_45_PATH,
    holdout_25_file: Path = DEFAULT_HOLDOUT_25_PATH,
    holdout_fresh_file: Path = DEFAULT_FRESH_HOLDOUT_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    threshold: float = 0.50,
    provider: str = "gemini",
    llm_model: str | None = None,
    output_json: Path = DEFAULT_REPORT_JSON,
    output_md: Path = DEFAULT_REPORT_MD,
    inter_call_delay_sec: float = 0.5,
) -> dict[str, Any]:
    """Run uncached evaluation on all 3 suites and persist JSON + Markdown 5-metric reports."""
    # Force LLM replay/record cache OFF so every measurement reflects fresh model quality
    prev_replay = os.environ.get("RAG_LLM_REPLAY")
    prev_record = os.environ.get("RAG_LLM_RECORD")
    os.environ["RAG_LLM_REPLAY"] = "0"
    os.environ["RAG_LLM_RECORD"] = "0"

    try:
        config = GuardrailConfig.from_env().model_copy(update={"min_rerank_score": threshold})
        generator = RAGAnswerGenerator(
            db_path=db_path,
            guardrail_config=config,
            provider=provider,
            llm_model=llm_model,
            require_llm=(provider in {"gemini", "openai"}),
        )

        suites_out: dict[str, Any] = {}
        suite_specs = [
            ("eval_45", eval_45_file, _EVAL_45_GOLD_NUMBERS, _EVAL_45_GOLD_TEXT_ANY),
            ("holdout_25", holdout_25_file, {}, {}),
            ("holdout_fresh_24", holdout_fresh_file, {}, {}),
        ]
        for sname, spath, fb_num, fb_txt in suite_specs:
            suites_out[sname] = evaluate_suite_5metrics(
                suite_name=sname,
                suite_path=spath,
                generator=generator,
                threshold=threshold,
                fallback_gold_numbers=fb_num,
                fallback_gold_text=fb_txt,
                inter_call_delay_sec=inter_call_delay_sec,
            )

        # Resolve actual model name from first answered case if generator.llm_model is None
        resolved_model = generator.llm_model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        generated_at = datetime.now(timezone.utc).isoformat()
        repro_meta = build_run_metadata(
            run_prefix="eval8pdf",
            timestamp_utc=generated_at,
            manifest_path=manifest_path,
            provider=provider,
            llm_model=resolved_model,
            embedding_model=DEFAULT_EMBEDDING_MODEL,
            reranker_model=DEFAULT_RERANKER_MODEL,
            threshold_min_rerank_score=threshold,
            cache_disabled=True,
            dataset_paths={
                "eval_45": eval_45_file,
                "holdout_25": holdout_25_file,
                "holdout_fresh_24": holdout_fresh_file,
            },
        )

        report = {
            "schema_version": 1,
            "run_id": repro_meta["run_id"],
            "generated_at_utc": generated_at,
            "git": repro_meta["git"],
            "corpus": repro_meta["corpus"],
            "reproducibility": repro_meta,
            "config": {
                "threshold_min_rerank_score": threshold,
                "provider": provider,
                "llm_model": resolved_model,
                "embedding_model": DEFAULT_EMBEDDING_MODEL,
                "reranker_model": DEFAULT_RERANKER_MODEL,
                "db_path": db_path,
                "cache_disabled": True,
                "strict_scope_match": config.strict_scope_match,
                "strict_number_verification": config.strict_number_verification,
            },
            "suites": suites_out,
        }

        atomic_write_json(output_json, report)
        md_text = render_markdown_report(report)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(md_text, encoding="utf-8")
        print(f"\nSaved JSON report -> {output_json}")
        print(f"Saved Markdown report -> {output_md}")
        return report
    finally:
        if prev_replay is None:
            os.environ.pop("RAG_LLM_REPLAY", None)
        else:
            os.environ["RAG_LLM_REPLAY"] = prev_replay
        if prev_record is None:
            os.environ.pop("RAG_LLM_RECORD", None)
        else:
            os.environ["RAG_LLM_RECORD"] = prev_record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá tách riêng 5 chỉ số trên corpus 8 PDF (cache tắt)."
    )
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--eval-45", type=Path, default=DEFAULT_EVAL_45_PATH)
    parser.add_argument("--holdout-25", type=Path, default=DEFAULT_HOLDOUT_25_PATH)
    parser.add_argument("--holdout-fresh", type=Path, default=DEFAULT_FRESH_HOLDOUT_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--provider", choices=["gemini", "openai", "mock"], default="gemini")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_corpus_5metrics_eval(
        db_path=args.db_path,
        eval_45_file=args.eval_45,
        holdout_25_file=args.holdout_25,
        holdout_fresh_file=args.holdout_fresh,
        manifest_path=args.manifest_path,
        threshold=args.threshold,
        provider=args.provider,
        llm_model=args.llm_model,
        output_json=args.output_json,
        output_md=args.output_md,
        inter_call_delay_sec=args.delay,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
