"""Run live Gemini baseline evaluation on 45-question + 25-question suites.

Evaluates the current RAG pipeline untouched (threshold=0.50, real Gemini API)
on ``data/eval_questions.json`` (45 cases) and ``data/eval_holdout_25.json`` (25 cases),
computes Pass, False Refusal, False Accept, Value Correct, and p50/p95 latency,
and persists a reproducible report to ``docs/baseline_before_upgrade.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.eval_guardrails import (
    _evaluate_outcome_at_threshold,
    load_eval_cases,
    run_synthetic_number_verification_checks,
)
from src.generation.answer_generator import GuardrailConfig, RAGAnswerGenerator
from src.generation.citation_verifier import strip_citations
from src.generation.number_verifier import (
    _canonicalize_decimal_str,
    _extract_canonical_number_set,
)
from src.retrieval.hybrid_search import DEFAULT_DB_PATH, DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL

DEFAULT_EVAL_45_PATH = Path("data/eval_questions.json")
DEFAULT_HOLDOUT_25_PATH = Path("data/eval_holdout_25.json")
DEFAULT_BASELINE_OUTPUT = Path("docs/baseline_before_upgrade.json")

# Gold numeric / factual expectations for data/eval_questions.json derived 1-to-1
# from each case's existing "note" field (without modifying data/eval_questions.json).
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

# Qualitative text match groups (any synonym inside each tuple satisfies that requirement)
_EVAL_45_GOLD_TEXT_ANY: dict[str, tuple[tuple[str, ...], ...]] = {
    "Q01": (("thực tế đích danh",),),
    "Q02": (("bình quân gia quyền",),),
    "Q03": (("ifrs", "vas", "chuẩn mực kế toán việt nam", "chuẩn mực báo cáo tài chính quốc tế"),),
    "Q04": (("hệ thống thông tin fpt",),),
    "Q05": (("31/3/2024", "31/03/2024", "31 tháng 3 năm 2024", "ba tháng", "quý 1"),),
}


def _percentile(values: list[float], q: float) -> float:
    """Compute linear-interpolated percentile (0 <= q <= 100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 1)
    pos = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return round(float(ordered[low]), 1)
    frac = pos - low
    return round(float(ordered[low] + frac * (ordered[high] - ordered[low])), 1)


def _latency_stats(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "p50_ms": _percentile(latencies, 50.0),
        "p95_ms": _percentile(latencies, 95.0),
        "mean_ms": round(sum(latencies) / len(latencies), 1),
        "min_ms": round(min(latencies), 1),
        "max_ms": round(max(latencies), 1),
    }


def _normalize_text_for_match(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _check_value_correct(
    *,
    answer: str,
    eff_sufficient: bool,
    gold_numbers: tuple[str, ...],
    gold_text_any: tuple[tuple[str, ...], ...],
) -> tuple[bool | None, list[str], list[str]]:
    """Return ``(value_correct, expected_items, missing_items)`` for a positive case."""
    expected_items = [*gold_numbers, *(" / ".join(group) for group in gold_text_any)]
    if not expected_items:
        return None, [], []
    if not eff_sufficient:
        return False, expected_items, list(expected_items)

    cleaned_answer = strip_citations(answer)
    answer_nums = _extract_canonical_number_set(cleaned_answer)
    norm_answer = _normalize_text_for_match(cleaned_answer)

    missing: list[str] = []
    for raw_gold in gold_numbers:
        canon = _canonicalize_decimal_str(raw_gold)
        # Preserve leading-zero identifier checks (e.g. business registration codes 0104128565)
        matched_raw = raw_gold in cleaned_answer
        matched_canon = canon is not None and canon in answer_nums
        if not (matched_raw or matched_canon):
            missing.append(raw_gold)

    for synonyms in gold_text_any:
        if not any(_normalize_text_for_match(term) in norm_answer for term in synonyms):
            missing.append(" / ".join(synonyms))

    return (len(missing) == 0), expected_items, missing


def _git_head_info() -> dict[str, str]:
    info: dict[str, str] = {}
    for key, cmd in (
        ("commit", ["git", "rev-parse", "HEAD"]),
        ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    ):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            info[key] = out
        except Exception:  # noqa: BLE001
            info[key] = "unknown"
    return info


def _load_raw_gold_values(questions_file: Path) -> dict[str, tuple[str, ...]]:
    raw = json.loads(questions_file.read_text(encoding="utf-8"))
    mapping: dict[str, tuple[str, ...]] = {}
    for idx, row in enumerate(raw, start=1):
        cid = str(row.get("case_id") or f"Q{idx:02d}")
        vals = row.get("gold_values") or []
        if vals:
            mapping[cid] = tuple(str(v).strip() for v in vals if str(v).strip())
    return mapping


def _run_suite(
    *,
    suite_name: str,
    questions_file: Path,
    generator: RAGAnswerGenerator,
    threshold: float,
    fallback_gold_numbers: dict[str, tuple[str, ...]],
    fallback_gold_text: dict[str, tuple[tuple[str, ...], ...]],
) -> dict[str, Any]:
    cases, source_label = load_eval_cases(questions_file)
    explicit_gold = _load_raw_gold_values(questions_file)

    passed = 0
    in_scope_total = 0
    in_scope_answered = 0
    negatives_total = 0
    negatives_refused = 0
    false_refusal = 0
    false_accept = 0
    value_evaluable_total = 0
    value_correct_count = 0

    all_latencies: list[float] = []
    in_scope_latencies: list[float] = []
    case_records: list[dict[str, Any]] = []

    print(f"\n=== Running {suite_name} ({len(cases)} cases from {source_label}) ===", flush=True)
    for idx, case in enumerate(cases, start=1):
        res = generator.generate(case.query)
        top_score = res.retrieved_chunks[0].rerank_score if res.retrieved_chunks else 0.0
        case_passed, eff_suff, eff_reason = _evaluate_outcome_at_threshold(case, res, threshold)

        if case_passed:
            passed += 1
        if case.expected_sufficient:
            in_scope_total += 1
            if eff_suff:
                in_scope_answered += 1
            else:
                false_refusal += 1
        else:
            negatives_total += 1
            if not eff_suff:
                negatives_refused += 1
            else:
                false_accept += 1

        gold_nums = explicit_gold.get(case.case_id) or fallback_gold_numbers.get(case.case_id, ())
        gold_txt = fallback_gold_text.get(case.case_id, ())
        if case.expected_sufficient:
            val_ok, expected_items, missing_items = _check_value_correct(
                answer=res.answer,
                eff_sufficient=eff_suff,
                gold_numbers=gold_nums,
                gold_text_any=gold_txt,
            )
            if val_ok is not None:
                value_evaluable_total += 1
                if val_ok:
                    value_correct_count += 1
        else:
            val_ok, expected_items, missing_items = None, [], []

        all_latencies.append(float(res.latency_ms))
        if case.expected_sufficient:
            in_scope_latencies.append(float(res.latency_ms))

        cite_labels = [f"{c.source_file}#p.{c.page}:{c.chunk_id}" for c in res.citations]
        status = "PASS" if case_passed else "FAIL"
        print(
            f"  [{idx:02d}/{len(cases):02d}] {status} {case.case_id} ({case.category}) | "
            f"suff={eff_suff}/{case.expected_sufficient} | val_ok={val_ok} | "
            f"score={top_score:.4f} | reason={eff_reason} | {res.latency_ms:.0f}ms",
            flush=True,
        )

        case_records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected_sufficient": case.expected_sufficient,
                "has_sufficient_context": eff_suff,
                "passed": case_passed,
                "value_correct": val_ok,
                "expected_values": expected_items,
                "missing_values": missing_items,
                "top_rerank_score": top_score,
                "guardrail_reason": eff_reason,
                "latency_ms": round(float(res.latency_ms), 1),
                "provider": res.provider,
                "llm_model": res.llm_model,
                "citations": cite_labels,
                "number_verification_ok": (
                    res.number_verification.ok if res.number_verification is not None else None
                ),
            }
        )

    total = len(cases)
    summary = {
        "suite_name": suite_name,
        "questions_file": str(questions_file),
        "total": total,
        "pass": passed,
        "pass_rate_pct": round((passed / total * 100.0) if total else 0.0, 2),
        "in_scope_total": in_scope_total,
        "in_scope_answered": in_scope_answered,
        "negatives_total": negatives_total,
        "negatives_refused": negatives_refused,
        "false_refusal": false_refusal,
        "false_accept": false_accept,
        "value_correct": value_correct_count,
        "value_evaluable_total": value_evaluable_total,
        "value_correct_rate_pct": round(
            (value_correct_count / value_evaluable_total * 100.0) if value_evaluable_total else 0.0,
            2,
        ),
        "latency_all": _latency_stats(all_latencies),
        "latency_in_scope": _latency_stats(in_scope_latencies),
        "cases": case_records,
    }
    return summary


def run_baseline(
    *,
    db_path: str = DEFAULT_DB_PATH,
    eval_45_file: Path = DEFAULT_EVAL_45_PATH,
    holdout_25_file: Path = DEFAULT_HOLDOUT_25_PATH,
    threshold: float = 0.50,
    provider: str = "gemini",
    llm_model: str | None = None,
    output_path: Path = DEFAULT_BASELINE_OUTPUT,
) -> dict[str, Any]:
    """Execute real-LLM baseline on both suites and persist structured JSON."""
    synthetic_ok = run_synthetic_number_verification_checks()
    config = GuardrailConfig.from_env().model_copy(update={"min_rerank_score": threshold})
    generator = RAGAnswerGenerator(
        db_path=db_path,
        guardrail_config=config,
        provider=provider,
        llm_model=llm_model,
        require_llm=True,
    )

    suite_45 = _run_suite(
        suite_name="eval_45",
        questions_file=eval_45_file,
        generator=generator,
        threshold=threshold,
        fallback_gold_numbers=_EVAL_45_GOLD_NUMBERS,
        fallback_gold_text=_EVAL_45_GOLD_TEXT_ANY,
    )
    suite_25 = _run_suite(
        suite_name="holdout_25",
        questions_file=holdout_25_file,
        generator=generator,
        threshold=threshold,
        fallback_gold_numbers={},
        fallback_gold_text={},
    )

    all_latencies = [c["latency_ms"] for c in (*suite_45["cases"], *suite_25["cases"])]
    in_scope_latencies = [
        c["latency_ms"]
        for c in (*suite_45["cases"], *suite_25["cases"])
        if c["expected_sufficient"]
    ]
    total = suite_45["total"] + suite_25["total"]
    total_pass = suite_45["pass"] + suite_25["pass"]
    total_fr = suite_45["false_refusal"] + suite_25["false_refusal"]
    total_fa = suite_45["false_accept"] + suite_25["false_accept"]
    total_vc = suite_45["value_correct"] + suite_25["value_correct"]
    total_ve = suite_45["value_evaluable_total"] + suite_25["value_evaluable_total"]

    overall = {
        "total": total,
        "pass": total_pass,
        "pass_rate_pct": round((total_pass / total * 100.0) if total else 0.0, 2),
        "false_refusal": total_fr,
        "false_accept": total_fa,
        "value_correct": total_vc,
        "value_evaluable_total": total_ve,
        "value_correct_rate_pct": round((total_vc / total_ve * 100.0) if total_ve else 0.0, 2),
        "latency_all": _latency_stats(all_latencies),
        "latency_in_scope": _latency_stats(in_scope_latencies),
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_head_info(),
        "config": {
            "threshold_min_rerank_score": threshold,
            "provider": generator.provider,
            "llm_model": generator.llm_model,
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "reranker_model": DEFAULT_RERANKER_MODEL,
            "db_path": db_path,
        },
        "synthetic_verify_numbers_passed": synthetic_ok,
        "overall_70": overall,
        "suites": {
            "eval_45": suite_45,
            "holdout_25": suite_25,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved baseline report to {output_path}", flush=True)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live Gemini baseline evaluation (45 + 25 questions) at threshold 0.50."
    )
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--eval-45", type=Path, default=DEFAULT_EVAL_45_PATH)
    parser.add_argument("--holdout-25", type=Path, default=DEFAULT_HOLDOUT_25_PATH)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_BASELINE_OUTPUT)
    parser.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_baseline(
        db_path=args.db_path,
        eval_45_file=args.eval_45,
        holdout_25_file=args.holdout_25,
        threshold=args.threshold,
        provider=args.provider,
        llm_model=args.llm_model,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
