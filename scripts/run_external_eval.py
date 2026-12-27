#!/usr/bin/env python3
"""Independent external evaluation runner for user-authored held-out question sets (Phase C-SUPPORT).

Usage:
    python scripts/run_external_eval.py \\
        --questions /path/outside/repo/my_questions.json \\
        --runs 3 \\
        --out /path/outside/repo/results \\
        [--threshold 0.50] [--fact-store on|off]

Privacy & leakage guarantees:
- NEVER prints or writes raw question text to stdout, JSON summary, or Markdown report.
  Only aggregate metrics, category breakdowns, ``case_id``, ``route``, and ``guardrail_reason``
  are emitted.
- Forces LLM cache OFF and LLM replay OFF on every run so repeated runs measure true variance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow invoking as `python scripts/run_external_eval.py` from repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.evaluation.retrieval_snapshot import _is_value_supported_in_texts, _percentile  # noqa: E402
from src.generation.answer_generator import GuardrailConfig, RAGAnswerGenerator  # noqa: E402
from src.generation.schemas import GeneratedAnswer  # noqa: E402

_Z_95 = 1.959963984540054


def wilson_ci_95(hits: int, total: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval (returned as percentages 0..100)."""
    if total <= 0:
        return 0.0, 0.0
    p = hits / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - margin) * 100.0)
    high = min(100.0, (center + margin) * 100.0)
    return round(low, 2), round(high, 2)


def load_external_questions(path: Path) -> list[dict[str, Any]]:
    """Load external evaluation questions matching ``my_questions_template.json``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
    if not isinstance(rows, list):
        raise ValueError("Tệp câu hỏi phải là mảng JSON hoặc đối tượng có trường 'cases'.")

    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        query = str(row.get("query") or "").strip()
        if not query:
            continue
        cid = str(row.get("case_id") or f"EXT-{idx:03d}").strip()
        exp_src = row.get("source_file")
        exp_sources: list[str] = []
        if isinstance(exp_src, str) and exp_src.strip():
            exp_sources.append(exp_src.strip())
        elif isinstance(row.get("expected_sources"), list):
            exp_sources = [str(s).strip() for s in row["expected_sources"] if str(s).strip()]

        gold_vals = [str(v).strip() for v in (row.get("gold_values") or []) if str(v).strip()]
        normalized.append(
            {
                "case_id": cid,
                "query": query,
                "expected_sufficient": bool(row.get("expected_sufficient", True)),
                "gold_values": tuple(gold_vals),
                "expected_sources": exp_sources,
                "expected_page": row.get("page"),
                "category": str(row.get("category") or "uncategorized").strip() or "uncategorized",
            }
        )
    if not normalized:
        raise ValueError("Không tìm thấy câu hỏi hợp lệ nào (trường 'query' đang trống).")
    return normalized


def evaluate_single_answer(case: dict[str, Any], ans: GeneratedAnswer) -> dict[str, Any]:
    """Score one ``GeneratedAnswer`` WITHOUT retaining raw question text."""
    exp_suf = bool(case["expected_sufficient"])
    got_suf = bool(ans.has_sufficient_context)
    behavior_ok = got_suf == exp_suf
    false_accept = (not exp_suf) and got_suf
    false_refusal = exp_suf and (not got_suf)

    gold_vals: tuple[str, ...] = case["gold_values"]
    exp_sources: list[str] = case["expected_sources"]

    if exp_suf and gold_vals:
        if got_suf:
            val_ok_raw, missing_vals = _is_value_supported_in_texts(
                gold_numbers=gold_vals,
                gold_text_any=(),
                chunk_texts=[ans.answer],
            )
            value_ok: bool | None = bool(val_ok_raw)
        else:
            value_ok = False
            missing_vals = list(gold_vals)
    else:
        value_ok = None
        missing_vals = []

    if exp_suf and exp_sources:
        cited_files = {c.source_file for c in ans.citations}
        source_ok: bool | None = any(src in cited_files for src in exp_sources) if got_suf else False
    else:
        source_ok = None

    case_pass = (
        behavior_ok
        and (value_ok is not False)
        and (source_ok is not False)
    )

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "expected_sufficient": exp_suf,
        "has_sufficient_context": got_suf,
        "behavior_correct": behavior_ok,
        "value_correct": value_ok,
        "source_correct": source_ok,
        "case_pass": case_pass,
        "false_accept": false_accept,
        "false_refusal": false_refusal,
        "route": ans.answer_mode,
        "guardrail_reason": ans.guardrail_reason,
        "missing_gold_count": len(missing_vals),
        "latency_ms": round(float(ans.latency_ms), 2),
    }


def _summarize_run(run_idx: int, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    pos = [r for r in rows if r["expected_sufficient"]]
    neg = [r for r in rows if not r["expected_sufficient"]]
    val_eval = [r for r in rows if r["value_correct"] is not None]
    src_eval = [r for r in rows if r["source_correct"] is not None]

    pass_cnt = sum(1 for r in rows if r["case_pass"])
    beh_cnt = sum(1 for r in rows if r["behavior_correct"])
    val_cnt = sum(1 for r in val_eval if r["value_correct"])
    src_cnt = sum(1 for r in src_eval if r["source_correct"])
    fa_cnt = sum(1 for r in rows if r["false_accept"])
    fr_cnt = sum(1 for r in rows if r["false_refusal"])
    fs_cnt = sum(1 for r in rows if r["route"] == "fact_store")
    rag_cnt = sum(1 for r in rows if r["route"] == "rag")
    lats = [float(r["latency_ms"]) for r in rows]

    by_cat: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["category"]].append(r)
    for cat in sorted(grouped):
        g = grouped[cat]
        gp = sum(1 for r in g if r["case_pass"])
        gfa = sum(1 for r in g if r["false_accept"])
        gfr = sum(1 for r in g if r["false_refusal"])
        by_cat[cat] = {
            "total": len(g),
            "pass": gp,
            "pass_rate_pct": round(gp / len(g) * 100.0, 2) if g else 0.0,
            "wilson_95_ci": list(wilson_ci_95(gp, len(g))),
            "false_accept": gfa,
            "false_refusal": gfr,
        }

    failures = [
        {
            "case_id": r["case_id"],
            "category": r["category"],
            "route": r["route"],
            "guardrail_reason": r["guardrail_reason"],
            "false_accept": r["false_accept"],
            "false_refusal": r["false_refusal"],
            "value_correct": r["value_correct"],
            "source_correct": r["source_correct"],
        }
        for r in rows
        if not r["case_pass"]
    ]

    return {
        "run": run_idx,
        "total": total,
        "positives": len(pos),
        "negatives": len(neg),
        "pass": pass_cnt,
        "pass_rate_pct": round(pass_cnt / total * 100.0, 2) if total else 0.0,
        "pass_wilson_95_ci": list(wilson_ci_95(pass_cnt, total)),
        "behavior_correct": beh_cnt,
        "value_correct": val_cnt,
        "value_evaluable": len(val_eval),
        "value_rate_pct": round(val_cnt / len(val_eval) * 100.0, 2) if val_eval else 0.0,
        "value_wilson_95_ci": list(wilson_ci_95(val_cnt, len(val_eval))),
        "source_correct": src_cnt,
        "source_evaluable": len(src_eval),
        "source_rate_pct": round(src_cnt / len(src_eval) * 100.0, 2) if src_eval else 0.0,
        "false_accept": fa_cnt,
        "false_accept_wilson_95_ci": list(wilson_ci_95(fa_cnt, len(neg))),
        "false_refusal": fr_cnt,
        "false_refusal_wilson_95_ci": list(wilson_ci_95(fr_cnt, len(pos))),
        "route_counts": {"fact_store": fs_cnt, "rag": rag_cnt},
        "latency_ms": {
            "p50": _percentile(lats, 50.0),
            "p95": _percentile(lats, 95.0),
        },
        "by_category": by_cat,
        "failures": failures,
    }


def run_external_evaluation(
    *,
    questions_path: Path,
    runs: int,
    out_dir: Path,
    threshold: float = 0.50,
    fact_store_mode: str = "on",
    generator_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run ``runs`` independent cache-off/replay-off evaluations and write aggregate reports."""
    cases = load_external_questions(questions_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly disable cache & replay during every run
    prev_env = {k: os.environ.get(k) for k in ("RAG_LLM_CACHE", "RAG_LLM_REPLAY", "RAG_FACT_STORE")}
    os.environ["RAG_LLM_CACHE"] = "0"
    os.environ["RAG_LLM_REPLAY"] = "0"
    os.environ["RAG_FACT_STORE"] = fact_store_mode

    run_summaries: list[dict[str, Any]] = []
    per_case_history: dict[str, list[dict[str, Any]]] = defaultdict(list)

    try:
        gen = (
            generator_factory()
            if generator_factory is not None
            else RAGAnswerGenerator(
                guardrail_config=GuardrailConfig.from_env().model_copy(
                    update={"min_rerank_score": threshold}
                )
            )
        )
        for run_idx in range(1, runs + 1):
            run_rows: list[dict[str, Any]] = []
            for case in cases:
                ans = gen.generate(case["query"])
                scored = evaluate_single_answer(case, ans)
                run_rows.append(scored)
                per_case_history[case["case_id"]].append(scored)
            summary = _summarize_run(run_idx, run_rows)
            run_summaries.append(summary)
            print(
                f"[Run {run_idx}/{runs}] Pass={summary['pass']}/{summary['total']} "
                f"({summary['pass_rate_pct']}%) | Val={summary['value_correct']}/{summary['value_evaluable']} "
                f"| FR={summary['false_refusal']} | FA={summary['false_accept']} "
                f"| route(fs={summary['route_counts']['fact_store']}, rag={summary['route_counts']['rag']})",
                flush=True,
            )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Aggregate mean / range across runs + flapping cases (ZERO raw query text stored!)
    pass_rates = [r["pass_rate_pct"] for r in run_summaries]
    val_rates = [r["value_rate_pct"] for r in run_summaries]
    fa_counts = [r["false_accept"] for r in run_summaries]
    fr_counts = [r["false_refusal"] for r in run_summaries]

    flapping_cases: list[dict[str, Any]] = []
    for cid, hist in sorted(per_case_history.items()):
        states = [bool(h["case_pass"]) for h in hist]
        if len(set(states)) > 1:
            flapping_cases.append(
                {
                    "case_id": cid,
                    "category": hist[0]["category"],
                    "pass_per_run": states,
                    "routes": [h["route"] for h in hist],
                    "guardrail_reasons": [h["guardrail_reason"] for h in hist],
                }
            )

    # Majority-vote aggregate across runs for Wilson 95% CI
    total_cases = len(cases)
    maj_pass = sum(
        1
        for hist in per_case_history.values()
        if sum(1 for h in hist if h["case_pass"]) > len(hist) / 2
    )
    val_hist = [h for h in per_case_history.values() if h[0]["value_correct"] is not None]
    maj_val = sum(
        1 for hist in val_hist if sum(1 for h in hist if h["value_correct"]) > len(hist) / 2
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "held_out_independent",
        "runs": runs,
        "threshold": threshold,
        "fact_store_mode": fact_store_mode,
        "cache_disabled": True,
        "replay_disabled": True,
        "total_cases": total_cases,
        "aggregate": {
            "pass_rate_mean_pct": round(sum(pass_rates) / len(pass_rates), 2) if pass_rates else 0.0,
            "pass_rate_range_pct": [min(pass_rates), max(pass_rates)] if pass_rates else [0.0, 0.0],
            "majority_pass": maj_pass,
            "majority_pass_wilson_95_ci": list(wilson_ci_95(maj_pass, total_cases)),
            "value_rate_mean_pct": round(sum(val_rates) / len(val_rates), 2) if val_rates else 0.0,
            "value_rate_range_pct": [min(val_rates), max(val_rates)] if val_rates else [0.0, 0.0],
            "majority_value_wilson_95_ci": list(wilson_ci_95(maj_val, len(val_hist))),
            "false_accept_range": [min(fa_counts), max(fa_counts)] if fa_counts else [0, 0],
            "false_refusal_range": [min(fr_counts), max(fr_counts)] if fr_counts else [0, 0],
        },
        "flapping_cases": flapping_cases,
        "per_run": run_summaries,
    }

    (out_dir / "external_eval_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "external_eval_report.md").write_text(_render_markdown_report(report), encoding="utf-8")
    return report


def _render_markdown_report(report: dict[str, Any]) -> str:
    agg = report["aggregate"]
    lines = [
        "# Báo cáo Đánh giá Độc lập (Giữ kín — Independent Held-Out)",
        "",
        f"- **Số lần chạy (cache=OFF, replay=OFF)**: `{report['runs']}` | **Số câu**: `{report['total_cases']}` | **Ngưỡng**: `{report['threshold']}` | **`RAG_FACT_STORE`**: `{report['fact_store_mode']}`",
        f"- **Pass trung bình**: **{agg['pass_rate_mean_pct']}%** (khoảng `{agg['pass_rate_range_pct'][0]}% – {agg['pass_rate_range_pct'][1]}%`; Wilson 95% CI đa số: `{agg['majority_pass_wilson_95_ci'][0]}% – {agg['majority_pass_wilson_95_ci'][1]}%`)",
        f"- **Value Correct trung bình**: **{agg['value_rate_mean_pct']}%** (khoảng `{agg['value_rate_range_pct'][0]}% – {agg['value_rate_range_pct'][1]}%`; Wilson 95% CI đa số: `{agg['majority_value_wilson_95_ci'][0]}% – {agg['majority_value_wilson_95_ci'][1]}%`)",
        f"- **False Accept (khoảng các lần)**: `{agg['false_accept_range'][0]} – {agg['false_accept_range'][1]}` | **False Refusal**: `{agg['false_refusal_range'][0]} – {agg['false_refusal_range'][1]}`",
        "",
        "## Kết quả từng lần chạy",
        "",
        "| Lần | Pass | Wilson 95% CI (Pass) | Value Correct | Source Correct | False Refusal | False Accept | Route (`fact_store` / `rag`) | Độ trễ `p50 / p95` (ms) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["per_run"]:
        ci = r["pass_wilson_95_ci"]
        lines.append(
            f"| {r['run']} | {r['pass']}/{r['total']} ({r['pass_rate_pct']}%) | [{ci[0]}%, {ci[1]}%] | "
            f"{r['value_correct']}/{r['value_evaluable']} ({r['value_rate_pct']}%) | "
            f"{r['source_correct']}/{r['source_evaluable']} ({r['source_rate_pct']}%) | "
            f"{r['false_refusal']} | {r['false_accept']} | "
            f"{r['route_counts']['fact_store']} / {r['route_counts']['rag']} | "
            f"{r['latency_ms']['p50']} / {r['latency_ms']['p95']} |"
        )
    lines.append("")

    # Category breakdown from run 1
    if report["per_run"]:
        lines.append("## Phân rã theo nhóm (Lần 1)")
        lines.append("")
        lines.append("| Nhóm (`category`) | Pass | Wilson 95% CI | False Refusal | False Accept |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for cat, stats in report["per_run"][0]["by_category"].items():
            ci = stats["wilson_95_ci"]
            lines.append(
                f"| `{cat}` | {stats['pass']}/{stats['total']} ({stats['pass_rate_pct']}%) | "
                f"[{ci[0]}%, {ci[1]}%] | {stats['false_refusal']} | {stats['false_accept']} |"
            )
        lines.append("")

    lines.append("## Các `case_id` sai (không in nội dung câu hỏi)")
    lines.append("")
    any_fail = False
    for r in report["per_run"]:
        for f in r["failures"]:
            any_fail = True
            lines.append(
                f"- Lần {r['run']} | `{f['case_id']}` (`{f['category']}`) | route=`{f['route']}` | "
                f"guardrail_reason=`{f['guardrail_reason']}` | FA={f['false_accept']} | FR={f['false_refusal']} | val={f['value_correct']}"
            )
    if not any_fail:
        lines.append("- Không có `case_id` nào sai.")
    lines.append("")

    lines.append("## Các `case_id` đổi trạng thái giữa các lần (Flapping)")
    lines.append("")
    if not report["flapping_cases"]:
        lines.append("- Không có câu nào đổi trạng thái giữa các lần chạy.")
    else:
        for fl in report["flapping_cases"]:
            lines.append(
                f"- `{fl['case_id']}` (`{fl['category']}`): pass={fl['pass_per_run']}, "
                f"routes={fl['routes']}, reasons={fl['guardrail_reasons']}"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chạy đánh giá độc lập trên bộ câu hỏi ngoài repo (không in nội dung câu hỏi)."
    )
    parser.add_argument("--questions", type=Path, required=True, help="Đường dẫn file câu hỏi JSON ngoài repo.")
    parser.add_argument("--runs", type=int, default=3, help="Số lần chạy lặp lại (mặc định 3).")
    parser.add_argument("--out", type=Path, required=True, help="Thư mục lưu báo cáo JSON/Markdown ngoài repo.")
    parser.add_argument("--threshold", type=float, default=0.50, help="Ngưỡng min_rerank_score (mặc định 0.50).")
    parser.add_argument(
        "--fact-store",
        choices=("on", "off"),
        default="on",
        help="Bật/tắt đường Fact Store (mặc định: on).",
    )
    args = parser.parse_args(argv)

    run_external_evaluation(
        questions_path=args.questions,
        runs=max(1, args.runs),
        out_dir=args.out,
        threshold=args.threshold,
        fact_store_mode=args.fact_store,
    )
    print(f"Saved independent evaluation reports -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
