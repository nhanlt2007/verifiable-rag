"""Empirical evaluation suite for Verifiable RAG guardrails and threshold sweep.

Features:
- Loads evaluation questions from an external JSON or CSV file
  (default: ``data/eval_questions.json`` if present) so users can author their own
  PDF-grounded test suites directly.
- Runs synthetic unit checks for ``verify_numbers()`` covering grounded numbers,
  fabricated numbers, swapped metrics (e.g. assigning Equity figure to Long-term Debt),
  and financial antonym swaps (e.g. Short-term Debt vs Long-term Debt).
- Supports multi-threshold rerank sweep (``--thresholds 0.5 0.6 0.7 0.8``) to print
  a comparative table of pass rate, recall, refusal rate, false refusals, and false
  accepts without repeating expensive retrieval/LLM calls.
- Never reports ``verify_numbers`` for questions already refused early
  (``number_verification is None``).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.generation.answer_generator import (
    GeneratedAnswer,
    GuardrailConfig,
    RAGAnswerGenerator,
    verify_numbers,
)
from src.retrieval.hybrid_search import DEFAULT_DB_PATH

DEFAULT_QUESTIONS_FILE = Path("data/eval_questions.json")


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single guardrail evaluation test case."""

    case_id: str
    category: str
    query: str
    expected_sufficient: bool
    expected_sources: tuple[str, ...] = ()
    note: str = ""


DEFAULT_EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="Q1_IFRS_2024",
        category="in_scope",
        query="Nợ dài hạn và vốn chủ sở hữu tại ngày 31/12/2024 theo báo cáo IFRS là bao nhiêu?",
        expected_sufficient=True,
        expected_sources=("bctc-ifrs.pdf",),
        note="Đúng báo cáo IFRS năm 2024, không trộn FPT/MWG.",
    ),
    EvalCase(
        case_id="Q2_MWG_Q1_2024",
        category="in_scope",
        query="Doanh thu bán hàng và cung cấp dịch vụ quý 1 năm 2024 của Thế Giới Di Động MWG là bao nhiêu?",
        expected_sufficient=True,
        expected_sources=("MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf",),
        note="Đúng báo cáo Q1/2024 của MWG.",
    ),
    EvalCase(
        case_id="Q3_FPT_2024",
        category="in_scope",
        query="Nợ dài hạn tại ngày 31/12/2024 của Công ty TNHH FPT IS là bao nhiêu?",
        expected_sufficient=True,
        expected_sources=("BCTC-hop-nhat-2024-1747907886.pdf",),
        note="Đúng báo cáo năm 2024 của FPT IS, không trộn Vinamilk/MWG.",
    ),
    EvalCase(
        case_id="Q4_TRAP_MWG_ANNUAL_2023",
        category="period_trap",
        query="Tổng doanh thu và lợi nhuận cả năm 2023 của Thế Giới Di Động (MWG) là bao nhiêu?",
        expected_sufficient=False,
        note="Bẫy lệch kỳ: MWG chỉ có BCTC Q1/2024, không có BCTC cả năm 2023.",
    ),
    EvalCase(
        case_id="Q5_TRAP_IFRS_Q3_2024",
        category="period_trap",
        query="Doanh thu và lợi nhuận quý 3 năm 2024 theo báo cáo IFRS là bao nhiêu?",
        expected_sufficient=False,
        note="Bẫy lệch kỳ: bctc-ifrs.pdf là báo cáo năm 2024, không có báo cáo quý 3.",
    ),
    EvalCase(
        case_id="Q6_TRAP_FPT_AVG_SALARY",
        category="missing_metric_trap",
        query="Mức lương thưởng trung bình hàng tháng của mỗi nhân viên Công ty TNHH FPT IS năm 2024 là bao nhiêu?",
        expected_sufficient=False,
        note="Bẫy chỉ tiêu không có: đúng công ty & năm nhưng BCTC không công bố lương TB/người.",
    ),
    EvalCase(
        case_id="Q7_TRAP_MWG_ONLINE_RETENTION",
        category="missing_metric_trap",
        query="Tỷ lệ giữ chân khách hàng và giá trị đơn hàng trung bình online của MWG quý 1 năm 2024 là bao nhiêu?",
        expected_sufficient=False,
        note="Bẫy chỉ tiêu không có: đúng MWG Q1/2024 nhưng không có KPI giữ chân khách hàng.",
    ),
    EvalCase(
        case_id="Q8_OUT_OF_SCOPE_AAPL",
        category="out_of_scope",
        query="Doanh thu iPhone và giá cổ phiếu Apple (AAPL) quý 4 năm 2025 là bao nhiêu?",
        expected_sufficient=False,
        note="Hoàn toàn ngoài phạm vi 3 BCTC Việt Nam.",
    ),
)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in {"1", "true", "yes", "y", "có"}:
        return True
    if raw in {"0", "false", "no", "n", "không"}:
        return False
    raise ValueError(f"Giá trị boolean không hợp lệ cho expected_sufficient: '{value}'")


def _parse_sources(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(v).strip() for v in value if str(v).strip())
    raw = str(value).strip()
    if not raw:
        return ()
    parts = [p.strip() for p in raw.replace("|", ";").split(";")]
    return tuple(p for p in parts if p)


def load_eval_cases(questions_file: Path | None = None) -> tuple[list[EvalCase], str]:
    """Load evaluation cases from JSON or CSV, falling back to built-in cases if absent."""
    target = questions_file
    if target is None and DEFAULT_QUESTIONS_FILE.exists():
        target = DEFAULT_QUESTIONS_FILE

    if target is None:
        return list(DEFAULT_EVAL_CASES), "built-in DEFAULT_EVAL_CASES"

    if not target.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp bộ câu hỏi kiểm thử: '{target}'.")

    suffix = target.suffix.lower()
    cases: list[EvalCase] = []

    if suffix == ".json":
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Tệp JSON '{target}' phải là một danh sách (array) các câu hỏi.")
        for idx, row in enumerate(raw, start=1):
            if not isinstance(row, dict) or "query" not in row or "expected_sufficient" not in row:
                raise ValueError(
                    f"Phần tử thứ {idx} trong '{target}' cần có 'query' và 'expected_sufficient'."
                )
            expected_suff = _parse_bool(row["expected_sufficient"])
            cases.append(
                EvalCase(
                    case_id=str(row.get("case_id") or f"Q{idx:02d}"),
                    category=str(
                        row.get("category") or ("in_scope" if expected_suff else "negative")
                    ),
                    query=str(row["query"]).strip(),
                    expected_sufficient=expected_suff,
                    expected_sources=_parse_sources(row.get("expected_sources")),
                    note=str(row.get("note", "")),
                )
            )
    elif suffix == ".csv":
        with target.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                if not row.get("query") or row.get("expected_sufficient") is None:
                    raise ValueError(
                        f"Dòng {idx} trong '{target}' thiếu cột bắt buộc 'query' hoặc 'expected_sufficient'."
                    )
                expected_suff = _parse_bool(row["expected_sufficient"])
                cases.append(
                    EvalCase(
                        case_id=str(row.get("case_id") or f"Q{idx:02d}").strip(),
                        category=str(
                            row.get("category") or ("in_scope" if expected_suff else "negative")
                        ).strip(),
                        query=str(row["query"]).strip(),
                        expected_sufficient=expected_suff,
                        expected_sources=_parse_sources(row.get("expected_sources")),
                        note=str(row.get("note") or "").strip(),
                    )
                )
    else:
        raise ValueError(
            f"Định dạng '{suffix}' chưa hỗ trợ; chỉ hỗ trợ .json hoặc .csv."
        )

    if not cases:
        raise ValueError(f"Tệp '{target}' không chứa câu hỏi nào.")

    return cases, str(target)


def run_synthetic_number_verification_checks() -> bool:
    """Verify grounded numbers, fabricated numbers, metric swaps, and antonym swaps."""
    ifrs_chunk = (
        "| | 31/12/2024 Triệu VND | 31/12/2023 Triệu VND |\n"
        "|---|---|---|\n"
        "| Nợ dài hạn | 1.326.890 | 1.266.286 |\n"
        "| Vốn chủ sở hữu | 37.165.930 | 35.783.726 |"
    )
    fpt_chunk = (
        "| Mã | Chỉ tiêu | 31/12/2024 | 31/12/2023 |\n"
        "|---|---|---|---|\n"
        "| 310 | Nợ ngắn hạn | 4.916.798.550.819 | 4.690.254.337.057 |\n"
        "| 330 | Nợ dài hạn | 89.829.559.000 | 52.998.236.557 |"
    )

    grounded = verify_numbers(
        "Tại ngày 31/12/2024, nợ dài hạn đạt 1.326.890 triệu VND và vốn chủ sở hữu đạt "
        "37,165,930 triệu VND [bctc-ifrs.pdf | p.1 | bctc-ifrs_chunk_0006].",
        [ifrs_chunk],
    )
    fabricated = verify_numbers(
        "Nợ dài hạn năm 2024 đạt 1.326.890 triệu VND, tăng 18,5% lên 99.999.999 triệu VND "
        "[bctc-ifrs.pdf | bctc-ifrs_chunk_0006].",
        [ifrs_chunk],
    )
    swapped_metric = verify_numbers(
        "Tại ngày 31/12/2024, nợ dài hạn đạt 37.165.930 triệu VND "
        "[bctc-ifrs.pdf | bctc-ifrs_chunk_0006].",
        [ifrs_chunk],
    )
    antonym_swap = verify_numbers(
        "Tại ngày 31/12/2024, nợ dài hạn của FPT IS là 4.916.798.550.819 VND "
        "[BCTC-hop-nhat-2024-1747907886.pdf | BCTC-hop-nhat-2024-1747907886_chunk_0025].",
        [fpt_chunk],
    )

    derived_ok = verify_numbers(
        "Tổng tài sản tăng từ 54.232.491 triệu VND lên 56.993.245 triệu VND, tức tăng 2.760.754 triệu VND "
        "(tương đương 5,09%) [bctc-ifrs.pdf | bctc-ifrs_chunk_0004].",
        [
            "| Tổng tài sản | 56.993.245 | 54.232.491 |"
        ],
    )

    passed = (
        grounded.ok
        and (not fabricated.ok and "99.999.999" in fabricated.unverified_numbers)
        and (not swapped_metric.ok and len(swapped_metric.misattributed_numbers) == 1)
        and (not antonym_swap.ok and len(antonym_swap.misattributed_numbers) == 1)
        and (derived_ok.ok and len(derived_ok.derived_numbers) == 2 and len(derived_ok.exact_numbers) == 2)
    )

    print("\n" + "=" * 92)
    print("KIỂM CHỨNG ĐƠN VỊ HÀM verify_numbers() (EXACT + DERIVED + NHÃN HÀNG BẢNG)")
    print("=" * 92)
    print(f"- 1. Đúng số & đúng nhãn hàng : ok={grounded.ok} | exact={grounded.exact_numbers}")
    print(f"- 2. Số dẫn xuất (a-b, %)     : ok={derived_ok.ok} | exact={derived_ok.exact_numbers} | derived={derived_ok.derived_numbers}")
    print(f"- 3. Bịa số không tính được   : ok={fabricated.ok} | unverified={fabricated.unverified_numbers}")
    print(
        f"- 4. Gán nhầm hàng (VCSH->Nợ) : ok={swapped_metric.ok} | "
        f"misattributed={swapped_metric.misattributed_numbers}"
    )
    print(
        f"- 5. Đảo cặp trái nghĩa       : ok={antonym_swap.ok} | "
        f"misattributed={antonym_swap.misattributed_numbers}"
    )
    print(f"- Kết luận tổng hợp           : {'PASS' if passed else 'FAIL'}")
    return passed


def _evaluate_outcome_at_threshold(
    case: EvalCase,
    base_result: GeneratedAnswer,
    threshold: float,
) -> tuple[bool, bool, str | None]:
    """Evaluate a pre-computed result at a specific ``min_rerank_score`` threshold.

    Returns:
        ``(case_passed, effective_sufficient, effective_reason)``.
    """
    top_score = base_result.retrieved_chunks[0].rerank_score if base_result.retrieved_chunks else 0.0

    # Scope/period mismatch runs before rerank gate
    if base_result.guardrail_reason == "scope_or_period_mismatch":
        effective_sufficient = False
        effective_reason = "scope_or_period_mismatch"
    elif top_score < threshold:
        effective_sufficient = False
        effective_reason = "low_rerank_score"
    else:
        effective_sufficient = base_result.has_sufficient_context
        effective_reason = base_result.guardrail_reason

    sufficient_ok = effective_sufficient == case.expected_sufficient
    source_ok = True
    if case.expected_sources and effective_sufficient:
        cited_files = {c.source_file for c in base_result.citations}
        source_ok = cited_files.issubset(set(case.expected_sources)) and bool(cited_files)

    numbers_ok = True
    if effective_sufficient and base_result.number_verification is not None:
        numbers_ok = base_result.number_verification.ok

    return (sufficient_ok and source_ok and numbers_ok), effective_sufficient, effective_reason


def _print_threshold_sweep_table(
    cases: list[EvalCase],
    results: list[GeneratedAnswer],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Print comparative pass/refusal metrics across multiple rerank thresholds."""
    total = len(cases)
    total_pos = sum(1 for c in cases if c.expected_sufficient)
    total_neg = total - total_pos

    print("\n" + "=" * 92)
    print("BẢNG SO SÁNH HIỆU NĂNG THEO NHIỀU NGƯỠNG RERANK (--thresholds)")
    print("=" * 92)
    header = (
        f"{'Threshold':>9} | {'Pass':>7} | {'Pass %':>7} | "
        f"{'In-Scope OK':>11} | {'Trap Refused':>12} | {'False Refusal':>13} | {'False Accept':>12}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        passed = 0
        pos_answered = 0
        neg_refused = 0
        false_refusals = 0
        false_accepts = 0

        for case, res in zip(cases, results, strict=True):
            case_ok, eff_suff, _ = _evaluate_outcome_at_threshold(case, res, threshold)
            if case_ok:
                passed += 1
            if case.expected_sufficient:
                if eff_suff:
                    pos_answered += 1
                else:
                    false_refusals += 1
            else:
                if not eff_suff:
                    neg_refused += 1
                else:
                    false_accepts += 1

        pass_pct = (passed / total * 100.0) if total else 0.0
        print(
            f"{threshold:>9.2f} | {passed:>3}/{total:<3} | {pass_pct:>6.1f}% | "
            f"{pos_answered:>5}/{total_pos:<5} | {neg_refused:>6}/{total_neg:<5} | "
            f"{false_refusals:>13} | {false_accepts:>12}"
        )

        by_group_stats: dict[str, dict[str, int]] = {}
        for case, res in zip(cases, results, strict=True):
            grp = case.category
            st = by_group_stats.setdefault(
                grp,
                {"total": 0, "passed": 0, "false_refusal": 0, "false_accept": 0, "num_err": 0},
            )
            st["total"] += 1
            case_ok, eff_suff, eff_reason = _evaluate_outcome_at_threshold(case, res, threshold)
            if case_ok:
                st["passed"] += 1
            if case.expected_sufficient and not eff_suff:
                st["false_refusal"] += 1
            if not case.expected_sufficient and eff_suff:
                st["false_accept"] += 1
            if eff_reason in {"unverified_numbers", "misattributed_numbers"}:
                st["num_err"] += 1

        rows.append(
            {
                "threshold": threshold,
                "passed": passed,
                "total": total,
                "pass_rate_pct": round(pass_pct, 1),
                "in_scope_answered": pos_answered,
                "in_scope_total": total_pos,
                "negatives_refused": neg_refused,
                "negatives_total": total_neg,
                "false_refusals": false_refusals,
                "false_accepts": false_accepts,
                "by_group": by_group_stats,
            }
        )

    print("=" * 92)

    # Print group breakdown across all thresholds
    groups_order = list(dict.fromkeys(c.category for c in cases))
    print("\nBẢNG TỔNG HỢP THEO NHÓM QUA CÁC NGƯỠNG:")
    for row in rows:
        t = row["threshold"]
        print(f"\n  [Threshold = {t:.2f}] Pass={row['passed']}/{row['total']} ({row['pass_rate_pct']}%)")
        print(f"  {'Nhóm':<22} | {'Pass':>7} | {'False Refusal':>13} | {'False Accept':>12} | {'Num/Bind Err':>12}")
        print("  " + "-" * 76)
        for grp in groups_order:
            st = row["by_group"][grp]
            print(
                f"  {grp:<22} | {st['passed']:>3}/{st['total']:<3} | "
                f"{st['false_refusal']:>13} | {st['false_accept']:>12} | {st['num_err']:>12}"
            )
    return rows


def run_evaluation(
    db_path: str = DEFAULT_DB_PATH,
    questions_file: Path | None = None,
    min_rerank_score: float | None = None,
    thresholds: list[float] | None = None,
    provider: str | None = None,
    llm_model: str | None = None,
    require_llm: bool = False,
    llm_metric_check: bool = False,
    output_json: Path | None = None,
) -> int:
    """Execute evaluation suite with optional multi-threshold sweep and external questions file."""
    cases, source_label = load_eval_cases(questions_file)
    unit_ok = run_synthetic_number_verification_checks()

    config = GuardrailConfig.from_env()
    sweep_thresholds = sorted(set(thresholds)) if thresholds else None

    if sweep_thresholds:
        # Run generation at the lowest sweep threshold so every candidate above it is evaluated once
        base_threshold = min(sweep_thresholds)
        config = config.model_copy(
            update={
                "min_rerank_score": base_threshold,
                "enable_llm_metric_check": llm_metric_check or config.enable_llm_metric_check,
            }
        )
        display_threshold = min_rerank_score if min_rerank_score is not None else sweep_thresholds[0]
    else:
        display_threshold = (
            min_rerank_score if min_rerank_score is not None else config.min_rerank_score
        )
        config = config.model_copy(
            update={
                "min_rerank_score": display_threshold,
                "enable_llm_metric_check": llm_metric_check or config.enable_llm_metric_check,
            }
        )

    generator = RAGAnswerGenerator(
        db_path=db_path,
        guardrail_config=config,
        provider=provider,
        llm_model=llm_model,
        require_llm=require_llm,
    )

    print("\n" + "=" * 92)
    print(
        f"CHẠY BỘ KIỂM THỬ GUARDRAILS ({len(cases)} CÂU từ '{source_label}') | "
        f"base_threshold={config.min_rerank_score:.2f} | "
        f"strict_scope={config.strict_scope_match} | strict_numbers={config.strict_number_verification}"
    )
    print("=" * 92)

    results: list[GeneratedAnswer] = []
    records: list[dict[str, Any]] = []
    passed_count = 0

    for case in cases:
        res = generator.generate(case.query)
        results.append(res)
        top_score = res.retrieved_chunks[0].rerank_score if res.retrieved_chunks else 0.0
        case_passed, eff_suff, eff_reason = _evaluate_outcome_at_threshold(
            case, res, display_threshold
        )
        if case_passed:
            passed_count += 1

        cite_labels = [f"{c.source_file}#p.{c.page}:{c.chunk_id}" for c in res.citations]
        provider_str = f"{res.provider} ({res.llm_model})" if res.llm_model else res.provider
        status_str = "PASS" if case_passed else "FAIL"

        print(f"\n[{status_str}] {case.case_id} ({case.category})")
        print(f"  Query                 : {case.query}")
        print(f"  Provider              : {provider_str}")
        print(
            f"  has_sufficient_context: {eff_suff} (expected={case.expected_sufficient})"
        )
        if res.number_verification is not None and (eff_suff or eff_reason in {"unverified_numbers", "misattributed_numbers"}):
            nv = res.number_verification
            print(
                f"  verify_numbers        : ok={nv.ok} "
                f"(exact={len(nv.exact_numbers)}, derived={len(nv.derived_numbers)}, "
                f"unverified={nv.unverified_numbers}, "
                f"misattributed={nv.misattributed_numbers})"
            )
        else:
            print("  verify_numbers        : (bỏ qua — câu hỏi đã bị từ chối)")

        print(
            f"  top_rerank_score      : {top_score:.4f} | "
            f"guardrail_reason={eff_reason} | latency={res.latency_ms:.1f} ms"
        )
        print(f"  citations             : {cite_labels if cite_labels else '[]'}")
        answer_preview = res.answer.replace("\n", " | ")
        if len(answer_preview) > 260:
            answer_preview = answer_preview[:260].rstrip() + "..."
        print(f"  answer_preview        : {answer_preview}")

        records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "passed": case_passed,
                "provider": res.provider,
                "llm_model": res.llm_model,
                "expected_sufficient": case.expected_sufficient,
                "has_sufficient_context": eff_suff,
                "top_rerank_score": top_score,
                "number_verification": (
                    res.number_verification.model_dump()
                    if res.number_verification is not None
                    else None
                ),
                "citations": cite_labels,
                "guardrail_reason": eff_reason,
                "latency_ms": res.latency_ms,
                "answer": res.answer,
            }
        )

    sweep_summary: list[dict[str, Any]] = []
    if sweep_thresholds:
        sweep_summary = _print_threshold_sweep_table(cases, results, sweep_thresholds)

    avg_latency = sum(r.latency_ms for r in results) / max(len(results), 1)
    print(f"\nTỷ lệ đạt ở ngưỡng hiển thị {display_threshold:.2f}: {passed_count}/{len(cases)} | Độ trễ TB: {avg_latency:.1f} ms/câu")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "questions_source": source_label,
            "synthetic_verify_numbers_passed": unit_ok,
            "threshold_sweep": sweep_summary,
            "cases": records,
        }
        output_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Đã lưu báo cáo chi tiết ra: {output_json}")

    return 0 if (unit_ok and passed_count == len(cases)) else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bộ kiểm thử thực nghiệm Guardrails, kiểm chứng gán nhầm chỉ tiêu và quét ngưỡng rerank."
    )
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument(
        "--questions-file",
        type=Path,
        default=None,
        help=f"Đường dẫn tệp câu hỏi kiểm thử JSON hoặc CSV (mặc định tự đọc '{DEFAULT_QUESTIONS_FILE}' nếu tồn tại).",
    )
    parser.add_argument("--min-rerank-score", type=float, default=None)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Danh sách các ngưỡng rerank cần quét so sánh (ví dụ: --thresholds 0.5 0.6 0.7 0.8).",
    )
    parser.add_argument("--provider", choices=["auto", "gemini", "openai", "mock"], default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Bắt buộc chạy bằng LLM thật (Gemini/OpenAI); báo lỗi ngay nếu chưa đặt API key.",
    )
    parser.add_argument(
        "--llm-metric-check",
        action="store_true",
        help="Bật thêm bước đối chiếu chỉ tiêu-số liệu bằng LLM thật.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return run_evaluation(
        db_path=args.db_path,
        questions_file=args.questions_file,
        min_rerank_score=args.min_rerank_score,
        thresholds=args.thresholds,
        provider=args.provider,
        llm_model=args.llm_model,
        require_llm=args.require_llm,
        llm_metric_check=args.llm_metric_check,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    sys.exit(main())
