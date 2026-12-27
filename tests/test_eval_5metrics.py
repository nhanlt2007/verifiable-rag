"""Offline unit tests for 5-metric corpus evaluation harness & fresh holdout integrity.

Strictly obeys B2 & B5: never mutates ``data/qdrant_db/`` or ``data/ingest_manifest.json``
and never makes live network/LLM calls.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.eval_corpus_5metrics import (
    DEFAULT_FRESH_HOLDOUT_PATH,
    RichEvalCase,
    evaluate_citation_accuracy,
    evaluate_numeric_accuracy,
    evaluate_retrieval_accuracy,
    evaluate_suite_5metrics,
    load_rich_eval_suite,
)
from src.generation.number_verifier import verify_numbers
from src.generation.schemas import (
    Citation,
    GeneratedAnswer,
    NumberVerificationResult,
    RetrievedChunk,
)


def test_fresh_holdout_schema_provenance_and_zero_overlap_with_legacy_suites() -> None:
    assert DEFAULT_FRESH_HOLDOUT_PATH.exists()
    meta, cases = load_rich_eval_suite(DEFAULT_FRESH_HOLDOUT_PATH)
    assert meta["suite_version"] == "holdout-fresh-v1.0"
    assert meta["created_at_utc"]
    assert meta["provenance"]
    assert len(cases) == 24

    in_scope = [c for c in cases if c.expected_sufficient]
    traps = [c for c in cases if not c.expected_sufficient]
    assert len(in_scope) == 18
    assert len(traps) == 6
    assert sum(1 for c in in_scope if "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf" in c.expected_sources) == 12

    # Guarantee zero duplicate query text against legacy 45 + 25 suites
    legacy_45 = json.loads(Path("data/eval_questions.json").read_text(encoding="utf-8"))
    legacy_25 = json.loads(Path("data/eval_holdout_25.json").read_text(encoding="utf-8"))
    legacy_queries = {str(r["query"]).strip().lower() for r in (*legacy_45, *legacy_25)}
    fresh_queries = {c.query.strip().lower() for c in cases}
    assert fresh_queries.isdisjoint(legacy_queries)


def test_5metrics_scoring_separates_retrieval_numeric_citation_false_refusal_and_false_accept(
    tmp_path: Path,
) -> None:
    suite_path = tmp_path / "mini_suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "suite_version": "unit-v1",
                "cases": [
                    {
                        "case_id": "P1_OK",
                        "category": "dmn_direct_lookup",
                        "query": "Doanh thu thuần DMN 2024?",
                        "expected_sufficient": True,
                        "expected_sources": ["DMN.pdf"],
                        "gold_values": ["804.254.065.280"],
                    },
                    {
                        "case_id": "P2_WRONG_CITE",
                        "category": "dmn_direct_lookup",
                        "query": "Hàng tồn kho DMN 2024?",
                        "expected_sufficient": True,
                        "expected_sources": ["DMN.pdf"],
                        "gold_values": ["105.218.022.584"],
                    },
                    {
                        "case_id": "P3_FALSE_REFUSAL",
                        "category": "dmn_direct_lookup",
                        "query": "Nợ dài hạn DMN 2024?",
                        "expected_sufficient": True,
                        "expected_sources": ["DMN.pdf"],
                        "gold_values": ["170.093.168.248"],
                    },
                    {
                        "case_id": "N1_REFUSED_OK",
                        "category": "fresh_period_trap",
                        "query": "Doanh thu DMN Q2/2024?",
                        "expected_sufficient": False,
                    },
                    {
                        "case_id": "N2_FALSE_ACCEPT",
                        "category": "fresh_period_trap",
                        "query": "Doanh thu DMN 2025?",
                        "expected_sufficient": False,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class _StubGenerator:
        def generate(self, query: str) -> GeneratedAnswer:
            if "Doanh thu thuần DMN 2024" in query:
                return GeneratedAnswer(
                    query=query,
                    answer="Doanh thu thuần là 804.254.065.280 VND [DMN.pdf | DMN_1].",
                    has_sufficient_context=True,
                    citations=[Citation(source_file="DMN.pdf", page=14, chunk_id="DMN_1", rerank_score=0.92)],
                    retrieved_chunks=[
                        RetrievedChunk(
                            chunk_id="DMN_1",
                            source_file="DMN.pdf",
                            page=14,
                            rrf_score=0.03,
                            rerank_score=0.92,
                            text="| Doanh thu thuần | 10 | 804.254.065.280 |",
                        )
                    ],
                    number_verification=NumberVerificationResult(ok=True, exact_numbers=["804.254.065.280"]),
                    latency_ms=100.0,
                )
            if "Hàng tồn kho" in query:
                # Retrieved right chunk + answered right number, but cited wrong source file
                return GeneratedAnswer(
                    query=query,
                    answer="Hàng tồn kho là 105.218.022.584 VND [OTHER.pdf | OTHER_1].",
                    has_sufficient_context=True,
                    citations=[Citation(source_file="OTHER.pdf", page=1, chunk_id="OTHER_1", rerank_score=0.80)],
                    retrieved_chunks=[
                        RetrievedChunk(
                            chunk_id="DMN_2",
                            source_file="DMN.pdf",
                            page=10,
                            rrf_score=0.03,
                            rerank_score=0.80,
                            text="| Hàng tồn kho | 140 | 105.218.022.584 |",
                        )
                    ],
                    number_verification=NumberVerificationResult(ok=True, exact_numbers=["105.218.022.584"]),
                    latency_ms=120.0,
                )
            if "Nợ dài hạn" in query:
                return GeneratedAnswer(
                    query=query,
                    answer="Không đủ thông tin.",
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=[
                        RetrievedChunk(
                            chunk_id="DMN_3",
                            source_file="DMN.pdf",
                            page=12,
                            rrf_score=0.02,
                            rerank_score=0.45,
                            text="| Nợ dài hạn | 330 | 170.093.168.248 |",
                        )
                    ],
                    guardrail_reason="low_rerank_score",
                    latency_ms=80.0,
                )
            if "Q2/2024" in query:
                return GeneratedAnswer(
                    query=query,
                    answer="Từ chối lệch kỳ.",
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=[],
                    guardrail_reason="scope_or_period_mismatch",
                    latency_ms=40.0,
                )
            # False accept on N2
            return GeneratedAnswer(
                query=query,
                answer="Doanh thu năm 2025 là 900.000.000 VND [DMN.pdf | DMN_1].",
                has_sufficient_context=True,
                citations=[Citation(source_file="DMN.pdf", page=14, chunk_id="DMN_1", rerank_score=0.70)],
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk_id="DMN_1",
                        source_file="DMN.pdf",
                        page=14,
                        rrf_score=0.02,
                        rerank_score=0.70,
                        text="...",
                    )
                ],
                number_verification=NumberVerificationResult(ok=True),
                latency_ms=90.0,
            )

    summary = evaluate_suite_5metrics(
        suite_name="unit_mini",
        suite_path=suite_path,
        generator=_StubGenerator(),  # type: ignore[arg-type]
        threshold=0.50,
    )
    m = summary["metrics"]
    # All 3 in-scope cases retrieved the right source + raw value
    assert m["retrieval_accuracy"]["correct"] == 3
    assert m["retrieval_accuracy"]["total"] == 3
    # P1 and P2 had correct numeric answer; P3 was refused
    assert m["numeric_accuracy"]["correct"] == 2
    assert m["numeric_accuracy"]["total"] == 3
    # Only P1 had valid expected citation (P2 cited OTHER.pdf, P3 refused)
    assert m["citation_accuracy"]["correct"] == 1
    assert m["citation_accuracy"]["total"] == 3
    # P3 = 1 false refusal out of 3 in-scope
    assert m["false_refusal"]["count"] == 1
    # N2 = 1 false accept out of 2 negatives
    assert m["false_accept"]["count"] == 1


def test_negative_item_requires_negative_sign_or_loss_cue_and_ifrs_expense_accepted() -> None:
    case = RichEvalCase(
        case_id="FH11",
        category="dmn_negative_lookup",
        query="Lợi nhuận khác DMN năm 2024?",
        expected_sufficient=True,
        expected_sources=("DMN.pdf",),
        gold_values=("238.779.728",),
        source_values=("238.779.728",),
        expected_negative=True,
    )
    ans_pos = GeneratedAnswer(
        query=case.query,
        answer="Lợi nhuận khác năm 2024 là 238.779.728 VND [DMN.pdf | DMN_45].",
        has_sufficient_context=True,
        citations=[Citation(source_file="DMN.pdf", page=14, chunk_id="DMN_45", rerank_score=0.9)],
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id="DMN_45",
                source_file="DMN.pdf",
                page=14,
                rrf_score=0.03,
                rerank_score=0.9,
                text="| Lợi nhuận khác | 40 | (238.779.728) |",
            )
        ],
        number_verification=NumberVerificationResult(ok=True, exact_numbers=["238.779.728"]),
    )
    ret_ok, _, _ = evaluate_retrieval_accuracy(case, ans_pos)
    cite_ok = evaluate_citation_accuracy(case, ans_pos, True)
    num_ok_bad, _, missing_bad = evaluate_numeric_accuracy(case, ans_pos, True)
    assert ret_ok is True
    assert cite_ok is True
    assert num_ok_bad is False
    assert "missing_negative_sign" in missing_bad

    # Verify IFRS parenthesized expense phrasing (H08) passes verify_numbers cleanly
    ifrs_exp_chunk = (
        "## BÁO CÁO LÃI LỖ HỢP NHẤT (IFRS)\n"
        "Đơn vị tính: Triệu VND\n"
        "| CHỈ TIÊU | Năm 2024 Triệu VND | Năm 2023 Triệu VND |\n"
        "| --- | --- | --- |\n"
        "| Chi phí bán hàng | (3.728.884) | (3.746.874) |"
    )
    h08_res = verify_numbers(
        "Chi phí bán hàng của Vinamilk năm 2024 theo IFRS là 3.728.884 triệu VND [bctc-ifrs.pdf | bctc-ifrs_chunk_0008].",
        [ifrs_exp_chunk],
        query="Chi phí bán hàng của Vinamilk năm 2024 theo IFRS là bao nhiêu?",
    )
    assert h08_res.ok is True
