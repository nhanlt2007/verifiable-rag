"""Offline unit tests for hybrid search scope detection, Q4 fallback, same-page merge, and B01/B02 priority.

All tests run 100% locally with zero network calls and zero heavyweight ML model loads.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

import src.retrieval.hybrid_search as hs_module
from src.retrieval.entity_registry import reset_default_registry
from src.retrieval.hybrid_search import (
    ChunkPayload,
    _classify_page_statement_type,
    _expand_same_page_region,
    _select_best_page_seed,
    detect_entity_tags,
    detect_query_scope,
    search,
)


class _DummyVector:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _DummyEmbeddingModel:
    def encode(self, _text: str, **_kwargs: Any) -> _DummyVector:
        return _DummyVector([1.0, 0.0, 0.0, 0.0])


def _build_temp_qdrant(db_dir: Path, chunks: list[ChunkPayload]) -> None:
    """Create a lightweight temporary embedded Qdrant DB for offline retrieval tests."""
    db_dir.mkdir(parents=True, exist_ok=True)
    collection = "financial_chunks"
    client = QdrantClient(path=str(db_dir))
    try:
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=idx + 1,
                vector=[1.0, 0.0, 0.0, 0.0],
                payload=dict(chunk),
            )
            for idx, chunk in enumerate(chunks)
        ]
        client.upsert(collection_name=collection, points=points)
    finally:
        client.close()

    (db_dir / "index_meta.json").write_text(
        json.dumps(
            {
                "collection_name": collection,
                "model_name": "dummy-offline-e5",
                "vector_size": 4,
                "total_chunks": len(chunks),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _make_chunk(
    *,
    chunk_id: str,
    source_file: str,
    page: int,
    text: str,
    company: str,
    period: str,
    report_period_type: str,
    report_quarter: int | None,
    report_year: int | None,
    doc_tags: list[str],
    covered_years: list[int] | None = None,
    standard: str = "VAS",
) -> ChunkPayload:
    return ChunkPayload(
        chunk_id=chunk_id,
        source_file=source_file,
        page=page,
        char_count=len(text),
        text=text,
        company=company,
        period=period,
        standard=standard,
        unit="VND",
        report_period_type=report_period_type,  # type: ignore[typeddict-item]
        report_quarter=report_quarter,
        report_year=report_year,
        covered_years=covered_years if covered_years is not None else ([report_year] if report_year else []),
        doc_tags=doc_tags,
    )


@pytest.fixture(autouse=True)
def _clean_caches() -> Iterator[None]:
    reset_default_registry()
    hs_module._BM25_CACHE.clear()
    yield
    hs_module._BM25_CACHE.clear()
    reset_default_registry()


@pytest.mark.parametrize(
    ("query", "expected_period_type", "expected_quarter", "expected_year", "expected_entities", "expected_cmp"),
    [
        (
            "Doanh thu thuần của MWG quý 1 năm 2024 là bao nhiêu?",
            "quarter",
            1,
            2024,
            ("mwg",),
            False,
        ),
        (
            "Tài sản ngắn hạn của MWG tại ngày 31/03/2024?",
            "quarter",
            1,
            2024,
            ("mwg",),
            False,
        ),
        (
            "Lợi nhuận sau thuế MWG Q2/2024 đạt bao nhiêu?",
            "quarter",
            2,
            2024,
            ("mwg",),
            False,
        ),
        (
            "Báo cáo bán niên 6 tháng đầu năm 2024 của Thế Giới Di Động",
            "quarter",
            2,
            2024,
            ("mwg",),
            False,
        ),
        (
            "Tài sản ngắn hạn của Savico quý 3/2024 là bao nhiêu?",
            "quarter",
            3,
            2024,
            ("svc",),
            False,
        ),
        (
            "Hàng tồn kho của SVC tại ngày 30/09/2024?",
            "quarter",
            3,
            2024,
            ("svc",),
            False,
        ),
        (
            "Doanh thu thuần của ITC quý 4 năm 2024 là bao nhiêu?",
            "quarter",
            4,
            2024,
            ("itc",),
            False,
        ),
        (
            "Tổng cộng tài sản của FPT IS năm 2024 là bao nhiêu?",
            "annual",
            None,
            2024,
            ("fpt",),
            False,
        ),
        (
            "Lợi nhuận cả năm 2024 của Vinamilk theo chuẩn mực IFRS?",
            "annual",
            None,
            2024,
            ("ifrs", "vinamilk"),
            False,
        ),
        (
            "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?",
            "annual",
            None,
            2024,
            ("itc",),
            False,
        ),
        (
            "So sánh doanh thu thuần giữa MWG và FPT IS năm 2024",
            "annual",
            None,
            2024,
            ("fpt", "mwg"),
            True,
        ),
    ],
)
def test_detect_query_scope_periods_and_entities(
    query: str,
    expected_period_type: str,
    expected_quarter: int | None,
    expected_year: int | None,
    expected_entities: tuple[str, ...],
    expected_cmp: bool,
) -> None:
    """detect_query_scope() & detect_entity_tags() accurately infer Q1–Q4, annual, and entity scope."""
    assert detect_entity_tags(query) == expected_entities
    scope = detect_query_scope(query)
    assert scope.entity_tags == expected_entities
    assert scope.period.period_type == expected_period_type
    assert scope.period.quarter == expected_quarter
    assert scope.period.year == expected_year
    assert scope.is_comparison is expected_cmp


def test_q4_fallback_for_year_end_queries_when_no_annual_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Year-end queries (31/12, lũy kế cả năm) fall back strictly to Q4/YYYY, never Q1/Q2/Q3."""
    db_dir = tmp_path / "qdrant_q4_fallback"
    chunks = [
        _make_chunk(
            chunk_id="ITC_Q4_chunk_0001",
            source_file="ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
            page=5,
            text=(
                "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
                "Tại ngày 31 tháng 12 năm 2024\n"
                "| Mã số | Chỉ tiêu | 31/12/2024 |\n"
                "| --- | --- | --- |\n"
                "| 100 | Tài sản ngắn hạn | 2.134.567.890.123 |"
            ),
            company="Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC)",
            period="Q4/2024",
            report_period_type="quarter",
            report_quarter=4,
            report_year=2024,
            covered_years=[2023, 2024],
            doc_tags=["itc"],
        ),
        _make_chunk(
            chunk_id="ITC_Q4_chunk_0002",
            source_file="ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
            page=7,
            text=(
                "## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\n"
                "Lũy kế từ đầu năm đến cuối quý 4 năm 2024\n"
                "| Mã số | Chỉ tiêu | Lũy kế năm 2024 |\n"
                "| --- | --- | --- |\n"
                "| 10 | Doanh thu thuần về bán hàng và cung cấp dịch vụ | 615.200.000.000 |"
            ),
            company="Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC)",
            period="Q4/2024",
            report_period_type="quarter",
            report_quarter=4,
            report_year=2024,
            covered_years=[2023, 2024],
            doc_tags=["itc"],
        ),
        _make_chunk(
            chunk_id="SVC_Q3_chunk_0001",
            source_file="SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf",
            page=5,
            text=(
                "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
                "Tại ngày 30 tháng 09 năm 2024\n"
                "| Mã số | Chỉ tiêu | 30/09/2024 |\n"
                "| --- | --- | --- |\n"
                "| 100 | Tài sản ngắn hạn | 4.920.733.173.313 |"
            ),
            company="Công ty Cổ phần Dịch vụ Tổng hợp Sài Gòn (SAVICO - SVC)",
            period="Q3/2024",
            report_period_type="quarter",
            report_quarter=3,
            report_year=2024,
            covered_years=[2023, 2024],
            doc_tags=["svc"],
        ),
    ]
    _build_temp_qdrant(db_dir, chunks)
    monkeypatch.setattr(hs_module, "_get_embedding_model", lambda _name: _DummyEmbeddingModel())

    # 1. Year-end balance date (31/12/2024) for ITC falls back cleanly to Q4/2024
    res_itc_bs = search(
        query="Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?",
        top_k=3,
        db_path=str(db_dir),
        use_rerank=False,
    )
    assert res_itc_bs
    assert res_itc_bs[0]["scope_mismatch"] is False
    assert res_itc_bs[0]["source_file"] == "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf"

    # 2. Full-year cumulative ("lũy kế cả năm 2024") for ITC falls back cleanly to Q4/2024
    res_itc_cum = search(
        query="Doanh thu thuần lũy kế cả năm 2024 của ITC là bao nhiêu?",
        top_k=3,
        db_path=str(db_dir),
        use_rerank=False,
    )
    assert res_itc_cum
    assert res_itc_cum[0]["scope_mismatch"] is False
    assert res_itc_cum[0]["source_file"] == "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf"

    # 3. SVC only has Q3/2024 -> year-end 31/12/2024 MUST refuse via scope_mismatch=True
    res_svc_mismatch = search(
        query="Tài sản ngắn hạn của SVC tại ngày 31/12/2024 là bao nhiêu?",
        top_k=3,
        db_path=str(db_dir),
        use_rerank=False,
    )
    assert res_svc_mismatch
    assert res_svc_mismatch[0]["scope_mismatch"] is True
    assert res_svc_mismatch[0]["scope_mismatch_reason"] is not None


def test_same_page_merge_preserves_header_and_bottom_total_row_on_long_table() -> None:
    """On long tables exceeding max_merged_chars, merging keeps opening header + matched bottom total row."""
    table_header = "| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |\n| --- | --- | --- | --- |"
    chunk_0 = _make_chunk(
        chunk_id="BCTC_chunk_0001",
        source_file="FPT_2024.pdf",
        page=5,
        text=(
            "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
            f"{table_header}\n"
            "| 100 | Tài sản ngắn hạn | 4.920.733.173.313 | 3.968.497.327.853 |"
        ),
        company="Công ty TNHH FPT IS",
        period="Năm 2024",
        report_period_type="annual",
        report_quarter=None,
        report_year=2024,
        doc_tags=["fpt"],
    )
    filler_rows_1 = "\n".join(
        f"| {110 + i} | Khoản mục trung gian phần một số {i} chi tiết dài | 100.000.000 | 90.000.000 |"
        for i in range(6)
    )
    chunk_1 = _make_chunk(
        chunk_id="BCTC_chunk_0002",
        source_file="FPT_2024.pdf",
        page=5,
        text=f"{table_header}\n{filler_rows_1}",
        company="Công ty TNHH FPT IS",
        period="Năm 2024",
        report_period_type="annual",
        report_quarter=None,
        report_year=2024,
        doc_tags=["fpt"],
    )
    filler_rows_2 = "\n".join(
        f"| {210 + i} | Khoản mục trung gian phần hai số {i} chi tiết dài | 200.000.000 | 180.000.000 |"
        for i in range(6)
    )
    chunk_2 = _make_chunk(
        chunk_id="BCTC_chunk_0003",
        source_file="FPT_2024.pdf",
        page=5,
        text=f"{table_header}\n{filler_rows_2}",
        company="Công ty TNHH FPT IS",
        period="Năm 2024",
        report_period_type="annual",
        report_quarter=None,
        report_year=2024,
        doc_tags=["fpt"],
    )
    chunk_3 = _make_chunk(
        chunk_id="BCTC_chunk_0004",
        source_file="FPT_2024.pdf",
        page=5,
        text=(
            f"{table_header}\n"
            "| 270 | TỔNG CỘNG TÀI SẢN | 8.320.643.702.847 | 7.173.863.183.972 |"
        ),
        company="Công ty TNHH FPT IS",
        period="Năm 2024",
        report_period_type="annual",
        report_quarter=None,
        report_year=2024,
        doc_tags=["fpt"],
    )
    page_chunks = [chunk_0, chunk_1, chunk_2, chunk_3]
    query = "Tổng cộng tài sản của FPT IS năm 2024 là bao nhiêu?"

    seed_chunk, page_scores = _select_best_page_seed(page_chunks, query)
    assert seed_chunk["chunk_id"] == "BCTC_chunk_0004"

    merged_text, merged_ids = _expand_same_page_region(
        seed_chunk,
        page_chunks,
        max_merged_chars=700,
        chunk_scores=page_scores,
    )
    assert len(merged_text) <= 700
    assert merged_ids[0] == "BCTC_chunk_0001"
    assert "BCTC_chunk_0004" in merged_ids
    assert "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT" in merged_text
    assert "TỔNG CỘNG TÀI SẢN" in merged_text
    assert "8.320.643.702.847" in merged_text
    # Repeated Markdown table header separator should be deduplicated
    assert merged_text.count("| --- | --- | --- | --- |") == 1


def test_primary_b01_b02_sheet_classification_and_priority_over_notes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Primary B01/B02 statements are classified accurately and outrank verbose B09 notes pages."""
    assert _classify_page_statement_type("Mẫu số B 01 - DN/HN\nBẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT") == "balance_sheet"
    assert _classify_page_statement_type("Mẫu số B 02 - DN/HN\nBÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH") == "income_statement"
    assert _classify_page_statement_type("Mẫu số B 03 - DN/HN\nBÁO CÁO LƯU CHUYỂN TIỀN TỆ") == "cash_flow"
    assert _classify_page_statement_type("Mẫu số B 09 - DN/HN\nTHUYẾT MINH BÁO CÁO TÀI CHÍNH HỢP NHẤT") is None
    assert _classify_page_statement_type("MỤC LỤC\nBảng cân đối kế toán .... Trang 5") is None

    db_dir = tmp_path / "qdrant_primary_priority"
    chunks = [
        _make_chunk(
            chunk_id="FPT_B01_chunk_0001",
            source_file="FPT_2024.pdf",
            page=5,
            text=(
                "Mẫu số B 01 - DN/HN\n"
                "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
                "| Mã số | Chỉ tiêu | 31/12/2024 |\n"
                "| --- | --- | --- |\n"
                "| 100 | Tài sản ngắn hạn | 4.920.733.173.313 |"
            ),
            company="Công ty TNHH FPT IS",
            period="Năm 2024",
            report_period_type="annual",
            report_quarter=None,
            report_year=2024,
            doc_tags=["fpt"],
        ),
        _make_chunk(
            chunk_id="FPT_B02_chunk_0001",
            source_file="FPT_2024.pdf",
            page=7,
            text=(
                "Mẫu số B 02 - DN/HN\n"
                "## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\n"
                "| Mã số | Chỉ tiêu | Năm 2024 |\n"
                "| --- | --- | --- |\n"
                "| 10 | Doanh thu thuần về bán hàng và cung cấp dịch vụ | 7.501.622.007.883 |"
            ),
            company="Công ty TNHH FPT IS",
            period="Năm 2024",
            report_period_type="annual",
            report_quarter=None,
            report_year=2024,
            doc_tags=["fpt"],
        ),
        _make_chunk(
            chunk_id="FPT_B09_chunk_0001",
            source_file="FPT_2024.pdf",
            page=28,
            text=(
                "Mẫu số B 09 - DN/HN\n"
                "## THUYẾT MINH BÁO CÁO TÀI CHÍNH HỢP NHẤT\n"
                "Chi tiết thuyết minh tài sản ngắn hạn và doanh thu thuần của các bộ phận trong năm 2024."
            ),
            company="Công ty TNHH FPT IS",
            period="Năm 2024",
            report_period_type="annual",
            report_quarter=None,
            report_year=2024,
            doc_tags=["fpt"],
        ),
    ]
    _build_temp_qdrant(db_dir, chunks)

    class _DummyReranker:
        def predict(self, pairs: list[tuple[str, str]], **_kwargs: Any) -> list[float]:
            # Give notes (B09) a slightly higher raw score (0.78) than primary sheets (0.72),
            # both above 0.50, to prove B01/B02 priority bonus lifts the primary sheet to rank #1
            # while leaving raw rerank_score unmodified.
            scores: list[float] = []
            for _q, text in pairs:
                if "THUYẾT MINH" in text:
                    scores.append(0.78)
                else:
                    scores.append(0.72)
            return scores

    monkeypatch.setattr(hs_module, "_get_embedding_model", lambda _name: _DummyEmbeddingModel())
    monkeypatch.setattr(hs_module, "get_reranker", lambda _name: _DummyReranker())

    bs_results = search(
        query="Tài sản ngắn hạn của FPT IS năm 2024 là bao nhiêu?",
        top_k=3,
        db_path=str(db_dir),
        use_rerank=True,
    )
    assert bs_results[0]["chunk_id"] == "FPT_B01_chunk_0001"
    assert bs_results[0]["rerank_score"] == pytest.approx(0.72)

    is_results = search(
        query="Doanh thu thuần của FPT IS năm 2024 là bao nhiêu?",
        top_k=3,
        db_path=str(db_dir),
        use_rerank=True,
    )
    assert is_results[0]["chunk_id"] == "FPT_B02_chunk_0001"
    assert is_results[0]["rerank_score"] == pytest.approx(0.72)
