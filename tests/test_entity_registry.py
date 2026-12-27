"""Unit tests for dynamic ``EntityRegistry``, retrieval entity filtering, guardrails, and 0.50 threshold."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from src.api.app import QueryRequest
from src.generation.answer_generator import (
    DEFAULT_MIN_RERANK_SCORE,
    GuardrailConfig,
    _concept_tokens,
    _metric_tokens,
    verify_numbers,
)
from src.retrieval.entity_registry import (
    EntityRegistry,
    get_default_registry,
    reset_default_registry,
    set_default_registry,
)
from src.retrieval.hybrid_search import (
    ChunkPayload,
    _matches_entities,
    detect_entity_tags,
    detect_query_scope,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

_MOCK_HPG_BALANCE_SHEET = """
## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT - TẬP ĐOÀN HÒA PHÁT
Tại ngày 31 tháng 12 năm 2024
Đơn vị tính: VND
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 95.120.450.000.000 | 82.340.100.000.000 |
| 270 | Tổng cộng tài sản | 210.500.000.000.000 | 187.782.000.000.000 |
| 310 | Nợ ngắn hạn | 78.400.200.000.000 | 71.200.000.000.000 |
| 330 | Nợ dài hạn | 18.600.800.000.000 | 13.500.000.000.000 |
| 400 | Vốn chủ sở hữu | 113.499.000.000.000 | 103.082.000.000.000 |
""".strip()


@pytest.fixture(autouse=True)
def _restore_default_registry() -> Iterator[None]:
    """Ensure every test starts and ends with a clean process-wide default registry."""
    reset_default_registry()
    yield
    reset_default_registry()


def test_default_min_rerank_score_aligned_at_0_50() -> None:
    """Default min_rerank_score must be aligned at 0.50 across generator, API, and .env.example."""
    assert DEFAULT_MIN_RERANK_SCORE == pytest.approx(0.50)
    assert GuardrailConfig().min_rerank_score == pytest.approx(0.50)
    assert QueryRequest(question="Tổng tài sản ITC năm 2024?").min_rerank_score == pytest.approx(0.50)

    env_example = (_PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "RAG_MIN_RERANK_SCORE=0.50" in env_example


def test_auto_discovers_all_corpus_entities_including_itc_and_svc() -> None:
    """Default EntityRegistry must discover all indexed corpus entities including ITC and SVC."""
    registry = get_default_registry()
    entities = registry.list_entities()

    expected_canonical = {"fpt", "ifrs", "itc", "mwg", "svc", "vinamilk"}
    assert expected_canonical.issubset(entities.keys())
    assert "ifrs" in registry.standard_tags()

    assert detect_entity_tags("Tài sản ngắn hạn của ITC tại ngày 31/12/2024?") == ("itc",)
    assert detect_entity_tags("Nợ phải trả của INTRESCO cuối năm 2024?") == ("itc",)
    assert detect_entity_tags("Công ty Cổ phần Đầu tư - Kinh doanh Nhà năm 2024") == ("itc",)

    assert detect_entity_tags("Tài sản ngắn hạn của SVC quý 3 năm 2024?") == ("svc",)
    assert detect_entity_tags("Doanh thu thuần của Savico 9 tháng 2024?") == ("svc",)
    assert detect_entity_tags("Công ty Cổ phần Dịch vụ Tổng hợp Sài Gòn Q3/2024") == ("svc",)

    assert detect_entity_tags("Doanh thu MWG Q1/2024 và Bách Hóa Xanh") == ("mwg",)
    assert detect_entity_tags("Lợi nhuận sau thuế FPT IS năm 2024") == ("fpt",)
    assert detect_entity_tags("Báo cáo tài chính IFRS của Vinamilk năm 2024") == ("ifrs", "vinamilk")


def test_auto_discovery_without_yaml_covers_corpus_companies() -> None:
    """Even without config/entities.yaml, chunk metadata alone discovers corpus companies."""
    registry = EntityRegistry.from_sources(
        config_path=None,
        chunks_path=_PROJECT_ROOT / "demo" / "tables.json",
        db_path=None,
    )
    assert registry.detect_entity_tags("Tài sản ngắn hạn của ITC năm 2024") == ("itc",)
    assert registry.detect_entity_tags("Doanh thu của SAVICO Q3/2024") == ("svc",)
    assert registry.detect_entity_tags("Lợi nhuận MWG Q2/2024") == ("mwg",)
    assert registry.detect_entity_tags("BCTC IFRS Vinamilk năm 2024") == ("ifrs", "vinamilk")
    assert len(registry.detect_entity_tags("Báo cáo Công ty TNHH FPT IS năm 2024")) == 1


def test_qdrant_payload_fallback_when_chunks_json_missing(tmp_path: Path) -> None:
    """When chunks.json is absent (e.g. Docker container), registry bootstraps from Qdrant payload."""
    from qdrant_client import QdrantClient, models

    db_dir = tmp_path / "qdrant_fallback_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(db_dir))
    try:
        client.create_collection(
            collection_name="financial_chunks",
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        sample_payloads = [
            {
                "chunk_id": "c1",
                "source_file": "BCTC-hop-nhat-2024.pdf",
                "company": "Công ty TNHH FPT IS",
                "standard": "VAS",
                "doc_tags": ["fpt"],
                "text": "FPT IS",
            },
            {
                "chunk_id": "c2",
                "source_file": "ITC_Q4_2024.pdf",
                "company": "Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC)",
                "standard": "VAS",
                "doc_tags": ["itc"],
                "text": "ITC",
            },
            {
                "chunk_id": "c3",
                "source_file": "MWG_Q1_2024.pdf",
                "company": "Công ty Cổ phần Đầu tư Thế Giới Di Động (MWG)",
                "standard": "VAS",
                "doc_tags": ["mwg"],
                "text": "MWG",
            },
            {
                "chunk_id": "c4",
                "source_file": "SVC_Q3_2024.pdf",
                "company": "Công ty Cổ phần Dịch vụ Tổng hợp Sài Gòn (SAVICO - SVC)",
                "standard": "VAS",
                "doc_tags": ["svc"],
                "text": "SVC",
            },
            {
                "chunk_id": "c5",
                "source_file": "bctc-ifrs.pdf",
                "company": "Công ty Cổ phần Sữa Việt Nam (Vinamilk)",
                "standard": "IFRS",
                "doc_tags": ["ifrs", "vinamilk"],
                "text": "Vinamilk IFRS",
            },
        ]
        client.upsert(
            collection_name="financial_chunks",
            points=[
                models.PointStruct(id=i + 1, vector=[1.0, 0.0, 0.0, 0.0], payload=p)
                for i, p in enumerate(sample_payloads)
            ],
        )
    finally:
        client.close()

    registry = EntityRegistry.from_sources(
        config_path=None,
        chunks_path=tmp_path / "non_existent_chunks.json",
        db_path=db_dir,
    )
    entities = registry.list_entities()
    assert {"fpt", "ifrs", "itc", "mwg", "svc", "vinamilk"}.issubset(entities.keys())
    assert registry.detect_entity_tags("Savico và INTRESCO năm 2024") == ("itc", "svc")


def test_strip_company_phrases_covers_itc_and_svc_without_corrupting_metrics() -> None:
    """ITC/SVC names are stripped while accounting terms like 'kinh doanh' & 'dịch vụ' stay intact."""
    itc_text = (
        "Doanh thu thuần về bán hàng và cung cấp dịch vụ của "
        "Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC) năm 2024"
    )
    itc_tokens = _concept_tokens(itc_text)
    assert {"doanh", "thu", "thuần", "bán", "hàng", "cung", "cấp", "dịch", "vụ"}.issubset(itc_tokens)
    assert "intresco" not in itc_tokens
    assert "itc" not in itc_tokens

    svc_text = (
        "Lợi nhuận thuần từ hoạt động kinh doanh của "
        "Công ty Cổ phần Dịch vụ Tổng hợp Sài Gòn (SAVICO - SVC) quý 3/2024"
    )
    svc_tokens = _concept_tokens(svc_text)
    assert {"lợi", "nhuận", "thuần", "hoạt", "động", "kinh", "doanh"}.issubset(svc_tokens)
    assert "savico" not in svc_tokens
    assert "svc" not in svc_tokens
    assert "sài" not in svc_tokens
    assert "gòn" not in svc_tokens


def test_dynamic_new_company_recognized_by_retrieval_and_guardrail_without_code_change() -> None:
    """Adding a brand-new mock company to EntityRegistry works end-to-end with zero regex edits."""
    registry = EntityRegistry.from_sources(
        config_path=_PROJECT_ROOT / "config" / "entities.yaml",
        chunks_path=_PROJECT_ROOT / "demo" / "tables.json",
        db_path=None,
    )

    # Simulate indexing two brand-new companies not present in any static config or code
    mock_chunks = [
        {
            "source_file": "HPG_BCTC_Hopnhat_2024.pdf",
            "company": "Công ty Cổ phần Tập đoàn Hòa Phát (HPG)",
            "standard": "VAS",
        },
        {
            "source_file": "VCB_BCTC_Hopnhat_2024.pdf",
            "company": "Ngân hàng TMCP Ngoại thương Việt Nam (Vietcombank - VCB)",
            "standard": "VAS",
        },
    ]
    assert registry.register_from_chunks(mock_chunks) == 2
    set_default_registry(registry)

    # 1. Retrieval entity detection & comparison scope
    assert detect_entity_tags("Tổng tài sản của Tập đoàn Hòa Phát năm 2024 là bao nhiêu?") == ("hpg",)
    assert detect_entity_tags("Nợ dài hạn của HPG tại ngày 31/12/2024") == ("hpg",)
    assert detect_entity_tags("Lợi nhuận sau thuế của Vietcombank năm 2024") == ("vcb",)

    comp_scope = detect_query_scope("So sánh tổng tài sản của Hòa Phát và Vietcombank năm 2024")
    assert comp_scope.entity_tags == ("hpg", "vcb")
    assert comp_scope.is_comparison is True

    # 2. Retrieval entity filter (_matches_entities)
    hpg_chunk: ChunkPayload = {
        "chunk_id": "HPG_chunk_0001",
        "source_file": "HPG_BCTC_Hopnhat_2024.pdf",
        "page": 5,
        "char_count": len(_MOCK_HPG_BALANCE_SHEET),
        "text": _MOCK_HPG_BALANCE_SHEET,
        "company": "Công ty Cổ phần Tập đoàn Hòa Phát (HPG)",
        "period": "Năm 2024",
        "standard": "VAS",
        "unit": "VND",
        "report_period_type": "annual",
        "report_quarter": None,
        "report_year": 2024,
        "covered_years": [2023, 2024],
        "doc_tags": list(detect_entity_tags("Công ty Cổ phần Tập đoàn Hòa Phát (HPG)")),
    }
    vcb_chunk: ChunkPayload = {
        **hpg_chunk,
        "chunk_id": "VCB_chunk_0001",
        "source_file": "VCB_BCTC_Hopnhat_2024.pdf",
        "company": "Ngân hàng TMCP Ngoại thương Việt Nam (Vietcombank - VCB)",
        "doc_tags": list(detect_entity_tags("Ngân hàng TMCP Ngoại thương Việt Nam (Vietcombank - VCB)")),
    }
    assert _matches_entities(hpg_chunk, ("hpg",)) is True
    assert _matches_entities(vcb_chunk, ("hpg",)) is False
    assert _matches_entities(vcb_chunk, ("vcb",)) is True

    # 3. Guardrail metric extraction strips the new company name dynamically
    q_tokens = _metric_tokens("Tài sản ngắn hạn của Tập đoàn Hòa Phát (HPG) năm 2024 là bao nhiêu?")
    assert {"tài", "sản", "ngắn", "hạn"}.issubset(q_tokens)
    assert "hpg" not in q_tokens
    assert "hòa" not in q_tokens
    assert "phát" not in q_tokens

    # 4. Guardrail verify_numbers accepts grounded answer and catches metric swap on the new entity
    valid_answer = (
        "Tại ngày 31/12/2024, tài sản ngắn hạn của Công ty Cổ phần Tập đoàn Hòa Phát (HPG) "
        "đạt 95.120.450.000.000 VND, tăng 12.780.350.000.000 VND so với đầu năm "
        "82.340.100.000.000 VND [HPG_BCTC_Hopnhat_2024.pdf | HPG_chunk_0001]."
    )
    ok_res = verify_numbers(valid_answer, [_MOCK_HPG_BALANCE_SHEET])
    assert ok_res.ok is True, f"Expected grounded HPG answer to pass, got: {ok_res}"
    assert "95.120.450.000.000" in ok_res.exact_numbers

    swapped_answer = (
        "Tại ngày 31/12/2024, nợ dài hạn của Tập đoàn Hòa Phát (HPG) "
        "đạt 78.400.200.000.000 VND [HPG_BCTC_Hopnhat_2024.pdf | HPG_chunk_0001]."
    )
    bad_res = verify_numbers(swapped_answer, [_MOCK_HPG_BALANCE_SHEET])
    assert bad_res.ok is False, f"Expected misattributed HPG answer to fail, got: {bad_res}"
    assert bad_res.misattributed_numbers
