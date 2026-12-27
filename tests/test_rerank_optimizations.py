"""Offline unit tests for rerank optimizations (4a: skip rerank on scope_mismatch)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from rank_bm25 import BM25Okapi

import src.api.app as api_module
import src.generation.answer_generator as gen_module
import src.retrieval.hybrid_search as hs_module
from src.generation.schemas import GuardrailConfig
from src.retrieval.scope_parser import ChunkPayload, tokenize_vi


class _FakePoint:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload


class _FakeQueryResp:
    def __init__(self, points: list[_FakePoint]) -> None:
        self.points = points


class _FakeQdrantClient:
    def __init__(self, chunks: list[ChunkPayload]) -> None:
        self._chunks = chunks

    def query_points(self, **_kwargs: Any) -> _FakeQueryResp:
        return _FakeQueryResp([_FakePoint(dict(c)) for c in self._chunks])


def _sample_chunks() -> list[ChunkPayload]:
    return [
        ChunkPayload(
            chunk_id="mwg_q1_chunk_0001",
            source_file="MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf",
            page=4,
            char_count=60,
            text="Nợ dài hạn Thế Giới Di Động tại 31/03/2024 là 1.000.000 VND.",
            company="MWG",
            period="Q1/2024",
            standard="VAS",
            unit="VND",
            report_period_type="quarter",
            report_quarter=1,
            report_year=2024,
            covered_years=[2024, 2023],
            doc_tags=["mwg"],
        ),
        ChunkPayload(
            chunk_id="mwg_q1_chunk_0002",
            source_file="MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf",
            page=5,
            char_count=60,
            text="Tổng cộng tài sản Thế Giới Di Động Q1/2024 là 60.000.000 VND.",
            company="MWG",
            period="Q1/2024",
            standard="VAS",
            unit="VND",
            report_period_type="quarter",
            report_quarter=1,
            report_year=2024,
            covered_years=[2024, 2023],
            doc_tags=["mwg"],
        ),
    ]


def test_scope_mismatch_skips_cross_encoder_and_returns_rrf_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = _sample_chunks()
    tokenized = [tokenize_vi(c["text"]) for c in chunks]
    bm25_entry = hs_module._BM25CacheEntry(
        signature=(len(chunks), "test"),
        bm25=BM25Okapi(tokenized),
        chunks=chunks,
        chunks_by_page={("MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf", 4): [chunks[0]], ("MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf", 5): [chunks[1]]},
        page_statement_types={},
    )
    reranker_called = {"count": 0}

    def _forbidden_reranker(*_args: Any, **_kwargs: Any) -> Any:
        reranker_called["count"] += 1
        raise AssertionError("Cross-Encoder reranker must NOT be invoked when scope_mismatch=True")

    monkeypatch.setattr(hs_module, "get_reranker", _forbidden_reranker)
    monkeypatch.setenv("RAG_SKIP_RERANK_ON_SCOPE_MISMATCH", "true")

    results = hs_module._retrieve_and_rerank_subset(
        client=_FakeQdrantClient(chunks),  # type: ignore[arg-type]
        bm25_entry=bm25_entry,
        collection_name="financial_chunks",
        cleaned_query="Nợ dài hạn của MWG cả năm 2024 là bao nhiêu?",
        query_vector=[0.1, 0.2],
        allowed_files={"MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf"},
        top_k=2,
        rrf_k=60,
        candidate_multiplier=5,
        use_rerank=True,
        rerank_candidates=30,
        reranker_model="BAAI/bge-reranker-v2-m3",
        merge_adjacent_same_page=True,
        max_merged_chars=4500,
        scope_mismatch=True,
        scope_mismatch_reason="Không có báo cáo cả năm 2024 của MWG.",
    )

    assert reranker_called["count"] == 0
    assert len(results) == 2
    assert all(r["scope_mismatch"] is True for r in results)
    assert all(r.get("rerank_skipped") is True for r in results)
    assert all(r["rerank_score"] is None for r in results)
    assert results[0]["score"] == results[0]["rrf_score"]
    assert results[0]["rrf_score"] >= results[1]["rrf_score"]


def test_api_query_exposes_rerank_skipped_true_on_scope_mismatch_backward_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_search(**_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": "mwg_q1_chunk_0001",
                "source_file": "MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf",
                "page": 4,
                "score": 0.032787,
                "rrf_score": 0.032787,
                "rerank_score": None,
                "report_period_type": "quarter",
                "report_quarter": 1,
                "report_year": 2024,
                "doc_tags": ["mwg"],
                "merged_chunk_ids": ["mwg_q1_chunk_0001"],
                "scope_mismatch": True,
                "scope_mismatch_reason": "Không có tài liệu khớp Q3/2024.",
                "rerank_skipped": True,
                "text": "Nợ dài hạn MWG Q1/2024",
            }
        ]

    db_dir = tmp_path / "qdrant_test_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gen_module, "search", _mock_search)
    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())
    monkeypatch.setattr(api_module, "_read_qdrant_chunk_count", lambda *_a, **_kw: 1148)
    monkeypatch.setenv("RAG_DB_PATH", str(db_dir))
    monkeypatch.setenv("RAG_API_LOG_PATH", str(tmp_path / "api_calls.jsonl"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-offline-test-key")
    monkeypatch.delenv("RAG_API_KEY", raising=False)

    # 1. Verify RAGAnswerGenerator directly
    gen = gen_module.RAGAnswerGenerator(
        guardrail_config=GuardrailConfig(min_rerank_score=0.50),
        provider="mock",
        require_llm=False,
    )
    gen_res = gen.generate("Lợi nhuận sau thuế MWG quý 3/2024?")
    assert gen_res.has_sufficient_context is False
    assert gen_res.guardrail_reason == "scope_or_period_mismatch"
    assert gen_res.rerank_skipped is True
    assert len(gen_res.retrieved_chunks) == 1
    assert gen_res.retrieved_chunks[0].chunk_id == "mwg_q1_chunk_0001"

    # 2. Verify FastAPI POST /query backward-compatible JSON + rerank_skipped=True
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")
    with TestClient(api_module.app) as client:
        resp = client.post("/query", json={"question": "Lợi nhuận sau thuế MWG quý 3/2024?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["has_sufficient_context"] is False
    assert body["guardrail_reason"] == "scope_or_period_mismatch"
    assert body["rerank_skipped"] is True
    assert "answer" in body and "citations" in body and "verified_numbers" in body and "telemetry" in body


def test_rerank_candidates_default_is_15_and_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_RERANK_CANDIDATES", raising=False)
    assert hs_module.DEFAULT_RERANK_CANDIDATES == 15
    assert hs_module.resolve_rerank_candidates() == 15

    monkeypatch.setenv("RAG_RERANK_CANDIDATES", "20")
    assert hs_module.resolve_rerank_candidates() == 20
    assert hs_module.resolve_rerank_candidates(12) == 12


def test_rerank_max_length_default_is_1024_and_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_RERANK_MAX_LENGTH", raising=False)
    assert hs_module.DEFAULT_RERANK_MAX_LENGTH == 1024
    assert hs_module.resolve_rerank_max_length() == 1024

    monkeypatch.setenv("RAG_RERANK_MAX_LENGTH", "2048")
    assert hs_module.resolve_rerank_max_length() == 2048
    assert hs_module.resolve_rerank_max_length(512) == 512


def test_rerank_dtype_auto_selects_fp16_on_gpu_and_fp32_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_RERANK_DTYPE", raising=False)
    assert hs_module.resolve_rerank_dtype("mps") == "fp16"
    assert hs_module.resolve_rerank_dtype("cuda") == "fp16"
    assert hs_module.resolve_rerank_dtype("cpu") == "fp32"

    # Explicit fp16 on CPU safely falls back to fp32
    assert hs_module.resolve_rerank_dtype("cpu", "fp16") == "fp32"
    monkeypatch.setenv("RAG_RERANK_DTYPE", "fp32")
    assert hs_module.resolve_rerank_dtype("mps") == "fp32"
    monkeypatch.setenv("RAG_RERANK_DTYPE", "bf16")
    assert hs_module.resolve_rerank_dtype("mps") == "bf16"
