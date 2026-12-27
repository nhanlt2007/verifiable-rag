"""Offline unit tests for Qdrant Server mode (``QDRANT_URL``) and zero-code entity onboarding.

Zero network calls, zero heavyweight ML model loads, and zero modifications to ``data/qdrant_db/``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import qdrant_client
from fastapi.testclient import TestClient

import src.api.app as api_module
import src.retrieval.hybrid_search as hs_module
from src.generation.number_verifier import verify_numbers
from src.retrieval.entity_registry import (
    EntityRegistry,
    reset_default_registry,
    set_default_registry,
)
from src.retrieval.hybrid_search import (
    _open_qdrant,
    detect_entity_tags,
    detect_query_scope,
    get_qdrant_server_config,
    search,
)

_SAMPLE_SERVER_CHUNK: dict[str, Any] = {
    "chunk_id": "ITC_Server_chunk_0001",
    "source_file": "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
    "page": 5,
    "char_count": 160,
    "text": (
        "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
        "Tại ngày 31 tháng 12 năm 2024\n"
        "| Mã số | Chỉ tiêu | 31/12/2024 |\n"
        "| --- | --- | --- |\n"
        "| 100 | Tài sản ngắn hạn | 2.134.567.890.123 |"
    ),
    "company": "Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC)",
    "period": "Q4/2024",
    "standard": "VAS",
    "unit": "VND",
    "report_period_type": "quarter",
    "report_quarter": 4,
    "report_year": 2024,
    "covered_years": [2023, 2024],
    "doc_tags": ["itc"],
}


class _DummyVector:
    def tolist(self) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _DummyEmbeddingModel:
    def encode(self, _text: str, **_kwargs: Any) -> _DummyVector:
        return _DummyVector()


class _StubQdrantClient:
    """In-memory stub simulating a remote Qdrant Server client."""

    def __init__(
        self,
        *,
        points: list[dict[str, Any]],
        total_count: int | None = None,
        init_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.points = points
        self.total_count = total_count if total_count is not None else len(points)
        self.init_kwargs = init_kwargs or {}
        self.closed = False

    def collection_exists(self, _collection_name: str) -> bool:
        return True

    def count(self, collection_name: str, exact: bool = True) -> SimpleNamespace:
        return SimpleNamespace(count=self.total_count)

    def scroll(
        self,
        collection_name: str,
        limit: int = 256,
        offset: Any = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[SimpleNamespace], Any]:
        records = [SimpleNamespace(payload=p) for p in self.points]
        return records, None

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        query_filter: Any = None,
        limit: int = 10,
        with_payload: bool = True,
    ) -> SimpleNamespace:
        pts = [SimpleNamespace(payload=p, score=0.95) for p in self.points[:limit]]
        return SimpleNamespace(points=pts)

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    reset_default_registry()
    hs_module._BM25_CACHE.clear()
    api_module._QDRANT_COUNT_CACHE.clear()
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")
    yield
    hs_module._BM25_CACHE.clear()
    api_module._QDRANT_COUNT_CACHE.clear()
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")
    reset_default_registry()


def test_open_qdrant_uses_server_url_and_api_key_when_env_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When QDRANT_URL is configured, _open_qdrant connects to the server without creating local dirs."""
    captured: list[dict[str, Any]] = []
    created_clients: list[_StubQdrantClient] = []

    def _fake_qdrant_client(*args: Any, **kwargs: Any) -> _StubQdrantClient:
        captured.append(dict(kwargs))
        stub = _StubQdrantClient(points=[_SAMPLE_SERVER_CHUNK], init_kwargs=kwargs)
        created_clients.append(stub)
        return stub

    monkeypatch.setenv("QDRANT_URL", "http://qdrant.internal:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-secret-token")
    monkeypatch.setattr(qdrant_client, "QdrantClient", _fake_qdrant_client)

    assert get_qdrant_server_config() == ("http://qdrant.internal:6333", "qdrant-secret-token")

    non_existent_local = tmp_path / "should_not_be_created"
    with _open_qdrant(non_existent_local) as client:
        assert client.collection_exists("financial_chunks") is True

    assert not non_existent_local.exists()
    assert len(captured) == 1
    assert captured[0]["url"] == "http://qdrant.internal:6333"
    assert captured[0]["api_key"] == "qdrant-secret-token"
    assert "path" not in captured[0]
    assert created_clients[0].closed is True


def test_open_qdrant_defaults_to_local_path_when_url_unset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Without QDRANT_URL, _open_qdrant preserves local embedded Qdrant path behavior."""
    captured: list[dict[str, Any]] = []

    def _fake_qdrant_client(*args: Any, **kwargs: Any) -> _StubQdrantClient:
        captured.append(dict(kwargs))
        return _StubQdrantClient(points=[_SAMPLE_SERVER_CHUNK], init_kwargs=kwargs)

    monkeypatch.setattr(qdrant_client, "QdrantClient", _fake_qdrant_client)
    assert get_qdrant_server_config() == (None, None)

    local_dir = tmp_path / "local_embedded_db"
    with _open_qdrant(local_dir) as client:
        assert client.collection_exists("financial_chunks") is True

    assert local_dir.exists()
    assert len(captured) == 1
    assert captured[0]["path"] == str(local_dir)
    assert "url" not in captured[0]


def test_search_and_health_work_in_qdrant_server_mode_without_local_db_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both hybrid_search.search() and GET /health work in QDRANT_URL server mode with no local DB dir."""
    captured_urls: list[str] = []

    def _fake_qdrant_client(*args: Any, **kwargs: Any) -> _StubQdrantClient:
        captured_urls.append(str(kwargs.get("url", "")))
        return _StubQdrantClient(points=[_SAMPLE_SERVER_CHUNK], total_count=128, init_kwargs=kwargs)

    missing_local_dir = tmp_path / "missing_local_qdrant"
    monkeypatch.setenv("QDRANT_URL", "http://qdrant-server:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "srv-key-123")
    monkeypatch.setenv("RAG_DB_PATH", str(missing_local_dir))
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("RAG_API_LOG_PATH", str(tmp_path / "api_calls.jsonl"))

    monkeypatch.setattr(qdrant_client, "QdrantClient", _fake_qdrant_client)
    monkeypatch.setattr(hs_module, "_get_embedding_model", lambda _name: _DummyEmbeddingModel())
    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())

    # 1. search() succeeds against Qdrant Server even though missing_local_dir does not exist
    results = search(
        query="Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?",
        top_k=3,
        db_path=str(missing_local_dir),
        use_rerank=False,
    )
    assert results
    assert results[0]["scope_mismatch"] is False
    assert results[0]["chunk_id"] == "ITC_Server_chunk_0001"
    assert not missing_local_dir.exists()

    # 2. GET /health reports qdrant_mode="server" and live count=128 without local DB dir
    with TestClient(api_module.app) as client:
        health_resp = client.get("/health")

    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["qdrant_mode"] == "server"
    assert health_data["total_chunks"] == 128
    assert all(url == "http://qdrant-server:6333" for url in captured_urls)


def test_entity_registry_qdrant_server_fallback_when_chunks_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """EntityRegistry bootstraps companies from remote Qdrant Server when local chunks/DB are absent."""
    server_payloads = [
        {
            "chunk_id": "vcb_1",
            "source_file": "VCB_2024.pdf",
            "company": "Ngân hàng TMCP Ngoại thương Việt Nam (Vietcombank - VCB)",
            "standard": "VAS",
            "doc_tags": ["vcb"],
            "text": "Vietcombank 2024",
        },
        _SAMPLE_SERVER_CHUNK,
    ]

    def _fake_qdrant_client(*args: Any, **kwargs: Any) -> _StubQdrantClient:
        assert kwargs.get("url") == "http://qdrant-registry:6333"
        return _StubQdrantClient(points=server_payloads, init_kwargs=kwargs)

    monkeypatch.setenv("QDRANT_URL", "http://qdrant-registry:6333")
    monkeypatch.setattr(qdrant_client, "QdrantClient", _fake_qdrant_client)

    registry = EntityRegistry.from_sources(
        config_path=None,
        chunks_path=tmp_path / "missing_chunks.json",
        db_path=tmp_path / "missing_qdrant_dir",
    )
    assert registry.detect_entity_tags("So sánh lợi nhuận của Vietcombank và INTRESCO năm 2024") == (
        "itc",
        "vcb",
    )


def test_zero_code_entity_onboarding_from_custom_yaml(tmp_path: Path) -> None:
    """Adding new companies exclusively via entities.yaml works across retrieval scope & guardrails."""
    custom_yaml = tmp_path / "entities.yaml"
    custom_yaml.write_text(
        """
entities:
  ifrs:
    display_name: "IFRS"
    is_standard: true
    aliases:
      - "IFRS"

  hpg:
    display_name: "Công ty Cổ phần Tập đoàn Hòa Phát (HPG)"
    aliases:
      - "HPG"
      - "Hòa Phát"
      - "Hoa Phat Group"
      - "Công ty Cổ phần Tập đoàn Hòa Phát"

  frt:
    display_name: "Công ty Cổ phần Bán lẻ Kỹ thuật số FPT (FPT Retail - FRT)"
    aliases:
      - "FRT"
      - "FPT Retail"
      - "Nhà thuốc Long Châu"
      - "Bán lẻ Kỹ thuật số FPT"
""".strip(),
        encoding="utf-8",
    )

    registry = EntityRegistry.from_sources(
        config_path=custom_yaml,
        chunks_path=None,
        db_path=None,
    )
    set_default_registry(registry)

    # 1. Single-entity & brand/English alias recognition (zero Python edits)
    assert detect_entity_tags("Doanh thu thuần của Hoa Phat Group năm 2024 là bao nhiêu?") == ("hpg",)
    assert detect_entity_tags("Lợi nhuận gộp của Nhà thuốc Long Châu quý 4/2024?") == ("frt",)

    # 2. Multi-entity comparison scope detection
    comp = detect_query_scope("So sánh doanh thu giữa Hòa Phát và FPT Retail năm 2024")
    assert comp.entity_tags == ("frt", "hpg")
    assert comp.is_comparison is True

    # 3. Guardrail verify_numbers accepts grounded answer and rejects metric swap on onboarded entity
    frt_table = (
        "| Mã số | Chỉ tiêu | Năm 2024 | Năm 2023 |\n"
        "| --- | --- | --- | --- |\n"
        "| 10 | Doanh thu thuần về bán hàng và cung cấp dịch vụ | 40.104.200.000.000 | 31.850.100.000.000 |\n"
        "| 11 | Giá vốn hàng bán và dịch vụ cung cấp | 32.250.500.000.000 | 26.700.000.000.000 |"
    )
    grounded = (
        "Năm 2024, doanh thu thuần của FPT Retail (FRT) đạt 40.104.200.000.000 VND "
        "[FRT_2024.pdf | FRT_chunk_0001]."
    )
    swapped = (
        "Năm 2024, giá vốn hàng bán của Nhà thuốc Long Châu (FRT) đạt 40.104.200.000.000 VND "
        "[FRT_2024.pdf | FRT_chunk_0001]."
    )

    ok_res = verify_numbers(grounded, [frt_table])
    assert ok_res.ok is True
    assert "40.104.200.000.000" in ok_res.exact_numbers

    bad_res = verify_numbers(swapped, [frt_table])
    assert bad_res.ok is False
    assert bad_res.misattributed_numbers
