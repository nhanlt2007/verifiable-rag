"""Offline Production Enterprise tests: shared Redis rate limiting, safe fallback & resilience.

Verifies without any external network services or changes to ``data/qdrant_db/``:
1. ``REDIS_URL`` enables shared rate-limit counting across multiple workers with TTL & prefix.
2. When Redis raises connection/runtime errors, rate limiting transparently falls back to
   in-memory (still enforcing HTTP 429) while ``GET /health`` surfaces degraded status cleanly.
3. Upstream LLM timeouts map cleanly to HTTP 504 and LLM upstream failures to HTTP 502 with
   zero stack trace or secret leakage (CWE-209).
4. Qdrant Server connection outages surface ``degraded`` in ``GET /health`` and map to
   HTTP 503 on ``POST /query`` without leaking internal hosts/IPs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import qdrant_client
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

import src.api.app as api_module
import src.api.security as security_module
import src.generation.answer_generator as gen_module
import src.retrieval.hybrid_search as hs_module
from src.api.security import create_rate_limiter
from src.generation.llm_clients import LLMTimeoutError, LLMUpstreamError
from src.generation.schemas import _LLMGroundedPayload

_MOCK_CHUNK_TEXT = """
## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT
Tại ngày 31 tháng 12 năm 2024
Đơn vị tính: VND
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 2.134.567.890.123 | 1.987.654.321.000 |
""".strip()


def _mock_search_results() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0005",
            "source_file": "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
            "page": 5,
            "score": 0.91,
            "rrf_score": 0.032,
            "rerank_score": 0.91,
            "report_period_type": "quarter",
            "report_quarter": 4,
            "report_year": 2024,
            "doc_tags": ["itc"],
            "merged_chunk_ids": ["ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0005"],
            "scope_mismatch": False,
            "scope_mismatch_reason": None,
            "text": _MOCK_CHUNK_TEXT,
        }
    ]


def _mock_grounded_payload() -> _LLMGroundedPayload:
    return _LLMGroundedPayload(
        has_sufficient_context=True,
        answer=(
            "Tại ngày 31/12/2024, tài sản ngắn hạn của ITC là 2.134.567.890.123 VND "
            "[ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf | ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0005]."
        ),
    )


class _FakeRedis:
    """In-memory stub simulating a shared Redis server supporting atomic Lua eval."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}
        self.eval_calls: int = 0

    def eval(self, script: str, numkeys: int, key: str, ttl_seconds: int) -> int:
        assert numkeys == 1
        assert "INCR" in script and "EXPIRE" in script
        self.eval_calls += 1
        new_val = self.counts.get(key, 0) + 1
        self.counts[key] = new_val
        if new_val == 1:
            self.ttls[key] = int(ttl_seconds)
        return new_val


class _BrokenRedis:
    """Stub simulating an unreachable Redis server."""

    def eval(self, _script: str, _numkeys: int, _key: str, _ttl_seconds: int) -> int:
        raise ConnectionError("redis://internal-redis:6379 connection refused")


@pytest.fixture
def enterprise_api_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Isolated FastAPI test environment with a temporary Qdrant DB."""
    log_path = tmp_path / "api_calls.jsonl"
    db_dir = tmp_path / "qdrant_ent_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(db_dir))
    try:
        client.create_collection(
            collection_name="financial_chunks",
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        client.upsert(
            collection_name="financial_chunks",
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0, 0.0, 0.0],
                    payload=_mock_search_results()[0],
                )
            ],
        )
    finally:
        client.close()
    (db_dir / "index_meta.json").write_text(
        json.dumps(
            {
                "collection_name": "financial_chunks",
                "model_name": "intfloat/multilingual-e5-base",
                "vector_size": 4,
                "total_chunks": 1,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("RAG_DB_PATH", str(db_dir))
    monkeypatch.setenv("RAG_API_LOG_PATH", str(log_path))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    monkeypatch.setenv("RAG_RATE_LIMIT_RPM", "30")
    monkeypatch.setenv("RAG_TRUST_PROXY", "false")

    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())
    monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _mock_search_results())
    monkeypatch.setattr(gen_module, "_call_gemini", lambda *a, **kw: _mock_grounded_payload())

    hs_module._BM25_CACHE.clear()
    api_module._QDRANT_COUNT_CACHE.clear()
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")
    yield log_path
    hs_module._BM25_CACHE.clear()
    api_module._QDRANT_COUNT_CACHE.clear()
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")


def test_redis_rate_limiter_shares_counter_across_workers_with_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two separate worker instances sharing REDIS_URL must enforce one global limit & set TTL."""
    shared_redis = _FakeRedis()
    monkeypatch.setenv("REDIS_URL", "redis://shared-redis:6379/0")
    monkeypatch.setattr(
        security_module,
        "_create_redis_client",
        lambda _url, _timeout: shared_redis,
    )

    worker_1 = create_rate_limiter(max_requests=2, window_seconds=60.0)
    worker_2 = create_rate_limiter(max_requests=2, window_seconds=60.0)

    assert worker_1.allow("203.0.113.10", now=1205.0) == (True, 0)
    assert worker_2.allow("203.0.113.10", now=1210.0) == (True, 0)
    allowed, retry_after = worker_1.allow("203.0.113.10", now=1215.0)
    assert allowed is False
    assert retry_after == 45

    assert worker_1.backend_status() == {"mode": "redis", "degraded": False}
    assert shared_redis.eval_calls == 3
    assert len(shared_redis.counts) == 1
    created_key = next(iter(shared_redis.counts))
    assert created_key.startswith("verifiable_rag:rl:203.0.113.10:")
    assert shared_redis.ttls[created_key] == 61


def test_redis_rate_limiter_falls_back_to_memory_when_redis_fails(
    monkeypatch: pytest.MonkeyPatch,
    enterprise_api_env: Path,
) -> None:
    """If Redis fails at runtime, API stays alive via in-memory fallback and /health marks degraded."""
    monkeypatch.setenv("REDIS_URL", "redis://broken-redis:6379/0")
    monkeypatch.setenv("RAG_RATE_LIMIT_RPM", "2")
    monkeypatch.setattr(
        security_module,
        "_create_redis_client",
        lambda _url, _timeout: _BrokenRedis(),
    )
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")

    with TestClient(api_module.app) as client:
        r1 = client.post("/query", json={"question": "Tài sản ngắn hạn ITC 31/12/2024? (1)"})
        r2 = client.post("/query", json={"question": "Tài sản ngắn hạn ITC 31/12/2024? (2)"})
        r3 = client.post("/query", json={"question": "Tài sản ngắn hạn ITC 31/12/2024? (3)"})
        health_resp = client.get("/health")

    # API stayed up and still enforced the 2 RPM limit via in-memory fallback
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["retry-after"]) >= 1

    # /health exposes degraded rate-limiter status cleanly without breaking schema
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "degraded"
    assert health_data["rate_limit_backend"] == "redis_fallback_memory"
    assert health_data["components"]["rate_limiter"] == "degraded"
    assert health_data["components"]["qdrant"] == "ok"


def test_api_maps_llm_timeout_to_504_without_leaking_details(
    monkeypatch: pytest.MonkeyPatch,
    enterprise_api_env: Path,
) -> None:
    """Upstream LLM timeout must return HTTP 504 + request_id with zero internal detail leaks."""

    def _timeout_gemini(*_args: Any, **_kwargs: Any) -> _LLMGroundedPayload:
        raise LLMTimeoutError("upstream https://internal-gemini.corp:8443 timed out after 60s")

    monkeypatch.setattr(gen_module, "_call_gemini", _timeout_gemini)

    with TestClient(api_module.app) as client:
        resp = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?"},
            headers={"X-Request-ID": "req-timeout-504"},
        )

    assert resp.status_code == 504
    detail = resp.json()["detail"]
    assert "req-timeout-504" in detail
    assert "internal-gemini.corp" not in detail
    assert "8443" not in detail


def test_api_maps_llm_upstream_error_to_502_without_leaking_details(
    monkeypatch: pytest.MonkeyPatch,
    enterprise_api_env: Path,
) -> None:
    """Upstream LLM API/network errors must return HTTP 502 + request_id with no secret leaks."""

    def _upstream_fail(*_args: Any, **_kwargs: Any) -> _LLMGroundedPayload:
        raise LLMUpstreamError("Bearer sk-secret-token-xyz rejected by upstream gateway")

    monkeypatch.setattr(gen_module, "_call_gemini", _upstream_fail)

    with TestClient(api_module.app) as client:
        resp = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?"},
            headers={"X-Request-ID": "req-upstream-502"},
        )

    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert "req-upstream-502" in detail
    assert "sk-secret-token-xyz" not in detail


def test_api_maps_qdrant_server_outage_to_503_and_health_degraded(
    monkeypatch: pytest.MonkeyPatch,
    enterprise_api_env: Path,
    tmp_path: Path,
) -> None:
    """When Qdrant Server is unreachable, /health reports degraded and POST /query returns safe 503."""

    class _DummyVector:
        def tolist(self) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    class _DummyEmbed:
        def encode(self, _text: str, **_kwargs: Any) -> _DummyVector:
            return _DummyVector()

    class _UnreachableQdrantClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def collection_exists(self, _name: str) -> bool:
            raise ConnectionError("dial tcp 10.24.0.99:6333: connect: connection refused")

        def close(self) -> None:
            pass

    monkeypatch.setenv("QDRANT_URL", "http://10.24.0.99:6333")
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "missing_local_db"))
    monkeypatch.setattr(qdrant_client, "QdrantClient", _UnreachableQdrantClient)
    monkeypatch.setattr(hs_module, "_get_embedding_model", lambda _name: _DummyEmbed())
    # Use real search() so VectorStoreUnavailableError path is exercised end-to-end
    monkeypatch.setattr(gen_module, "search", hs_module.search)

    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")

    with TestClient(api_module.app) as client:
        health_resp = client.get("/health")
        query_resp = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?"},
            headers={"X-Request-ID": "req-qdrant-503"},
        )

    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "degraded"
    assert health_data["qdrant_mode"] == "server"
    assert health_data["total_chunks"] == 0
    assert health_data["components"]["qdrant"] == "degraded"

    assert query_resp.status_code == 503
    detail = query_resp.json()["detail"]
    assert "req-qdrant-503" in detail
    assert "10.24.0.99" not in detail
    assert "6333" not in detail
