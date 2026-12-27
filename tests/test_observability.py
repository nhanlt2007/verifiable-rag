"""Offline tests for GĐ2 observability: X-Request-ID, JSON logging, query privacy."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

import src.api.app as api_module
import src.generation.answer_generator as gen_module
from src.api.logging_config import (
    JsonLogFormatter,
    RequestIdLogFilter,
    close_audit_log_handlers,
    get_request_id,
)
from src.api.metrics import RAGMetrics, add_stage_duration
from src.api.security import SlidingWindowRateLimiter, sanitize_request_id
from src.generation.answer_generator import GuardrailConfig
from src.generation.schemas import _LLMGroundedPayload

_MOCK_CHUNK_TEXT = """
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 2.226.140.974.957 | 1.900.000.000.000 |
""".strip()


def _mock_search_results() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0002",
            "source_file": "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
            "page": 2,
            "score": 0.95,
            "rrf_score": 0.03,
            "rerank_score": 0.95,
            "report_period_type": "quarter",
            "report_quarter": 4,
            "report_year": 2024,
            "doc_tags": ["itc"],
            "merged_chunk_ids": ["ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0002"],
            "scope_mismatch": False,
            "scope_mismatch_reason": None,
            "text": _MOCK_CHUNK_TEXT,
        }
    ]


def _mock_grounded_payload() -> _LLMGroundedPayload:
    return _LLMGroundedPayload(
        has_sufficient_context=True,
        answer=(
            "Tại ngày 31/12/2024, tài sản ngắn hạn của ITC là 2.226.140.974.957 VND "
            "[ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf | ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0002]."
        ),
    )


@pytest.fixture
def obs_api_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Isolated offline API environment using tmp_path only (never touches data/qdrant_db/)."""
    log_path = tmp_path / "api_calls.jsonl"
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key-secret")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("RAG_API_LOG_PATH", str(log_path))
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    monkeypatch.delenv("RAG_LOG_QUERIES", raising=False)
    monkeypatch.delenv("RAG_LOG_FORMAT", raising=False)

    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())
    monkeypatch.setattr(api_module, "_read_qdrant_chunk_count", lambda *a, **kw: 10)
    monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _mock_search_results())
    monkeypatch.setattr(gen_module, "_call_gemini", lambda *a, **kw: _mock_grounded_payload())

    old_state = getattr(api_module.app.state, "rag", None)
    api_module.app.state.rag = api_module._AppRuntimeState(
        db_path=str(tmp_path / "unused_db"),
        collection_name="financial_chunks",
        embedding_model="intfloat/multilingual-e5-base",
        reranker_model="BAAI/bge-reranker-v2-m3",
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        base_config=GuardrailConfig(),
        log_path=log_path,
        api_key=None,
        rate_limiter=SlidingWindowRateLimiter(max_requests=30),
    )
    try:
        yield log_path
    finally:
        if old_state is None:
            if hasattr(api_module.app.state, "rag"):
                delattr(api_module.app.state, "rag")
        else:
            api_module.app.state.rag = old_state


def test_request_id_validation_reuses_valid_and_generates_uuid4_on_invalid(
    obs_api_env: Path,
) -> None:
    """Valid ^[A-Za-z0-9._-]{8,64}$ is reused; missing/short/malformed headers get a UUID4."""
    assert sanitize_request_id("client_req-01.abc") == "client_req-01.abc"
    assert sanitize_request_id("a" * 64) == "a" * 64

    for bad_id in (None, "", "short7", "a" * 65, "bad id space", "bad\ninject", "bad/slash"):
        generated = sanitize_request_id(bad_id)
        parsed = uuid.UUID(generated)
        assert parsed.version == 4

    client = TestClient(api_module.app)
    resp_valid = client.get("/health", headers={"X-Request-ID": "valid-req_001.xyz"})
    assert resp_valid.status_code == 200
    assert resp_valid.headers["x-request-id"] == "valid-req_001.xyz"

    resp_short = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert resp_short.status_code == 200
    assert uuid.UUID(resp_short.headers["x-request-id"]).version == 4

    resp_missing = client.get("/health")
    assert resp_missing.status_code == 200
    assert uuid.UUID(resp_missing.headers["x-request-id"]).version == 4


def test_contextvars_propagates_request_id_and_json_log_redacts_secrets_and_queries(
    obs_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON logs emit required fields, propagate request_id into threadpool, and redact secrets/queries."""
    monkeypatch.setenv("RAG_LOG_FORMAT", "json")
    monkeypatch.setenv("RAG_API_KEY", "super-secret-api-key-999")
    api_module.app.state.rag.api_key = "super-secret-api-key-999"

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(RequestIdLogFilter())

    ns_logger = logging.getLogger("verifiable_rag")
    prev_level = ns_logger.level
    ns_logger.setLevel(logging.INFO)
    ns_logger.addHandler(handler)

    worker_seen_req_ids: list[str] = []

    def _spy_search(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        worker_seen_req_ids.append(get_request_id())
        logging.getLogger("verifiable_rag.retrieval").info("worker_retrieval_probe")
        return _mock_search_results()

    monkeypatch.setattr(gen_module, "search", _spy_search)
    raw_secret_question = "Tài sản ngắn hạn mật của ITC tại ngày 31/12/2024 là bao nhiêu?"
    expected_hash = hashlib.sha256(raw_secret_question.encode("utf-8")).hexdigest()

    try:
        client = TestClient(api_module.app)
        resp = client.post(
            "/query",
            json={"question": raw_secret_question},
            headers={
                "X-Request-ID": "trace-json-2026-01",
                "X-API-Key": "super-secret-api-key-999",
            },
        )
    finally:
        ns_logger.removeHandler(handler)
        ns_logger.setLevel(prev_level)

    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "trace-json-2026-01"
    # contextvars propagated into run_in_threadpool worker thread
    assert worker_seen_req_ids == ["trace-json-2026-01"]

    raw_log_output = stream.getvalue()
    assert "super-secret-api-key-999" not in raw_log_output
    assert "test-dummy-gemini-key-secret" not in raw_log_output
    assert raw_secret_question not in raw_log_output

    parsed_logs = [json.loads(line) for line in raw_log_output.splitlines() if line.strip()]
    assert any(
        rec["message"] == "worker_retrieval_probe" and rec["request_id"] == "trace-json-2026-01"
        for rec in parsed_logs
    )

    http_logs = [rec for rec in parsed_logs if rec["message"].startswith("http_request")]
    assert len(http_logs) == 1
    http_rec = http_logs[0]
    for required_field in (
        "timestamp",
        "level",
        "request_id",
        "path",
        "status_code",
        "latency_ms",
        "outcome",
    ):
        assert required_field in http_rec and http_rec[required_field] is not None
    assert http_rec["request_id"] == "trace-json-2026-01"
    assert http_rec["path"] == "/query"
    assert http_rec["status_code"] == 200
    assert http_rec["outcome"] == "verified"
    assert http_rec["question_sha256"] == expected_hash
    assert http_rec["question_length"] == len(raw_secret_question)
    assert "question" not in http_rec

    # Audit JSONL also hides raw question by default
    audit_rec = json.loads(obs_api_env.read_text(encoding="utf-8").splitlines()[0])
    assert audit_rec["request_id"] == "trace-json-2026-01"
    assert audit_rec["question_sha256"] == expected_hash
    assert audit_rec["question_length"] == len(raw_secret_question)
    assert "question" not in audit_rec


def test_raw_question_logged_only_when_rag_log_queries_true(
    obs_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw question text is included only when RAG_LOG_QUERIES=true."""
    monkeypatch.setenv("RAG_LOG_QUERIES", "true")
    question = "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?"

    client = TestClient(api_module.app)
    resp = client.post(
        "/query",
        json={"question": question},
        headers={"X-Request-ID": "trace-optin-001"},
    )
    assert resp.status_code == 200

    audit_rec = json.loads(obs_api_env.read_text(encoding="utf-8").splitlines()[0])
    assert audit_rec["question"] == question
    assert audit_rec["question_length"] == len(question)
    assert audit_rec["question_sha256"] == hashlib.sha256(question.encode("utf-8")).hexdigest()


def test_audit_jsonl_rotates_according_to_env_limits(
    obs_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """logs/api_calls.jsonl rotates via RotatingFileHandler respecting RAG_API_LOG_MAX_BYTES/BACKUP_COUNT."""
    monkeypatch.setenv("RAG_API_LOG_MAX_BYTES", "500")
    monkeypatch.setenv("RAG_API_LOG_BACKUP_COUNT", "2")
    close_audit_log_handlers()

    client = TestClient(api_module.app)
    try:
        for idx in range(6):
            resp = client.post(
                "/query",
                json={"question": f"Tài sản ngắn hạn của ITC tại ngày 31/12/2024? (#{idx})"},
                headers={"X-Request-ID": f"rot-check-000{idx}"},
            )
            assert resp.status_code == 200
    finally:
        close_audit_log_handlers()

    backup_1 = obs_api_env.with_name(f"{obs_api_env.name}.1")
    backup_2 = obs_api_env.with_name(f"{obs_api_env.name}.2")
    backup_3 = obs_api_env.with_name(f"{obs_api_env.name}.3")

    assert obs_api_env.exists()
    assert backup_1.exists()
    assert backup_2.exists()
    assert not backup_3.exists()

    # Every line across active and rotated files is valid JSON with privacy preserved
    for path in (obs_api_env, backup_1, backup_2):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines
        for line in lines:
            rec = json.loads(line)
            assert rec["request_id"].startswith("rot-check-000")
            assert "question_sha256" in rec
            assert "question" not in rec


def test_metrics_endpoint_exposes_bounded_counters_and_stage_histograms(
    obs_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /metrics exposes text/plain; version=0.0.4 with bounded labels & 5 stage histograms."""
    isolated_registry = CollectorRegistry()
    api_module.app.state.rag.metrics = RAGMetrics(registry=isolated_registry)
    api_module.app.state.rag.metrics_token = None

    def _timed_search(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        add_stage_duration("retrieval", 0.012)
        add_stage_duration("rerank", 0.028)
        return _mock_search_results()

    monkeypatch.setattr(gen_module, "search", _timed_search)

    client = TestClient(api_module.app)

    # 1. Verified /query
    r_ok = client.post("/query", json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024?"})
    assert r_ok.status_code == 200
    assert r_ok.json()["has_sufficient_context"] is True

    # 2. Refused /query (unverified fabricated number)
    monkeypatch.setattr(
        gen_module,
        "_call_gemini",
        lambda *a, **kw: _LLMGroundedPayload(
            has_sufficient_context=True,
            answer=(
                "Tài sản ngắn hạn là 999.999.999.999 VND "
                "[ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf | ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0002]."
            ),
        ),
    )
    r_ref = client.post("/query", json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024?"})
    assert r_ref.status_code == 200
    assert r_ref.json()["has_sufficient_context"] is False
    assert r_ref.json()["guardrail_reason"] == "unverified_numbers"

    # 3. Unmatched arbitrary paths must collapse to /other (bounded cardinality)
    assert client.get("/arbitrary-path-alpha-123").status_code == 404
    assert client.get("/arbitrary-path-beta-456").status_code == 404

    # 4. Scrape /metrics
    m_resp = client.get("/metrics")
    assert m_resp.status_code == 200
    assert m_resp.headers["content-type"].startswith("text/plain; version=0.0.4")
    body = m_resp.text

    # Bounded request counters (route templates + status classes)
    assert 'rag_requests_total{endpoint="/query",outcome="verified",status="2xx"} 1.0' in body
    assert 'rag_requests_total{endpoint="/query",outcome="refused",status="2xx"} 1.0' in body
    assert 'rag_requests_total{endpoint="/other",outcome="error",status="4xx"} 2.0' in body
    assert "arbitrary-path-alpha-123" not in body
    assert "arbitrary-path-beta-456" not in body

    # Refusal counter by finite reason
    assert 'rag_refusals_total{reason="unverified_numbers"} 1.0' in body

    # All 5 pipeline stages recorded in histogram
    for stage in ("retrieval", "rerank", "llm", "verify", "total"):
        assert f'rag_stage_duration_seconds_count{{stage="{stage}"}} 2.0' in body


def test_metrics_endpoint_protected_by_optional_rag_metrics_token(
    obs_api_env: Path,
) -> None:
    """When RAG_METRICS_TOKEN is set, /metrics requires matching Bearer or X-Metrics-Token."""
    isolated_registry = CollectorRegistry()
    api_module.app.state.rag.metrics = RAGMetrics(registry=isolated_registry)
    api_module.app.state.rag.metrics_token = "metrics-secret-token-42"

    client = TestClient(api_module.app)

    r_no_tok = client.get("/metrics")
    assert r_no_tok.status_code == 401
    assert "metrics-secret-token-42" not in r_no_tok.text

    r_bad = client.get("/metrics", headers={"Authorization": "Bearer wrong-token"})
    assert r_bad.status_code == 401

    r_bearer = client.get("/metrics", headers={"Authorization": "Bearer metrics-secret-token-42"})
    assert r_bearer.status_code == 200
    assert r_bearer.headers["content-type"].startswith("text/plain; version=0.0.4")

    r_hdr = client.get("/metrics", headers={"X-Metrics-Token": "metrics-secret-token-42"})
    assert r_hdr.status_code == 200

