"""Concurrency & responsiveness tests for the FastAPI Verifiable RAG service.

Verifies that ``_QDRANT_LOCK`` protects only local retrieval/reranking operations and is
released before network LLM calls, ensuring:
1. ``GET /health`` responds promptly while ``POST /query`` is awaiting a slow LLM call.
2. Multiple concurrent ``POST /query`` requests overlap their LLM waits instead of being
   serialized, return valid grounded/verified payloads, and write uncorrupted JSONL logs.
3. ``_QDRANT_LOCK`` is strictly held during retrieval (``search``) and released before
   ``_call_gemini`` executes.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import src.api.app as api_module
import src.generation.answer_generator as gen_module
from src.generation.answer_generator import _LLMGroundedPayload

_MOCK_ITC_CHUNK_TEXT = """
## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT
Tại ngày 31 tháng 12 năm 2024
Đơn vị tính: VND
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 2.134.567.890.123 | 1.987.654.321.000 |
""".strip()


def _make_mock_search_results() -> list[dict[str, Any]]:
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
            "text": _MOCK_ITC_CHUNK_TEXT,
        }
    ]


def _make_grounded_payload() -> _LLMGroundedPayload:
    return _LLMGroundedPayload(
        has_sufficient_context=True,
        answer=(
            "Tại ngày 31/12/2024, tài sản ngắn hạn của ITC là 2.134.567.890.123 VND "
            "[ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf | ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0005]."
        ),
    )


@pytest.fixture
def isolated_api_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolate API runtime state, Qdrant DB, log file, and skip heavy model downloads."""
    from qdrant_client import QdrantClient, models

    log_path = tmp_path / "api_calls.jsonl"
    db_dir = tmp_path / "qdrant_test_db"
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
                    payload=_make_mock_search_results()[0],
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

    # Avoid loading heavyweight HuggingFace models during unit tests
    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())

    # Reset cached app.state.rag and Qdrant count cache before and after test
    api_module._QDRANT_COUNT_CACHE.clear()
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")
    yield log_path
    api_module._QDRANT_COUNT_CACHE.clear()
    if hasattr(api_module.app.state, "rag"):
        delattr(api_module.app.state, "rag")


def test_demo_ui_root_returns_html_with_query_controls(
    isolated_api_env: Path,
) -> None:
    """``GET /`` must serve the strict-CSP HTML demo UI and static CSS/JS assets."""
    with TestClient(api_module.app) as client:
        resp = client.get("/")
        css_resp = client.get("/static/styles.css")
        js_resp = client.get("/static/app.js")

    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    html = resp.text
    assert "Verifiable RAG" in html
    assert 'id="queryForm"' in html
    assert 'action="/query"' in html
    assert 'href="/static/styles.css"' in html
    assert 'src="/static/app.js"' in html
    assert "style=" not in html
    assert 'data-preset="exact"' in html
    assert 'data-preset="derived"' in html
    assert 'data-preset="trap"' in html

    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers.get("content-type", "")
    assert js_resp.status_code == 200
    assert 'fetch("/query"' in js_resp.text
    assert 'fetch("/health"' in js_resp.text


def test_lock_is_held_during_retrieval_and_released_before_llm(
    monkeypatch: pytest.MonkeyPatch,
    isolated_api_env: Path,
) -> None:
    """``_QDRANT_LOCK`` must be locked inside ``search()`` and unlocked inside ``_call_gemini()``."""
    lock_states: dict[str, bool] = {}

    def fake_search(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        lock_states["in_search"] = api_module._QDRANT_LOCK.locked()
        return _make_mock_search_results()

    def fake_call_gemini(*args: Any, **kwargs: Any) -> _LLMGroundedPayload:
        lock_states["in_llm"] = api_module._QDRANT_LOCK.locked()
        return _make_grounded_payload()

    monkeypatch.setattr(gen_module, "search", fake_search)
    monkeypatch.setattr(gen_module, "_call_gemini", fake_call_gemini)

    with TestClient(api_module.app) as client:
        resp = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["has_sufficient_context"] is True
    assert body["verified_numbers"]["ok"] is True
    assert len(body["citations"]) == 1
    assert "2.134.567.890.123" in (body["citations"][0].get("text") or "")
    assert lock_states == {"in_search": True, "in_llm": False}


def test_health_responds_quickly_while_query_awaits_llm(
    monkeypatch: pytest.MonkeyPatch,
    isolated_api_env: Path,
) -> None:
    """``GET /health`` must respond immediately even while ``POST /query`` is blocked on Gemini API."""
    llm_entered = threading.Event()
    llm_release = threading.Event()
    llm_delay_sec = 1.5

    monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _make_mock_search_results())

    def slow_call_gemini(*args: Any, **kwargs: Any) -> _LLMGroundedPayload:
        llm_entered.set()
        # Wait until either test lets us proceed or fallback timeout elapses
        llm_release.wait(timeout=llm_delay_sec)
        return _make_grounded_payload()

    monkeypatch.setattr(gen_module, "_call_gemini", slow_call_gemini)

    with TestClient(api_module.app) as client:
        query_holder: dict[str, Any] = {}

        def _run_query() -> None:
            query_holder["response"] = client.post(
                "/query",
                json={"question": "Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu?"},
            )

        query_thread = threading.Thread(target=_run_query, daemon=True)
        query_thread.start()

        assert llm_entered.wait(timeout=3.0), "POST /query did not reach LLM call in time"

        # 1. Warm GET /health responds almost instantly while LLM is waiting
        warm_started = time.perf_counter()
        health_resp = client.get("/health")
        warm_elapsed = time.perf_counter() - warm_started

        # 2. Even with cold cache (forcing a live Qdrant read under _QDRANT_LOCK),
        #    GET /health must NOT be blocked by the in-flight LLM call.
        api_module._QDRANT_COUNT_CACHE.clear()
        cold_started = time.perf_counter()
        cold_health_resp = client.get("/health")
        cold_elapsed = time.perf_counter() - cold_started
        query_still_running = query_thread.is_alive()

        llm_release.set()
        query_thread.join(timeout=5.0)

    assert health_resp.status_code == 200
    assert cold_health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["total_chunks"] > 0
    assert cold_health_resp.json()["total_chunks"] == health_data["total_chunks"]
    assert query_still_running is True, "Expected /health to finish before slow LLM query returned"
    assert warm_elapsed < 0.15, f"Warm GET /health took too long ({warm_elapsed:.3f}s)"
    assert cold_elapsed < 1.0, f"Cold GET /health was blocked ({cold_elapsed:.3f}s)"

    query_resp = query_holder["response"]
    assert query_resp.status_code == 200
    query_data = query_resp.json()
    assert query_data["has_sufficient_context"] is True
    assert query_data["verified_numbers"]["ok"] is True


def test_concurrent_queries_overlap_llm_calls_and_log_safely(
    monkeypatch: pytest.MonkeyPatch,
    isolated_api_env: Path,
) -> None:
    """Multiple concurrent ``POST /query`` calls must overlap LLM waits and write valid JSONL logs."""
    num_requests = 4
    llm_sleep_sec = 0.35

    in_flight_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    # Barrier verifies at least 2 requests enter the LLM stage simultaneously
    concurrent_llm_reached = threading.Event()

    monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _make_mock_search_results())

    def delayed_call_gemini(query: str, context_text: str, model_name: str) -> _LLMGroundedPayload:
        nonlocal in_flight, max_in_flight
        with in_flight_lock:
            in_flight += 1
            if in_flight > max_in_flight:
                max_in_flight = in_flight
            if max_in_flight >= 2:
                concurrent_llm_reached.set()
        try:
            time.sleep(llm_sleep_sec)
            return _make_grounded_payload()
        finally:
            with in_flight_lock:
                in_flight -= 1

    monkeypatch.setattr(gen_module, "_call_gemini", delayed_call_gemini)

    questions = [
        f"Tài sản ngắn hạn của ITC tại ngày 31/12/2024 là bao nhiêu? (req #{idx})"
        for idx in range(num_requests)
    ]

    with TestClient(api_module.app) as client:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=num_requests) as pool:
            futures = [
                pool.submit(client.post, "/query", json={"question": q})
                for q in questions
            ]
            responses = [f.result(timeout=10.0) for f in futures]
        total_elapsed = time.perf_counter() - started

    # 1. All requests succeeded with verified grounded answers
    for resp in responses:
        assert resp.status_code == 200
        body = resp.json()
        assert body["has_sufficient_context"] is True
        assert body["verified_numbers"]["ok"] is True
        assert "2.134.567.890.123" in body["verified_numbers"]["exact"]
        assert len(body["citations"]) == 1

    # 2. LLM calls genuinely overlapped (not serialized)
    assert concurrent_llm_reached.is_set(), "LLM calls did not overlap concurrently"
    assert max_in_flight >= 2, f"Expected >=2 concurrent LLM calls, observed {max_in_flight}"
    serialized_lower_bound = num_requests * llm_sleep_sec
    assert total_elapsed < serialized_lower_bound * 0.75, (
        f"Concurrent batch took {total_elapsed:.3f}s (near serialized {serialized_lower_bound:.2f}s)"
    )

    # 3. JSONL audit log has all 4 intact records (privacy-safe hashed questions by default)
    log_lines = isolated_api_env.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == num_requests
    records = [json.loads(line) for line in log_lines]
    assert all("question" not in rec for rec in records)
    logged_hashes = {rec["question_sha256"] for rec in records}
    expected_hashes = {hashlib.sha256(q.encode("utf-8")).hexdigest() for q in questions}
    assert logged_hashes == expected_hashes
