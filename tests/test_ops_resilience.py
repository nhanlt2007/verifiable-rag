"""Offline unit tests for Hạng mục 4: safe ops, deploy checks, backup/restore & resilience.

Strictly obeys B2 & B3:
- Never writes to or deletes production ``data/qdrant_db/`` or ``data/ingest_manifest.json``
  (every Qdrant / backup / restore / permission test operates exclusively under ``tmp_path``).
- Never embeds literal secret token patterns or prints secret values.
"""

from __future__ import annotations

import io
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

import src.api.app as api_module
import src.generation.answer_generator as gen_module
import src.retrieval.hybrid_search as hs_module
from src.api.logging_config import JsonLogFormatter, RequestIdLogFilter
from src.api.metrics import RAGMetrics, bind_active_metrics
from src.api.security import (
    RedisRateLimiter,
    SecurityConfigError,
    SlidingWindowRateLimiter,
    resolve_app_env,
    validate_startup_security,
)
from src.generation.answer_generator import GuardrailConfig
from src.generation.llm_cache import LLMCacheStore
from src.generation.llm_clients import LLMTimeoutError, LLMUpstreamError
from src.generation.schemas import _LLMGroundedPayload
from src.ops.backup_restore import (
    BACKUP_MANIFEST_FILENAME,
    BackupIntegrityError,
    create_backup,
    restore_backup,
    verify_backup,
)
from src.ops.deploy_check import (
    check_directory_permissions,
    check_gitignore_hygiene,
    run_deploy_check,
    scan_secrets_and_env,
)
from src.retrieval.hybrid_search import VectorStoreUnavailableError

_MOCK_CHUNK_TEXT = """
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 2.226.140.974.957 | 1.900.000.000.000 |
""".strip()


def _mock_search_results(*, rerank_degraded: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0002",
            "source_file": "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
            "page": 2,
            "score": 0.03 if rerank_degraded else 0.95,
            "rrf_score": 0.03,
            "rerank_score": None if rerank_degraded else 0.95,
            "report_period_type": "quarter",
            "report_quarter": 4,
            "report_year": 2024,
            "doc_tags": ["itc"],
            "merged_chunk_ids": ["ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0002"],
            "scope_mismatch": False,
            "scope_mismatch_reason": None,
            "rerank_skipped": rerank_degraded,
            "rerank_degraded": rerank_degraded,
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
def isolated_api_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Isolated offline API state backed solely by tmp_path (obeys B2)."""
    log_path = tmp_path / "api_calls.jsonl"
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-dummy-gemini-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("RAG_API_LOG_PATH", str(log_path))
    monkeypatch.delenv("RAG_ENV", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    monkeypatch.delenv("RAG_LOG_QUERIES", raising=False)
    monkeypatch.delenv("RAG_METRICS_TOKEN", raising=False)

    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())
    monkeypatch.setattr(api_module, "_read_qdrant_chunk_count", lambda *a, **kw: 42)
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
        metrics=RAGMetrics(),
    )
    try:
        yield log_path
    finally:
        if old_state is None:
            if hasattr(api_module.app.state, "rag"):
                delattr(api_module.app.state, "rag")
        else:
            api_module.app.state.rag = old_state


def _capture_json_logs(logger_name: str = "verifiable_rag") -> tuple[io.StringIO, logging.Handler, logging.Logger, int]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(RequestIdLogFilter())
    ns_logger = logging.getLogger(logger_name)
    prev_level = ns_logger.level
    ns_logger.setLevel(logging.INFO)
    ns_logger.addHandler(handler)
    return stream, handler, ns_logger, prev_level


# ---------------------------------------------------------------------------
# 1. Non-dev RAG_API_KEY fail-fast startup enforcement
# ---------------------------------------------------------------------------


def test_non_dev_startup_rejects_missing_weak_and_placeholder_api_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """In production/staging, missing, short, or placeholder RAG_API_KEY fails fast without leaking key."""
    assert resolve_app_env("prod") == "production"
    assert resolve_app_env("stage") == "staging"
    assert resolve_app_env("local") == "development"

    for env_name in ("production", "staging"):
        for bad_key in (None, "", "   ", "short-key-123", "changeme", "your_api_key_here"):
            with pytest.raises(SecurityConfigError) as exc_info:
                validate_startup_security(env_name=env_name, api_key=bad_key)
            err_msg = str(exc_info.value)
            assert env_name in err_msg
            if bad_key and bad_key.strip():
                assert bad_key.strip() not in err_msg

    # Verify _build_runtime_state() fails fast when RAG_ENV=production and RAG_API_KEY is unset
    monkeypatch.setenv("RAG_ENV", "production")
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-dummy-gemini-key")
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "nonexistent_db"))
    monkeypatch.setattr(api_module, "_load_dotenv_if_available", lambda: None)
    with pytest.raises(SecurityConfigError):
        api_module._build_runtime_state()


def test_production_startup_succeeds_with_strong_key_and_enforces_401(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """In production with a strong RAG_API_KEY, lifespan boots, /health shows production, /query requires key."""
    strong_key = "prod_strong_key_9f8e7d6c5b4a3210"
    log_path = tmp_path / "prod_api_calls.jsonl"
    monkeypatch.setenv("RAG_ENV", "production")
    monkeypatch.setenv("RAG_API_KEY", strong_key)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-dummy-gemini-key")
    monkeypatch.setenv("RAG_API_LOG_PATH", str(log_path))
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "unused_db"))
    monkeypatch.delenv("RAG_METRICS_TOKEN", raising=False)

    monkeypatch.setattr(api_module, "_load_dotenv_if_available", lambda: None)
    monkeypatch.setattr(api_module, "_get_embedding_model", lambda _name: object())
    monkeypatch.setattr(api_module, "get_reranker", lambda _name: object())
    monkeypatch.setattr(api_module, "_read_qdrant_chunk_count", lambda *a, **kw: 15)
    monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _mock_search_results())
    monkeypatch.setattr(gen_module, "_call_gemini", lambda *a, **kw: _mock_grounded_payload())

    old_state = getattr(api_module.app.state, "rag", None)
    try:
        with TestClient(api_module.app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            hdata = health.json()
            assert hdata["environment"] == "production"
            assert hdata["status"] == "ok"

            unauth = client.post("/query", json={"question": "Tài sản ngắn hạn của ITC 2024?"})
            assert unauth.status_code == 401

            authed = client.post(
                "/query",
                json={"question": "Tài sản ngắn hạn của ITC 2024?"},
                headers={"X-API-Key": strong_key},
            )
            assert authed.status_code == 200
            assert authed.json()["has_sufficient_context"] is True
    finally:
        if old_state is None:
            if hasattr(api_module.app.state, "rag"):
                delattr(api_module.app.state, "rag")
        else:
            api_module.app.state.rag = old_state


def test_development_mode_allows_empty_api_key_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Default development mode stays backward-compatible and logs a security WARNING when RAG_API_KEY is unset."""
    monkeypatch.delenv("RAG_ENV", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-dummy-gemini-key")
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "unused_db"))
    monkeypatch.setattr(api_module, "_load_dotenv_if_available", lambda: None)

    with caplog.at_level(logging.WARNING, logger="verifiable_rag.api"):
        state = api_module._build_runtime_state()

    assert state.app_env == "development"
    assert state.api_key is None
    assert any("RAG_API_KEY" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 2. Directory permissions & deploy secret/env scanner
# ---------------------------------------------------------------------------


def test_directory_permissions_ok_readonly_and_world_readable_warning(tmp_path: Path) -> None:
    """check_directory_permissions validates RW access, flags read-only dirs, and warns on 0644 .env."""
    data_dir = tmp_path / "data"
    logs_dir = tmp_path / "logs"
    readonly_dir = tmp_path / "readonly_backups"
    data_dir.mkdir()
    logs_dir.mkdir()
    readonly_dir.mkdir()

    env_file = tmp_path / ".env"
    env_file.write_text("# dummy\n", encoding="utf-8")
    os.chmod(env_file, 0o644)

    ok_normal, checks_normal, warnings_normal = check_directory_permissions(
        {"data": data_dir, "logs": logs_dir, "future_backup": tmp_path / "new_backups"},
        sensitive_files=(env_file,),
        require_existing=("data",),
    )
    assert ok_normal is True
    assert all(c.ok for c in checks_normal)
    assert any("world-readable" in w for w in warnings_normal)

    os.chmod(readonly_dir, 0o500)
    try:
        ok_ro, checks_ro, _ = check_directory_permissions({"backups": readonly_dir})
        # On root users os.access(W_OK) can still return True, so only assert failure for non-root
        if os.geteuid() != 0:
            assert ok_ro is False
            assert checks_ro[0].ok is False
    finally:
        os.chmod(readonly_dir, 0o700)


def test_secret_scanner_detects_env_keys_and_tokens_without_leaking_values(tmp_path: Path) -> None:
    """scan_secrets_and_env flags .env, .key, API tokens, and hardcoded assignments with full redaction."""
    # Construct synthetic token patterns dynamically so this test file contains zero literal secret patterns
    fake_google = "AIza" + "Z" * 35
    fake_openai = "sk-" + "B" * 32
    fake_rag_key = "hardcoded_prod_token_987654321"
    fake_pem_header = "-----BEGIN " + "RSA PRIVATE KEY-----"

    (tmp_path / ".env").write_text(f"RAG_API_KEY={fake_rag_key}\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
    (tmp_path / "server.key").write_text("key-material\n", encoding="utf-8")
    (tmp_path / "leaked_cfg.py").write_text(
        f'G = "{fake_google}"\n'
        f'O = "{fake_openai}"\n'
        f'PEM = "{fake_pem_header}"\n'
        f"RAG_API_KEY={fake_rag_key}\n",
        encoding="utf-8",
    )

    sec_ok, findings, scanned = scan_secrets_and_env(tmp_path, use_git=False)
    assert sec_ok is False
    assert scanned >= 2
    rules_found = {f.rule for f in findings}
    assert {
        "forbidden_env_file",
        "forbidden_key_file",
        "google_api_key",
        "openai_api_key",
        "private_key_block",
        "hardcoded_secret_assignment",
    }.issubset(rules_found)

    # .env.example must not trigger any finding
    assert not any(f.file_path == ".env.example" for f in findings)

    # B3: none of the secret values may appear in finding details
    serialized = json.dumps([f.detail for f in findings], ensure_ascii=False)
    for secret_val in (fake_google, fake_openai, fake_rag_key):
        assert secret_val not in serialized


def test_repo_deploy_check_passes_on_actual_workspace(tmp_path: Path) -> None:
    """Actual repo passes .gitignore hygiene, secret scan, and directory permissions checks."""
    repo_root = Path(__file__).resolve().parent.parent
    gi_ok, missing = check_gitignore_hygiene(repo_root)
    assert gi_ok is True, f"Thiếu mục .gitignore: {missing}"

    report = run_deploy_check(repo_root=repo_root, backup_dir=tmp_path / "backups", use_git=True)
    assert report.gitignore_ok is True
    assert report.secrets_ok is True, f"Secret findings: {report.secret_findings}"
    assert report.permissions_ok is True
    assert report.passed is True


# ---------------------------------------------------------------------------
# 3. Atomic backup, SHA-256 verification, and rollback-safe restore (tmp_path only)
# ---------------------------------------------------------------------------


def _build_temp_corpus_store(base_dir: Path, collection_name: str = "financial_chunks") -> tuple[Path, Path, Path, str]:
    """Create a real local Qdrant collection + ingest_manifest.json + chunks.json inside tmp_path."""
    db_path = base_dir / "qdrant_db"
    manifest_path = base_dir / "ingest_manifest.json"
    chunks_path = base_dir / "chunks.json"

    client = QdrantClient(path=str(db_path))
    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=idx + 1,
                vector=[0.1 * (idx + 1), 0.2, 0.3, 0.4],
                payload={
                    "chunk_id": f"TEST_chunk_{idx:04d}",
                    "source_file": "TEST_2024.pdf",
                    "page": idx + 1,
                    "text": f"Dòng kiểm thử {idx}",
                },
            )
            for idx in range(3)
        ]
        client.upsert(collection_name=collection_name, points=points)
    finally:
        client.close()

    corpus_sig = "a1b2c3d4e5f67890" * 4
    manifest_data = {
        "schema_version": 1,
        "corpus_signature": corpus_sig,
        "files": {"TEST_2024.pdf": {"chunk_ids": ["TEST_chunk_0000", "TEST_chunk_0001", "TEST_chunk_0002"]}},
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    chunks_path.write_text(
        json.dumps([{"chunk_id": f"TEST_chunk_{i:04d}"} for i in range(3)], indent=2),
        encoding="utf-8",
    )
    return db_path, manifest_path, chunks_path, corpus_sig


def test_backup_verify_and_restore_roundtrip_with_real_local_qdrant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backup -> verify -> restore roundtrip preserves exact Qdrant point count, manifest & chunks."""
    src_db, src_manifest, src_chunks, corpus_sig = _build_temp_corpus_store(tmp_path / "src")
    backup_root = tmp_path / "backups"

    summary = create_backup(
        db_path=src_db,
        manifest_path=src_manifest,
        chunks_path=src_chunks,
        output_dir=backup_root,
        snapshot_name="snap_roundtrip",
    )
    assert summary.backup_dir == backup_root / "snap_roundtrip"
    assert summary.corpus_signature == corpus_sig
    assert summary.includes_chunks is True
    assert summary.file_count >= 3
    assert (summary.backup_dir / BACKUP_MANIFEST_FILENAME).exists()

    ver = verify_backup(summary.backup_dir)
    assert ver.ok is True
    assert ver.errors == []
    assert ver.corpus_signature == corpus_sig

    # Even if QDRANT_URL is set in env, local restore verification must open local dst_db
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:19999")
    dst_root = tmp_path / "restored"
    restore_res = restore_backup(
        backup_dir=summary.backup_dir,
        db_path=dst_root / "qdrant_db",
        manifest_path=dst_root / "ingest_manifest.json",
        chunks_path=dst_root / "chunks.json",
        verify_qdrant_collection="financial_chunks",
    )
    assert restore_res.verified_qdrant_points == 3
    assert restore_res.corpus_signature == corpus_sig
    assert restore_res.chunks_path == dst_root / "chunks.json"
    restored_manifest = json.loads((dst_root / "ingest_manifest.json").read_text(encoding="utf-8"))
    assert restored_manifest["corpus_signature"] == corpus_sig
    assert (dst_root / "chunks.json").read_bytes() == src_chunks.read_bytes()


def test_restore_rejects_corrupted_backup_and_preserves_existing_destination(tmp_path: Path) -> None:
    """Tampered SHA-256 or stray file causes verify_backup to fail and restore_backup to abort untouched."""
    src_db, src_manifest, src_chunks, _ = _build_temp_corpus_store(tmp_path / "src")
    summary = create_backup(
        db_path=src_db,
        manifest_path=src_manifest,
        chunks_path=src_chunks,
        output_dir=tmp_path / "backups",
        snapshot_name="snap_corrupt",
    )

    # Corrupt ingest_manifest.json inside snapshot and drop an untracked file
    snap_manifest = summary.backup_dir / "ingest_manifest.json"
    snap_manifest.write_text(snap_manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")
    (summary.backup_dir / "stray_injected.txt").write_text("bad", encoding="utf-8")

    ver = verify_backup(summary.backup_dir)
    assert ver.ok is False
    assert any("kích thước" in e or "SHA-256" in e for e in ver.errors)
    assert any("tệp lạ" in e for e in ver.errors)

    dst_db = tmp_path / "dst" / "qdrant_db"
    dst_manifest = tmp_path / "dst" / "ingest_manifest.json"
    dst_db.mkdir(parents=True)
    sentinel_file = dst_db / "sentinel.txt"
    sentinel_file.write_text("KEEP_ME", encoding="utf-8")
    dst_manifest.write_text('{"keep": true}', encoding="utf-8")

    with pytest.raises(BackupIntegrityError):
        restore_backup(
            backup_dir=summary.backup_dir,
            db_path=dst_db,
            manifest_path=dst_manifest,
        )

    # Destination remained completely untouched
    assert sentinel_file.read_text(encoding="utf-8") == "KEEP_ME"
    assert dst_manifest.read_text(encoding="utf-8") == '{"keep": true}'


def test_restore_rolls_back_previous_qdrant_dir_on_post_swap_failure(tmp_path: Path) -> None:
    """If post-restore Qdrant collection verification fails, previous dst_db is rolled back cleanly."""
    src_db, src_manifest, src_chunks, _ = _build_temp_corpus_store(tmp_path / "src")
    summary = create_backup(
        db_path=src_db,
        manifest_path=src_manifest,
        chunks_path=src_chunks,
        output_dir=tmp_path / "backups",
        snapshot_name="snap_rollback",
    )

    dst_db = tmp_path / "dst" / "qdrant_db"
    dst_manifest = tmp_path / "dst" / "ingest_manifest.json"
    dst_db.mkdir(parents=True)
    (dst_db / "previous_sentinel.txt").write_text("ORIGINAL_DB", encoding="utf-8")

    with pytest.raises(BackupIntegrityError):
        restore_backup(
            backup_dir=summary.backup_dir,
            db_path=dst_db,
            manifest_path=dst_manifest,
            verify_qdrant_collection="missing_collection_triggers_rollback",
        )

    assert (dst_db / "previous_sentinel.txt").read_text(encoding="utf-8") == "ORIGINAL_DB"


# ---------------------------------------------------------------------------
# 4. Error observability & fail-open resilience (reranker, cache, audit log, HTTP errors)
# ---------------------------------------------------------------------------


def test_reranker_failure_fails_open_in_retrieval_and_returns_safe_refusal_on_api(
    isolated_api_state: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reranker outage falls back to RRF in retrieval and returns HTTP 200 safe refusal (0 False Accept)."""
    # Part A: direct retrieval-layer fail-open verification
    metrics = RAGMetrics()

    class _FakeQdrant:
        def query_points(self, **_kw: Any) -> Any:
            class _Resp:
                points = [
                    type("_Pt", (), {"payload": {"chunk_id": "C1"}, "score": 0.9})(),
                ]

            return _Resp()

    fake_chunk: hs_module.ChunkPayload = {
        "chunk_id": "C1",
        "source_file": "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
        "page": 2,
        "char_count": len(_MOCK_CHUNK_TEXT),
        "text": _MOCK_CHUNK_TEXT,
        "company": "ITC",
        "period": "Q4/2024",
        "standard": "VAS",
        "unit": "VND",
        "report_period_type": "quarter",
        "report_quarter": 4,
        "report_year": 2024,
        "covered_years": [2024],
        "doc_tags": ["itc"],
    }

    class _FakeBM25:
        def get_scores(self, _tokens: list[str]) -> list[float]:
            return [5.0]

    bm25_entry = hs_module._BM25CacheEntry(
        signature=(1, "financial_chunks"),
        bm25=_FakeBM25(),
        chunks=[fake_chunk],
        chunks_by_page={("ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf", 2): [fake_chunk]},
        page_statement_types={("ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf", 2): "balance_sheet"},
    )
    monkeypatch.setenv("RAG_RERANK_FAIL_OPEN", "true")
    monkeypatch.setattr(
        hs_module,
        "get_reranker",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Simulated reranker OOM")),
    )
    with bind_active_metrics(metrics):
        results = hs_module._retrieve_and_rerank_subset(
            client=_FakeQdrant(),  # type: ignore[arg-type]
            bm25_entry=bm25_entry,
            collection_name="financial_chunks",
            cleaned_query="Tài sản ngắn hạn của ITC năm 2024?",
            query_vector=[0.1, 0.2],
            allowed_files=None,
            top_k=5,
            rrf_k=60,
            candidate_multiplier=2,
            use_rerank=True,
            rerank_candidates=5,
            reranker_model="BAAI/bge-reranker-v2-m3",
            merge_adjacent_same_page=False,
            max_merged_chars=2000,
            scope_mismatch=False,
            scope_mismatch_reason=None,
        )
    assert len(results) == 1
    assert results[0].get("rerank_degraded") is True
    assert results[0].get("rerank_skipped") is True
    assert results[0]["rerank_score"] is None
    prom_text = metrics.render()[0].decode("utf-8")
    assert 'rag_errors_total{category="reranker_degraded",component="reranker"} 1.0' in prom_text

    # Part B: API-layer safe refusal (HTTP 200, never invokes Gemini, records refusal & JSON error log)
    llm_called = False

    def _forbid_llm(*_a: Any, **_kw: Any) -> Any:
        nonlocal llm_called
        llm_called = True
        raise AssertionError("LLM must NOT be called when reranker is degraded")

    monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _mock_search_results(rerank_degraded=True))
    monkeypatch.setattr(gen_module, "_call_gemini", _forbid_llm)

    stream, handler, ns_logger, prev_level = _capture_json_logs()
    try:
        client = TestClient(api_module.app)
        resp = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn của ITC năm 2024?"},
            headers={"X-Request-ID": "req-rerank-degraded-01"},
        )
    finally:
        ns_logger.removeHandler(handler)
        ns_logger.setLevel(prev_level)

    assert resp.status_code == 200
    body = resp.json()
    assert body["has_sufficient_context"] is False
    assert body["guardrail_reason"] == "reranker_degraded"
    assert body["rerank_skipped"] is True
    assert llm_called is False

    logs = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert any(
        rec.get("error_category") == "reranker_degraded"
        and rec.get("request_id") == "req-rerank-degraded-01"
        for rec in logs
    )
    metrics_resp = TestClient(api_module.app).get("/metrics")
    assert 'rag_refusals_total{reason="reranker_degraded"} 1.0' in metrics_resp.text


def test_llm_cache_put_and_get_fail_open_on_os_error_and_corrupt_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMCacheStore fails open on disk write errors and corrupt JSON reads while recording cache_error."""
    cache_dir = tmp_path / "llm_cache"
    store = LLMCacheStore(cache_dir=cache_dir)
    metrics = RAGMetrics()

    # Corrupt cache entry read -> returns None, records cache_error
    cache_dir.mkdir(parents=True)
    corrupt_key = "a" * 64
    store.entry_path(corrupt_key).write_text("{corrupt-json", encoding="utf-8")

    with bind_active_metrics(metrics):
        assert store.get(corrupt_key) is None

    # Disk write OSError on put() -> returns None (fail-open), records cache_error
    monkeypatch.setattr(
        "src.generation.llm_cache.tempfile.mkstemp",
        lambda *a, **kw: (_ for _ in ()).throw(PermissionError("Read-only cache fs")),
    )
    with bind_active_metrics(metrics):
        written = store.put(
            cache_key="b" * 64,
            provider="gemini",
            model_name="gemini-2.5-flash",
            call_kind="generate",
            params={},
            prompt_sha256="c" * 64,
            response={"answer": "ok"},
        )
    assert written is None
    prom_text = metrics.render()[0].decode("utf-8")
    assert 'rag_errors_total{category="cache_error",component="cache"} 2.0' in prom_text


def test_audit_log_write_failure_fails_open_without_returning_500(
    isolated_api_state: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If rotating audit log fails with OSError, POST /query still returns 200 and records audit_log_error."""
    monkeypatch.setattr(
        api_module,
        "append_rotating_audit_log",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("Simulated disk full")),
    )

    stream, handler, ns_logger, prev_level = _capture_json_logs()
    try:
        client = TestClient(api_module.app)
        resp = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn của ITC tại 31/12/2024?"},
            headers={"X-Request-ID": "req-audit-failopen-01"},
        )
    finally:
        ns_logger.removeHandler(handler)
        ns_logger.setLevel(prev_level)

    assert resp.status_code == 200
    assert resp.json()["has_sufficient_context"] is True

    logs = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert any(
        rec.get("error_category") == "audit_log_error"
        and rec.get("component") == "audit_log"
        and rec.get("request_id") == "req-audit-failopen-01"
        for rec in logs
    )
    metrics_text = TestClient(api_module.app).get("/metrics").text
    assert 'rag_errors_total{category="audit_log_error",component="audit_log"} 1.0' in metrics_text


def test_http_error_categories_and_redis_fallback_observed_in_logs_and_metrics(
    isolated_api_state: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """401, 503, 504, 502, and Redis fail-open all emit error_category+request_id logs and rag_errors_total."""
    class _FailingRedis:
        def eval(self, *_a: Any, **_kw: Any) -> Any:
            raise ConnectionError("Redis unreachable")

    api_module.app.state.rag.rate_limiter = RedisRateLimiter(
        redis_url="redis://127.0.0.1:6379/0",
        max_requests=30,
        redis_client=_FailingRedis(),
    )
    api_module.app.state.rag.api_key = "valid_secret_key_for_test_123456"

    stream, handler, ns_logger, prev_level = _capture_json_logs()
    client = TestClient(api_module.app)
    valid_hdr = {"X-API-Key": "valid_secret_key_for_test_123456"}
    try:
        # 1) 401 auth_error
        r401 = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn ITC 2024?"},
            headers={"X-Request-ID": "req-err-401-0001"},
        )
        assert r401.status_code == 401

        # 2) Redis fail-open + 503 Qdrant unavailable
        monkeypatch.setattr(
            gen_module,
            "search",
            lambda *a, **kw: (_ for _ in ()).throw(VectorStoreUnavailableError("Qdrant down")),
        )
        r503 = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn ITC 2024?"},
            headers={**valid_hdr, "X-Request-ID": "req-err-503-0002"},
        )
        assert r503.status_code == 503

        # 3) 504 LLM timeout
        monkeypatch.setattr(gen_module, "search", lambda *a, **kw: _mock_search_results())
        monkeypatch.setattr(
            gen_module,
            "_call_gemini",
            lambda *a, **kw: (_ for _ in ()).throw(LLMTimeoutError("LLM timed out")),
        )
        r504 = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn ITC 2024?"},
            headers={**valid_hdr, "X-Request-ID": "req-err-504-0003"},
        )
        assert r504.status_code == 504

        # 4) 502 LLM upstream error
        monkeypatch.setattr(
            gen_module,
            "_call_gemini",
            lambda *a, **kw: (_ for _ in ()).throw(LLMUpstreamError("Gemini 503")),
        )
        r502 = client.post(
            "/query",
            json={"question": "Tài sản ngắn hạn ITC 2024?"},
            headers={**valid_hdr, "X-Request-ID": "req-err-502-0004"},
        )
        assert r502.status_code == 502
    finally:
        ns_logger.removeHandler(handler)
        ns_logger.setLevel(prev_level)

    logs = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert any(r.get("error_category") == "auth_error" and r.get("request_id") == "req-err-401-0001" for r in logs)
    assert any(r.get("error_category") == "vector_store_error" and r.get("request_id") == "req-err-503-0002" for r in logs)
    assert any(r.get("error_category") == "llm_timeout" and r.get("request_id") == "req-err-504-0003" for r in logs)
    assert any(r.get("error_category") == "llm_upstream_error" and r.get("request_id") == "req-err-502-0004" for r in logs)
    # Secret key must never appear anywhere in emitted logs
    assert "valid_secret_key_for_test_123456" not in stream.getvalue()

    metrics_text = client.get("/metrics").text
    assert 'rag_errors_total{category="auth_error",component="api"} 1.0' in metrics_text
    assert 'rag_errors_total{category="vector_store_error",component="qdrant"} 1.0' in metrics_text
    assert 'rag_errors_total{category="llm_timeout",component="llm"} 1.0' in metrics_text
    assert 'rag_errors_total{category="llm_upstream_error",component="llm"} 1.0' in metrics_text
    assert 'rag_errors_total{category="rate_limit",component="redis"}' in metrics_text
