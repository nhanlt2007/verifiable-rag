from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app as web
from src.api.security import SecurityConfigError, parse_cors_origins, validate_startup_security
from src.facts.build_facts import build_fact_store
from demo.rebuild import audit, TABLES, SCAN


@pytest.mark.parametrize("origin", ["*", "https://*.invalid", "null", "https://example.org/test"])
def test_reject_ambiguous_origins(origin):
    with pytest.raises(SecurityConfigError):
        parse_cors_origins(origin)


def test_mistyped_environment_is_not_development():
    with pytest.raises(SecurityConfigError):
        validate_startup_security(env_name="prodution")


def test_facts_without_network(tmp_path: Path, monkeypatch):
    import json

    db = tmp_path / "data" / "facts.db"
    db.parent.mkdir()
    build_fact_store(
        chunks_path=TABLES,
        scan_ocr_override=json.loads(SCAN.read_text()),
        db_path=db,
        mwg_q2_out_md=tmp_path / "repair.md",
    )
    audit(db)
    from src.facts import schema

    monkeypatch.setattr(schema, "DEFAULT_FACTS_DB_PATH", db)
    monkeypatch.setenv("LLM_PROVIDER", "facts")
    monkeypatch.setenv("RAG_ENV", "production")
    monkeypatch.setenv("RAG_API_KEY", "offline-test-key-for-fixture")
    monkeypatch.setenv("RAG_API_LOG_PATH", str(tmp_path / "events.jsonl"))
    monkeypatch.setattr(web, "_load_dotenv_if_available", lambda: None)
    monkeypatch.setattr(web, "_get_embedding_model", lambda *args: pytest.fail("unexpected embedding"))
    monkeypatch.setattr(web, "get_reranker", lambda *args: pytest.fail("unexpected reranking"))
    monkeypatch.setattr(web, "resolve_metrics_token", lambda: None)
    with TestClient(web.app) as client:
        assert client.get("/health").json()["components"]["facts"] == "1496"
        assert client.get("/metrics").status_code == 404
        payload = {"question": "Tài sản ngắn hạn của Domenal (DMN) tại ngày 31/12/2024 là bao nhiêu?"}
        assert client.post("/query", json=payload).status_code == 401
        client.headers["X-API-Key"] = "offline-test-key-for-fixture"
        assert client.post("/query", json=payload, headers={"Origin": "https://example.invalid"}).status_code == 403
        assert client.post("/query", content="text").status_code == 415
        assert client.post("/query", json={"question": "x" * 17000}).status_code == 413
        answer = client.post("/query", json=payload).json()
        assert answer["answer_mode"] == "fact_store"
        assert "318.266.412.492" in answer["answer"]
        assert answer["telemetry"]["total_tokens"] == 0
        assert answer["citations"]
        other = client.post("/query", json={"question": "Báo cáo quý 3 năm 2050 có bao nhiêu trang?"}).json()
        assert not other["has_sufficient_context"]
