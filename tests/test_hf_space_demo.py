"""Offline tests for Phase E4 Hugging Face Space packaging and precomputed demo examples."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.facts.schema import FactRecord, FileStatusRecord
from src.facts.store import FactStore

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_DIR = REPO_ROOT / "deploy" / "hf_space"
EXAMPLES_PATH = REPO_ROOT / "demo" / "examples.json"


def _load_hf_app_module():
    spec = importlib.util.spec_from_file_location("hf_space_demo_app", HF_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hf_space_demo_app"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_precomputed_examples_json_valid_and_labeled():
    assert EXAMPLES_PATH.exists(), "demo/examples.json phải tồn tại"
    data = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    assert data["label"] == "kết quả tính sẵn"
    examples = data["examples"]
    assert 8 <= len(examples) <= 10

    actions = {ex["action"] for ex in examples}
    assert "answer" in actions and "refuse" in actions

    for ex in examples:
        assert ex["label"] == "kết quả tính sẵn"
        assert ex["llm_used"] is False
        assert ex["answer_mode"] == "fact_store"
        assert str(ex["answer"]).strip()
        if ex["action"] == "answer":
            assert ex["has_sufficient_context"] is True
            assert len(ex["citations"]) >= 1
        else:
            assert ex["has_sufficient_context"] is False


def test_hf_space_packaging_files_and_no_ocrmac():
    req_text = (HF_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "ocrmac" not in req_text
    assert "docling" not in req_text
    assert "fastapi" in req_text

    readme_text = (HF_DIR / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    assert "sdk: docker" in readme_text
    assert "app_port: 7860" in readme_text

    dockerfile_text = (HF_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 7860" in dockerfile_text
    assert "USER user" in dockerfile_text
    assert "demo/examples.json" in dockerfile_text


def test_hf_space_app_precomputed_and_llm_disabled_message(monkeypatch, tmp_path: Path):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    mod = _load_hf_app_module()
    monkeypatch.setattr(mod, "DEFAULT_FACTS_DB_PATH", tmp_path / "missing_facts.db")
    monkeypatch.setattr(mod, "DEFAULT_QDRANT_PATH", tmp_path / "missing_qdrant")

    client = TestClient(mod.app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "kết quả tính sẵn" in r_root.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["llm_enabled"] is False
    assert h["llm_status"] == "LLM chưa bật"
    assert 8 <= h["precomputed_examples"] <= 10

    r_ex = client.get("/api/examples")
    assert r_ex.status_code == 200
    first_q = r_ex.json()["examples"][0]["question"]

    # Matching precomputed question works without facts.db or LLM key
    r_pre = client.post("/api/query", json={"question": first_q})
    assert r_pre.status_code == 200
    d_pre = r_pre.json()
    assert d_pre["mode"] == "precomputed"
    assert d_pre["label"] == "kết quả tính sẵn"
    assert d_pre["has_sufficient_context"] is True

    # Qualitative/RAG question with no LLM API key returns explicit "LLM chưa bật"
    r_rag = client.post(
        "/api/query",
        json={"question": "Chính sách khấu hao tài sản cố định của MWG trong thuyết minh là gì?"},
    )
    assert r_rag.status_code == 200
    d_rag = r_rag.json()
    assert d_rag["mode"] == "live_llm_disabled"
    assert d_rag["llm_enabled"] is False
    assert d_rag["llm_status"] == "LLM chưa bật"
    assert d_rag["guardrail_reason"] == "llm_disabled"
    assert "LLM chưa bật" in d_rag["answer"]
    assert d_rag["has_sufficient_context"] is False


def test_hf_space_app_live_fact_store_on_tmp_db(monkeypatch, tmp_path: Path):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    db_path = tmp_path / "facts.db"
    with FactStore(db_path) as store:
        store.upsert_file_statuses(
            [
                FileStatusRecord(
                    source_file="DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf",
                    company="Công ty Cổ phần Domenal (DMN)",
                    is_scan_ocr=True,
                    data_rows=10,
                    parsed_rows=10,
                    parse_rate=100.0,
                    total_facts=1,
                    facts_with_period_end=1,
                    period_end_rate=100.0,
                    identity_total=2,
                    identity_passed=2,
                    identity_pass_rate=100.0,
                    fact_store_enabled=True,
                )
            ]
        )
        store.insert_facts(
            [
                FactRecord(
                    company="Công ty Cổ phần Domenal (DMN)",
                    period_type="annual",
                    period_end="2024-12-31",
                    statement="B01",
                    line_code="270",
                    label_raw="TỔNG CỘNG TÀI SẢN",
                    label_norm="tong cong tai san",
                    value_vnd=578_048_648_348,
                    column_role="current",
                    unit_raw="VND",
                    source_file="DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf",
                    page=10,
                    chunk_id="dmn_p10_c1",
                    raw_line="| TỔNG CỘNG TÀI SẢN | 270 | | 578.048.648.348 | 495.581.531.682 |",
                )
            ]
        )

    mod = _load_hf_app_module()
    monkeypatch.setattr(mod, "DEFAULT_FACTS_DB_PATH", db_path)
    monkeypatch.setattr(mod, "DEFAULT_QDRANT_PATH", tmp_path / "missing_qdrant")

    client = TestClient(mod.app)
    r = client.post(
        "/api/query",
        json={"question": "Tổng cộng tài sản của Domenal (DMN) tại ngày 31/12/2024 là bao nhiêu?"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["mode"] == "live_fact_store"
    assert d["answer_mode"] == "fact_store"
    assert d["has_sufficient_context"] is True
    assert "578.048.648.348" in d["answer"]
