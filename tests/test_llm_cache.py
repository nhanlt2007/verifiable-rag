"""Offline tests for Gemini LLM record/replay cache (data/llm_cache/, RAG_LLM_REPLAY=1)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

import src.generation.answer_generator as gen_module
from src.generation.llm_cache import (
    LLMCacheStore,
    LLMReplayMissError,
    compute_llm_cache_key,
    get_last_llm_replay_meta,
    reset_last_llm_replay_meta,
)
from src.generation.llm_clients import (
    _SYSTEM_PROMPT,
    _call_gemini,
    _format_user_prompt,
    _resolve_provider_and_model,
)
from src.generation.schemas import GuardrailConfig, _LLMGroundedPayload

_SAMPLE_CHUNK_TEXT = """
## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT
Tại ngày 31 tháng 12 năm 2024
Đơn vị tính: triệu VND
| Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- |
| Nợ dài hạn | 1.326.890 | 1.100.000 |
""".strip()


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch, call_counter: dict[str, int], answer: str) -> None:
    """Install an in-memory stub google.genai module so tests never hit the network."""
    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_errors = types.ModuleType("google.genai.errors")
    fake_types = types.ModuleType("google.genai.types")

    class _FakeAPIError(Exception):
        def __init__(self, message: str = "api error", code: int = 500) -> None:
            super().__init__(message)
            self.code = code

    class _FakeHttpOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeGenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            call_counter["calls"] += 1
            return types.SimpleNamespace(
                parsed=_LLMGroundedPayload(has_sufficient_context=True, answer=answer),
                text=None,
            )

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.api_key = kwargs.get("api_key")
            self.models = _FakeModels()

    fake_errors.APIError = _FakeAPIError  # type: ignore[attr-defined]
    fake_types.HttpOptions = _FakeHttpOptions  # type: ignore[attr-defined]
    fake_types.GenerateContentConfig = _FakeGenerateContentConfig  # type: ignore[attr-defined]
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_genai.errors = fake_errors  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.errors", fake_errors)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)


def test_gemini_record_then_replay_exact_key_hit_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "llm_cache"
    monkeypatch.setenv("RAG_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RAG_LLM_RECORD", "true")
    monkeypatch.setenv("RAG_LLM_REPLAY", "0")
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-api-key-must-never-be-saved")

    counter = {"calls": 0}
    expected_answer = "Nợ dài hạn tại 31/12/2024 là 1.326.890 triệu VND [bctc-ifrs.pdf | bctc-ifrs_chunk_0001]."
    _install_fake_genai(monkeypatch, counter, expected_answer)

    query = "Nợ dài hạn của Vinamilk tại ngày 31/12/2024 là bao nhiêu?"
    context = "<CONTEXT>\n" + _SAMPLE_CHUNK_TEXT + "\n</CONTEXT>"

    # 1. Live call records entry to cache_dir without leaking API key
    reset_last_llm_replay_meta()
    live_res = _call_gemini(query, context, model_name="gemini-2.5-flash")
    assert live_res.has_sufficient_context is True
    assert live_res.answer == expected_answer
    assert counter["calls"] == 1
    status, key = get_last_llm_replay_meta()
    assert status == "live"
    assert key is not None

    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    raw_text = cache_files[0].read_text(encoding="utf-8")
    assert "test-secret-api-key-must-never-be-saved" not in raw_text
    stored = json.loads(raw_text)
    assert stored["cache_key"] == key
    assert stored["model"] == "gemini-2.5-flash"

    # 2. Strict replay mode (RAG_LLM_REPLAY=1) hits cache with ZERO network calls & no API key
    monkeypatch.setenv("RAG_LLM_REPLAY", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    provider, model = _resolve_provider_and_model(explicit_provider="gemini", require_llm=True)
    assert provider == "gemini"
    assert model is not None

    reset_last_llm_replay_meta()
    replayed = _call_gemini(query, context, model_name="gemini-2.5-flash")
    assert replayed.answer == expected_answer
    assert counter["calls"] == 1  # still 1 -> zero new network calls
    r_status, r_key = get_last_llm_replay_meta()
    assert r_status == "replayed"
    assert r_key == key


def test_gemini_replay_miss_returns_needs_live_without_network_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "llm_cache"
    monkeypatch.setenv("RAG_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RAG_LLM_REPLAY", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    counter = {"calls": 0}
    _install_fake_genai(monkeypatch, counter, "should never be called")

    # 1. Direct client raises LLMReplayMissError with status == "needs_live"
    with pytest.raises(LLMReplayMissError) as exc_info:
        _call_gemini(
            "Tổng tài sản của FPT IS năm 2024 là bao nhiêu?",
            "<CONTEXT>empty</CONTEXT>",
            model_name="gemini-2.5-flash",
        )
    assert exc_info.value.status == "needs_live"
    assert counter["calls"] == 0

    # 2. RAGAnswerGenerator surfaces clean GeneratedAnswer with guardrail_reason == "needs_live"
    def _fake_search(**_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": "bctc-ifrs_chunk_0001",
                "source_file": "bctc-ifrs.pdf",
                "page": 1,
                "score": 0.95,
                "rrf_score": 0.032,
                "rerank_score": 0.95,
                "report_period_type": "annual",
                "report_quarter": None,
                "report_year": 2024,
                "doc_tags": ["vinamilk", "ifrs"],
                "merged_chunk_ids": ["bctc-ifrs_chunk_0001"],
                "scope_mismatch": False,
                "scope_mismatch_reason": None,
                "text": _SAMPLE_CHUNK_TEXT,
            }
        ]

    monkeypatch.setattr(gen_module, "search", _fake_search)
    gen = gen_module.RAGAnswerGenerator(
        guardrail_config=GuardrailConfig(min_rerank_score=0.50),
        provider="gemini",
        llm_model="gemini-2.5-flash",
        require_llm=True,
    )
    ans = gen.generate("Nợ dài hạn của Vinamilk tại ngày 31/12/2024 là bao nhiêu?")
    assert ans.has_sufficient_context is False
    assert ans.guardrail_reason == "needs_live"
    assert ans.llm_replay_status == "needs_live"
    assert ans.llm_cache_key is not None
    assert counter["calls"] == 0


def test_gemini_replay_invalidates_on_prompt_or_model_or_param_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "llm_cache"
    monkeypatch.setenv("RAG_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RAG_LLM_REPLAY", "1")

    counter = {"calls": 0}
    _install_fake_genai(monkeypatch, counter, "should never be called")

    query = "Nợ dài hạn của Vinamilk tại 31/12/2024 là bao nhiêu?"
    context = "<CONTEXT>\n" + _SAMPLE_CHUNK_TEXT + "\n</CONTEXT>"
    params = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": _LLMGroundedPayload.model_json_schema(),
    }
    key_orig = compute_llm_cache_key(
        provider="gemini",
        model_name="gemini-2.5-flash",
        system_instruction=_SYSTEM_PROMPT,
        user_prompt=_format_user_prompt(query, context),
        params=params,
    )
    key_changed_query = compute_llm_cache_key(
        provider="gemini",
        model_name="gemini-2.5-flash",
        system_instruction=_SYSTEM_PROMPT,
        user_prompt=_format_user_prompt(query + " (chi tiết)", context),
        params=params,
    )
    key_changed_context = compute_llm_cache_key(
        provider="gemini",
        model_name="gemini-2.5-flash",
        system_instruction=_SYSTEM_PROMPT,
        user_prompt=_format_user_prompt(query, context + "\n<!-- extra -->"),
        params=params,
    )
    key_changed_model = compute_llm_cache_key(
        provider="gemini",
        model_name="gemini-2.5-pro",
        system_instruction=_SYSTEM_PROMPT,
        user_prompt=_format_user_prompt(query, context),
        params=params,
    )
    key_changed_param = compute_llm_cache_key(
        provider="gemini",
        model_name="gemini-2.5-flash",
        system_instruction=_SYSTEM_PROMPT,
        user_prompt=_format_user_prompt(query, context),
        params={**params, "temperature": 0.2},
    )

    assert len({key_orig, key_changed_query, key_changed_context, key_changed_model, key_changed_param}) == 5

    # Seed ONLY key_orig in cache
    LLMCacheStore(cache_dir).put(
        cache_key=key_orig,
        provider="gemini",
        model_name="gemini-2.5-flash",
        call_kind="generate",
        params=params,
        prompt_sha256="abc",
        response={"has_sufficient_context": True, "answer": "Cached answer"},
    )

    # Exact prompt hits cache
    hit = _call_gemini(query, context, model_name="gemini-2.5-flash")
    assert hit.answer == "Cached answer"
    assert counter["calls"] == 0

    # Changing even a single character in prompt or context triggers needs_live (no network call)
    with pytest.raises(LLMReplayMissError) as exc_q:
        _call_gemini(query + " ", context, model_name="gemini-2.5-flash")
    assert exc_q.value.status == "needs_live"

    with pytest.raises(LLMReplayMissError) as exc_c:
        _call_gemini(query, context + "\n ", model_name="gemini-2.5-flash")
    assert exc_c.value.status == "needs_live"

    with pytest.raises(LLMReplayMissError) as exc_m:
        _call_gemini(query, context, model_name="gemini-2.5-pro")
    assert exc_m.value.status == "needs_live"
    assert counter["calls"] == 0


def test_gemini_hybrid_replay_reuses_cache_and_calls_live_only_on_miss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "llm_cache"
    monkeypatch.setenv("RAG_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("RAG_LLM_RECORD", "true")
    monkeypatch.setenv("RAG_LLM_REPLAY", "fallback")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")

    counter = {"calls": 0}
    _install_fake_genai(monkeypatch, counter, "Live response recorded")

    # First call misses cache -> calls live once and records
    res1 = _call_gemini("Câu hỏi 1", "<CONTEXT>ctx</CONTEXT>", model_name="gemini-2.5-flash")
    assert res1.answer == "Live response recorded"
    assert counter["calls"] == 1
    assert get_last_llm_replay_meta()[0] == "live"

    # Second identical call hits cache -> 0 additional live calls
    res2 = _call_gemini("Câu hỏi 1", "<CONTEXT>ctx</CONTEXT>", model_name="gemini-2.5-flash")
    assert res2.answer == "Live response recorded"
    assert counter["calls"] == 1
    assert get_last_llm_replay_meta()[0] == "replayed"
