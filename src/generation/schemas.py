"""Pydantic schemas, guardrail configuration, and defaults for Verifiable RAG generation."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from pydantic import BaseModel, Field

DEFAULT_MIN_RERANK_SCORE = 0.50
DEFAULT_MIN_CONTEXT_SCORE = 0.10
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

INSUFFICIENT_CONTEXT_MESSAGE = (
    "Không đủ dữ liệu trong các tài liệu báo cáo tài chính hiện có để trả lời câu hỏi này "
    "một cách chính xác. Hệ thống từ chối suy đoán hoặc bịa đặt số liệu."
)

logger = logging.getLogger("verifiable_rag.generation")


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        pass


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Biến môi trường %s='%s' không hợp lệ; dùng mặc định %.4f.", name, raw, default)
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class GuardrailConfig(BaseModel):
    """Explicit, empirically tunable guardrail configuration."""

    min_rerank_score: float = Field(
        default=DEFAULT_MIN_RERANK_SCORE,
        ge=0.0,
        le=1.0,
        description="Minimum top Cross-Encoder Sigmoid score [0, 1] required to attempt generation.",
    )
    min_context_score: float = Field(
        default=DEFAULT_MIN_CONTEXT_SCORE,
        ge=0.0,
        le=1.0,
        description="Minimum Cross-Encoder score for secondary context chunks passed to the LLM.",
    )
    strict_scope_match: bool = Field(
        default=True,
        description="Refuse when requested entity/standard or reporting period does not exist in indexed PDFs.",
    )
    strict_number_verification: bool = Field(
        default=True,
        description="Refuse answer if verify_numbers() finds unverified or misattributed figures.",
    )
    enable_llm_metric_check: bool = Field(
        default=False,
        description="Run an additional LLM cross-check on metric-number bindings when using a real LLM.",
    )
    filter_entity: bool = Field(
        default=True,
        description="Isolate retrieval to matching company/standard source files.",
    )
    filter_period: bool = Field(
        default=True,
        description="Filter/prioritize matching reporting periods (annual vs quarterly).",
    )

    @classmethod
    def from_env(cls) -> GuardrailConfig:
        """Build GuardrailConfig reading optional overrides from environment variables."""
        _load_dotenv_if_available()
        return cls(
            min_rerank_score=_env_float("RAG_MIN_RERANK_SCORE", DEFAULT_MIN_RERANK_SCORE),
            min_context_score=_env_float("RAG_MIN_CONTEXT_SCORE", DEFAULT_MIN_CONTEXT_SCORE),
            strict_scope_match=_env_bool("RAG_STRICT_SCOPE_MATCH", True),
            strict_number_verification=_env_bool("RAG_STRICT_NUMBER_VERIFICATION", True),
            enable_llm_metric_check=_env_bool("RAG_LLM_METRIC_CHECK", False),
            filter_entity=_env_bool("RAG_FILTER_ENTITY", True),
            filter_period=_env_bool("RAG_FILTER_PERIOD", True),
        )


class NumberMatchDetail(BaseModel):
    """Per-number verification status distinguishing exact vs derived matches."""

    value: str
    match_type: Literal["exact", "derived", "unverified", "misattributed"]
    detail: str | None = None


class NumberVerificationResult(BaseModel):
    """Outcome of verifying numeric existence, derived math, and table-row metric binding."""

    ok: bool
    verified_numbers: list[str] = Field(default_factory=list)
    exact_numbers: list[str] = Field(default_factory=list)
    derived_numbers: list[str] = Field(default_factory=list)
    unverified_numbers: list[str] = Field(default_factory=list)
    misattributed_numbers: list[str] = Field(default_factory=list)
    details: list[NumberMatchDetail] = Field(default_factory=list)


class Citation(BaseModel):
    """Verified citation referencing a specific reranked chunk."""

    source_file: str
    page: int = 1
    chunk_id: str
    rerank_score: float


class RetrievedChunk(BaseModel):
    """Candidate chunk after hybrid retrieval and Cross-Encoder reranking."""

    chunk_id: str
    source_file: str
    page: int = 1
    rrf_score: float
    rerank_score: float
    report_period_type: str = "unknown"
    report_year: int | None = None
    text: str


class GeneratedAnswer(BaseModel):
    """Structured RAG response with guardrails, number verification, and verifiable citations."""

    query: str
    answer: str
    has_sufficient_context: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    provider: str = "mock"
    llm_model: str | None = None
    number_verification: NumberVerificationResult | None = None
    guardrail_reason: str | None = None
    rerank_skipped: bool = False
    latency_ms: float = 0.0
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    llm_replay_status: Literal["live", "replayed", "needs_live"] | None = None
    llm_cache_key: str | None = None
    answer_mode: Literal["fact_store", "rag"] = "rag"
    fact_provenance: dict[str, Any] | None = None


class _LLMGroundedPayload(BaseModel):
    """Internal schema enforced on LLM structured JSON responses."""

    has_sufficient_context: bool = Field(
        description="True chỉ khi ngữ cảnh có đủ bằng chứng trực tiếp để trả lời câu hỏi."
    )
    answer: str = Field(
        description="Câu trả lời bằng tiếng Việt kèm trích dẫn [source_file | chunk_id] cho mọi số liệu/nhận định."
    )


class _LLMVerificationPayload(BaseModel):
    """Internal schema for optional LLM metric-number binding verification."""

    ok: bool
    issues: list[str] = Field(default_factory=list)
