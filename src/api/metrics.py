"""Prometheus metrics & non-intrusive per-stage timing collection for Verifiable RAG.

Metrics exposed on ``GET /metrics`` (``text/plain; version=0.0.4; charset=utf-8``):
- ``rag_requests_total{endpoint,status,outcome}`` (Counter)
- ``rag_refusals_total{reason}`` (Counter)
- ``rag_stage_duration_seconds{stage}`` (Histogram; stage in retrieval/rerank/llm/verify/total)

All label values are strictly bounded to finite vocabularies to prevent high-cardinality
explosion. Each ``RAGMetrics`` instance owns an isolated ``CollectorRegistry`` by default
so unit tests run cleanly without colliding on the process-global Prometheus registry.
"""

from __future__ import annotations

import contextvars
import os
import secrets
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

ALLOWED_ENDPOINTS = frozenset(
    {"/", "/health", "/query", "/metrics", "/static", "/docs", "/redoc", "/openapi.json", "/other"}
)
ALLOWED_STATUS_CLASSES = frozenset({"2xx", "3xx", "4xx", "5xx", "other"})
ALLOWED_OUTCOMES = frozenset(
    {
        "ok",
        "verified",
        "refused",
        "unauthorized",
        "rate_limited",
        "validation_error",
        "upstream_error",
        "unavailable",
        "timeout",
        "error",
    }
)
ALLOWED_REFUSAL_REASONS = frozenset(
    {
        "scope_or_period_mismatch",
        "low_rerank_score",
        "reranker_degraded",
        "llm_or_fallback_refused",
        "missing_or_invalid_citations",
        "unverified_numbers",
        "misattributed_numbers",
        "no_candidates",
        "empty_query",
        "needs_live",
        "other",
    }
)
ALLOWED_ERROR_CATEGORIES = frozenset(
    {
        "auth_error",
        "rate_limit",
        "validation_error",
        "vector_store_error",
        "reranker_degraded",
        "llm_timeout",
        "llm_upstream_error",
        "cache_error",
        "audit_log_error",
        "internal_error",
        "other",
    }
)
ALLOWED_ERROR_COMPONENTS = frozenset(
    {"api", "qdrant", "reranker", "llm", "cache", "redis", "audit_log", "other"}
)
ALLOWED_STAGES = frozenset({"retrieval", "rerank", "llm", "verify", "total"})

_STAGE_DURATION_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    20.0,
    30.0,
    60.0,
)


class StageTimingCollector:
    """Per-request accumulator of pipeline stage durations in seconds."""

    def __init__(self) -> None:
        self._durations_sec: dict[str, float] = {}

    def add(self, stage: str, duration_seconds: float) -> None:
        if stage not in ALLOWED_STAGES:
            return
        clamped = max(0.0, float(duration_seconds))
        self._durations_sec[stage] = self._durations_sec.get(stage, 0.0) + clamped

    def set(self, stage: str, duration_seconds: float) -> None:
        if stage not in ALLOWED_STAGES:
            return
        self._durations_sec[stage] = max(0.0, float(duration_seconds))

    def get(self, stage: str) -> float:
        return self._durations_sec.get(stage, 0.0)

    def as_seconds_dict(self) -> dict[str, float]:
        return dict(self._durations_sec)

    def as_ms_dict(self) -> dict[str, float]:
        return {stage: round(sec * 1000.0, 2) for stage, sec in self._durations_sec.items()}


_STAGE_TIMINGS_CTX: contextvars.ContextVar[StageTimingCollector | None] = contextvars.ContextVar(
    "verifiable_rag_stage_timings",
    default=None,
)
_ACTIVE_METRICS_CTX: contextvars.ContextVar[RAGMetrics | None] = contextvars.ContextVar(
    "verifiable_rag_active_metrics",
    default=None,
)


@contextmanager
def bind_active_metrics(metrics: RAGMetrics | None) -> Iterator[None]:
    """Bind a ``RAGMetrics`` instance to the active request context for downstream error recording."""
    token = _ACTIVE_METRICS_CTX.set(metrics)
    try:
        yield
    finally:
        _ACTIVE_METRICS_CTX.reset(token)


def record_runtime_error(category: str, component: str = "other") -> None:
    """Increment ``rag_errors_total`` on the active request's metrics registry, if bound."""
    metrics = _ACTIVE_METRICS_CTX.get()
    if metrics is not None:
        metrics.observe_error(category, component)


@contextmanager
def capture_stage_timings() -> Iterator[StageTimingCollector]:
    """Activate a fresh per-request ``StageTimingCollector`` in the current context."""
    collector = StageTimingCollector()
    token = _STAGE_TIMINGS_CTX.set(collector)
    try:
        yield collector
    finally:
        _STAGE_TIMINGS_CTX.reset(token)


def add_stage_duration(stage: str, duration_seconds: float) -> None:
    """Add ``duration_seconds`` to ``stage`` on the active collector, if any."""
    collector = _STAGE_TIMINGS_CTX.get()
    if collector is not None:
        collector.add(stage, duration_seconds)


def get_active_stage_duration(stage: str) -> float:
    """Read current accumulated duration (seconds) for ``stage`` on the active collector."""
    collector = _STAGE_TIMINGS_CTX.get()
    return collector.get(stage) if collector is not None else 0.0


def status_code_class(status_code: int) -> str:
    """Collapse HTTP status code into bounded class label (2xx/3xx/4xx/5xx/other)."""
    if 200 <= status_code < 300:
        return "2xx"
    if 300 <= status_code < 400:
        return "3xx"
    if 400 <= status_code < 500:
        return "4xx"
    if 500 <= status_code < 600:
        return "5xx"
    return "other"


def resolve_metrics_token(explicit: str | None = None) -> str | None:
    """Resolve optional ``RAG_METRICS_TOKEN`` from explicit arg or environment."""
    raw = explicit if explicit is not None else os.getenv("RAG_METRICS_TOKEN")
    cleaned = (raw or "").strip()
    return cleaned or None


def verify_metrics_token(
    authorization_header: str | None,
    x_metrics_token: str | None,
    expected_token: str | None,
) -> bool:
    """Validate optional ``RAG_METRICS_TOKEN`` via constant-time comparison."""
    if not expected_token:
        return True
    candidate: str | None = None
    if x_metrics_token and x_metrics_token.strip():
        candidate = x_metrics_token.strip()
    elif authorization_header:
        parts = authorization_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            candidate = parts[1].strip()
    if not candidate:
        return False
    return secrets.compare_digest(candidate.encode("utf-8"), expected_token.encode("utf-8"))


class RAGMetrics:
    """Prometheus metric registry wrapper with strictly bounded label cardinalities."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        self.requests_total = Counter(
            "rag_requests_total",
            "Total HTTP requests served by Verifiable RAG API.",
            labelnames=("endpoint", "status", "outcome"),
            registry=self.registry,
        )
        self.refusals_total = Counter(
            "rag_refusals_total",
            "Total RAG guardrail refusals grouped by guardrail reason.",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.stage_duration_seconds = Histogram(
            "rag_stage_duration_seconds",
            "Execution latency in seconds per Verifiable RAG pipeline stage.",
            labelnames=("stage",),
            buckets=_STAGE_DURATION_BUCKETS,
            registry=self.registry,
        )
        self.errors_total = Counter(
            "rag_errors_total",
            "Total runtime and dependency errors grouped by bounded category and component.",
            labelnames=("category", "component"),
            registry=self.registry,
        )

    def observe_error(self, category: str, component: str = "other") -> None:
        safe_category = category if category in ALLOWED_ERROR_CATEGORIES else "other"
        safe_component = component if component in ALLOWED_ERROR_COMPONENTS else "other"
        self.errors_total.labels(category=safe_category, component=safe_component).inc()

    def observe_request(self, endpoint: str, status_code: int, outcome: str) -> None:
        safe_endpoint = endpoint if endpoint in ALLOWED_ENDPOINTS else "/other"
        safe_status = status_code_class(status_code)
        safe_outcome = outcome if outcome in ALLOWED_OUTCOMES else "error"
        self.requests_total.labels(
            endpoint=safe_endpoint,
            status=safe_status,
            outcome=safe_outcome,
        ).inc()

    def observe_refusal(self, reason: str | None) -> None:
        safe_reason = reason if (reason and reason in ALLOWED_REFUSAL_REASONS) else "other"
        self.refusals_total.labels(reason=safe_reason).inc()

    def observe_stage(self, stage: str, duration_seconds: float) -> None:
        if stage not in ALLOWED_STAGES:
            return
        self.stage_duration_seconds.labels(stage=stage).observe(max(0.0, float(duration_seconds)))

    def observe_stage_timings_ms(self, timings_ms: Mapping[str, float]) -> None:
        for stage, ms in timings_ms.items():
            if stage in ALLOWED_STAGES:
                self.observe_stage(stage, float(ms) / 1000.0)

    def render(self) -> tuple[bytes, str]:
        """Serialize registry in Prometheus text exposition format (version 0.0.4)."""
        return generate_latest(self.registry), PROMETHEUS_CONTENT_TYPE
