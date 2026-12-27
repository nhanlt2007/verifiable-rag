"""FastAPI production service for Verifiable RAG Financial QA.

Exposes:
- ``GET /health``: service health, Qdrant indexed chunk count, and active model names.
- ``POST /query``: executes the existing hybrid retrieval + reranking + grounded LLM
  generation + multi-layer guardrail pipeline without altering core RAG logic, records
  real LLM token usage & estimated USD cost, and appends structured JSONL telemetry to
  ``logs/api_calls.jsonl``.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.api.logging_config import (
    append_rotating_audit_log,
    classify_http_outcome,
    close_audit_log_handlers,
    configure_app_logging,
    extract_route_template,
    hash_question,
    log_structured_error,
    reset_request_id,
    set_request_id,
    should_log_raw_queries,
)
from src.api.metrics import (
    RAGMetrics,
    bind_active_metrics,
    record_runtime_error,
    resolve_metrics_token,
    verify_metrics_token,
)
from src.api.security import (
    APP_CONTENT_SECURITY_POLICY,
    DEFAULT_APP_ENV,
    DEFAULT_RATE_LIMIT_RPM,
    SECURITY_HEADERS,
    RateLimiter,
    create_rate_limiter,
    parse_cors_origins,
    sanitize_request_id,
    validate_startup_security,
    verify_api_key,
)

from src.generation.answer_generator import (
    DEFAULT_GEMINI_MODEL,
    GuardrailConfig,
    RAGAnswerGenerator,
    _load_dotenv_if_available,
    _resolve_provider_and_model,
)
from src.generation.llm_clients import LLMTimeoutError, LLMUpstreamError
from src.ingestion.incremental_ingest import read_corpus_signature_safe
from src.retrieval.hybrid_search import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    VectorStoreUnavailableError,
    _get_embedding_model,
    _load_index_meta,
    _open_qdrant,
    get_qdrant_server_config,
    get_reranker,
)

logger = logging.getLogger("verifiable_rag.api")

DEFAULT_LOG_PATH = Path(os.getenv("RAG_API_LOG_PATH", "logs/api_calls.jsonl"))
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX_PATH = STATIC_DIR / "index.html"
MAX_QUESTION_LENGTH = 1000
_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})

# Official ai.google.dev paid-tier pricing (USD per 1,000,000 tokens).
# Output price for Gemini 2.5 Flash covers both candidate and thinking tokens.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.30, 2.50)

# Protects embedded local Qdrant storage, BM25 cache, and local embedding/reranker execution.
# Intentionally NOT held during network LLM calls so /query LLM waits run concurrently and
# GET /health remains responsive.
_QDRANT_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()
_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_QDRANT_COUNT_CACHE: dict[tuple[str, str], tuple[tuple[tuple[int, int] | None, ...], int]] = {}


@dataclass
class _TokenUsageAccumulator:
    """Per-request token usage accumulator captured directly from Gemini SDK responses."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add_usage_metadata(self, usage: Any) -> None:
        if usage is None:
            return
        prompt = int(getattr(usage, "prompt_token_count", None) or 0)
        candidates = int(getattr(usage, "candidates_token_count", None) or 0)
        thoughts = int(getattr(usage, "thoughts_token_count", None) or 0)
        completion = candidates + thoughts
        total = int(getattr(usage, "total_token_count", None) or (prompt + completion))
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total


_ACTIVE_USAGE_ACC: contextvars.ContextVar[_TokenUsageAccumulator | None] = contextvars.ContextVar(
    "verifiable_rag_active_usage_acc",
    default=None,
)


def _install_genai_usage_hook() -> None:
    """Attach a non-intrusive response usage observer on ``google-genai`` SDK calls."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    with _HOOK_LOCK:
        if _HOOK_INSTALLED:
            return
        try:
            from google.genai.models import Models
        except ImportError:
            return

        original_generate_content = Models.generate_content

        @functools.wraps(original_generate_content)
        def _observed_generate_content(self: Any, *args: Any, **kwargs: Any) -> Any:
            response = original_generate_content(self, *args, **kwargs)
            acc = _ACTIVE_USAGE_ACC.get()
            if acc is not None:
                acc.add_usage_metadata(getattr(response, "usage_metadata", None))
            return response

        Models.generate_content = _observed_generate_content  # type: ignore[method-assign]
        _HOOK_INSTALLED = True


@contextmanager
def _capture_token_usage() -> Iterator[_TokenUsageAccumulator]:
    """Capture real LLM token usage emitted during the enclosed request."""
    acc = _TokenUsageAccumulator()
    token = _ACTIVE_USAGE_ACC.set(acc)
    try:
        yield acc
    finally:
        _ACTIVE_USAGE_ACC.reset(token)


def estimate_cost_usd(
    model_name: str | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute estimated API cost in USD using official Gemini 2.5 Flash token rates."""
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return 0.0
    key = (model_name or DEFAULT_GEMINI_MODEL).lower()
    input_rate, output_rate = _DEFAULT_PRICING_PER_1M
    for prefix, rates in _MODEL_PRICING_PER_1M.items():
        if key.startswith(prefix):
            input_rate, output_rate = rates
            break
    cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000.0
    return round(cost, 8)


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``."""

    status: str
    environment: str = DEFAULT_APP_ENV
    qdrant_mode: str = "local"
    qdrant_collection: str
    total_chunks: int
    embedding_model: str
    reranker_model: str
    llm_provider: str
    llm_model: str | None
    rate_limit_backend: str = "memory"
    corpus_signature: str | None = None
    components: dict[str, str] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    """Request payload for ``POST /query``."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="Câu hỏi tài chính cần tra cứu (tối đa 1.000 ký tự).",
    )
    min_rerank_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Ngưỡng điểm Cross-Encoder tối thiểu (0.0 – 1.0) để cho phép sinh câu trả lời.",
    )

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        # Strip NUL/control characters (except newline/tab) and reject whitespace-only input
        sanitized = "".join(
            ch for ch in value if ch in {"\n", "\t"} or ord(ch) >= 32
        ).strip()
        if not sanitized:
            raise ValueError("Câu hỏi không được để trống.")
        return sanitized


class CitationOut(BaseModel):
    """Verified source citation item."""

    source_file: str
    page: int
    chunk_id: str
    rerank_score: float
    text: str | None = None


class VerifiedNumbersOut(BaseModel):
    """Structured summary of exact & derived figures verified against source chunks."""

    ok: bool | None = None
    exact: list[str] = Field(default_factory=list)
    derived: list[str] = Field(default_factory=list)
    unverified: list[str] = Field(default_factory=list)
    misattributed: list[str] = Field(default_factory=list)


class TelemetryOut(BaseModel):
    """Per-request latency, LLM token usage, and estimated API cost."""

    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class QueryResponse(BaseModel):
    """Structured API response for ``POST /query``."""

    answer: str
    has_sufficient_context: bool
    guardrail_reason: str | None = None
    rerank_skipped: bool = False
    citations: list[CitationOut] = Field(default_factory=list)
    verified_numbers: VerifiedNumbersOut
    telemetry: TelemetryOut
    answer_mode: Literal["fact_store", "rag"] = "rag"
    fact_provenance: dict[str, Any] | None = None


@dataclass
class _AppRuntimeState:
    db_path: str
    collection_name: str
    embedding_model: str
    reranker_model: str
    llm_provider: str
    llm_model: str | None
    base_config: GuardrailConfig
    log_path: Path
    api_key: str | None
    rate_limiter: RateLimiter
    trust_proxy: bool = False
    qdrant_url: str | None = None
    manifest_path: Path | None = None
    metrics: RAGMetrics = field(default_factory=RAGMetrics)
    metrics_token: str | None = None
    app_env: str = DEFAULT_APP_ENV


def _qdrant_storage_signature(db_dir: Path, collection_name: str) -> tuple[tuple[int, int] | None, ...]:
    """Compute a lightweight disk signature to invalidate cached Qdrant chunk counts on re-index."""
    tracked = (
        db_dir / "index_meta.json",
        db_dir / "meta.json",
        db_dir / "collection" / collection_name / "storage.sqlite",
    )
    sig: list[tuple[int, int] | None] = []
    for path in tracked:
        if path.exists():
            st = path.stat()
            sig.append((st.st_mtime_ns, st.st_size))
        else:
            sig.append(None)
    return tuple(sig)


def _read_qdrant_chunk_count(
    db_path: str,
    collection_name: str,
    qdrant_url: str | None = None,
) -> int:
    resolved_url, _ = get_qdrant_server_config(qdrant_url)
    if resolved_url is not None:
        # Remote Qdrant Server handles concurrent connections natively (no local file lock needed)
        try:
            with _open_qdrant(Path(db_path), qdrant_url=resolved_url) as client:
                if not client.collection_exists(collection_name):
                    return 0
                return int(client.count(collection_name=collection_name, exact=True).count)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không thể đọc số chunks từ Qdrant Server '%s': %s", resolved_url, exc)
            return 0

    db_dir = Path(db_path)
    if not db_dir.exists():
        return 0
    cache_key = (str(db_dir.resolve()), collection_name)
    sig = _qdrant_storage_signature(db_dir, collection_name)
    cached = _QDRANT_COUNT_CACHE.get(cache_key)
    if cached is not None and cached[0] == sig:
        return cached[1]

    with _QDRANT_LOCK:
        # Re-check inside lock after waiting in case another thread just refreshed it
        sig = _qdrant_storage_signature(db_dir, collection_name)
        cached = _QDRANT_COUNT_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        with _open_qdrant(db_dir) as client:
            if not client.collection_exists(collection_name):
                count = 0
            else:
                count = int(client.count(collection_name=collection_name, exact=True).count)
        _QDRANT_COUNT_CACHE[cache_key] = (sig, count)
        return count


def _append_api_call_log(log_path: Path, record: dict[str, Any]) -> None:
    try:
        with _LOG_LOCK:
            append_rotating_audit_log(log_path, record)
    except OSError as exc:
        record_runtime_error("audit_log_error", "audit_log")
        log_structured_error(
            logger,
            error_category="audit_log_error",
            component="audit_log",
            message=f"Không thể ghi audit log '{log_path.name}' ({type(exc).__name__}); bỏ qua (fail-open).",
            request_id=str(record.get("request_id") or "") or None,
            degraded=True,
            level=logging.WARNING,
        )


def _parse_rate_limit_rpm() -> int:
    raw = os.getenv("RAG_RATE_LIMIT_RPM")
    if raw is None or not raw.strip():
        return DEFAULT_RATE_LIMIT_RPM
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        logger.warning("RAG_RATE_LIMIT_RPM='%s' không hợp lệ; dùng mặc định %d.", raw, DEFAULT_RATE_LIMIT_RPM)
        return DEFAULT_RATE_LIMIT_RPM


def _build_runtime_state() -> _AppRuntimeState:
    _load_dotenv_if_available()
    qdrant_url, _ = get_qdrant_server_config()
    db_path = os.getenv("RAG_DB_PATH", DEFAULT_DB_PATH)
    meta = _load_index_meta(Path(db_path)) if Path(db_path).exists() else {}
    collection_name = (
        os.getenv("QDRANT_COLLECTION")
        or str(meta.get("collection_name", DEFAULT_COLLECTION_NAME))
    )
    embedding_model = (
        os.getenv("RAG_EMBEDDING_MODEL")
        or str(meta.get("model_name", DEFAULT_EMBEDDING_MODEL))
    )
    reranker_model = os.getenv("RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
    explicit_provider = os.getenv("LLM_PROVIDER", "gemini")
    explicit_model = os.getenv("GEMINI_MODEL") if explicit_provider == "gemini" else os.getenv("LLM_MODEL")
    provider, model = _resolve_provider_and_model(
        explicit_provider=explicit_provider,
        explicit_model=explicit_model,
        require_llm=True,
    )
    api_key = (os.getenv("RAG_API_KEY") or "").strip() or None
    app_env = validate_startup_security(api_key=api_key)
    rate_limit_rpm = _parse_rate_limit_rpm()
    trust_proxy = (os.getenv("RAG_TRUST_PROXY") or "").strip().lower() in {"1", "true", "yes", "on"}
    if api_key is None:
        logger.warning(
            "CẢNH BÁO BẢO MẬT: RAG_API_KEY chưa được đặt — POST /query đang chạy ở chế độ '%s' "
            "không yêu cầu xác thực X-API-Key. BẮT BUỘC đặt RAG_API_KEY khi triển khai production.",
            app_env,
        )
    raw_manifest_path = (os.getenv("RAG_INGEST_MANIFEST_PATH") or "").strip()
    return _AppRuntimeState(
        db_path=db_path,
        collection_name=collection_name,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        llm_provider=provider,
        llm_model=model,
        base_config=GuardrailConfig.from_env(),
        log_path=Path(os.getenv("RAG_API_LOG_PATH", str(DEFAULT_LOG_PATH))),
        api_key=api_key,
        rate_limiter=create_rate_limiter(max_requests=rate_limit_rpm),
        trust_proxy=trust_proxy,
        qdrant_url=qdrant_url,
        manifest_path=Path(raw_manifest_path) if raw_manifest_path else None,
        metrics=RAGMetrics(),
        metrics_token=resolve_metrics_token(),
        app_env=app_env,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize telemetry hook, verify Qdrant/LLM configuration, and warm up models."""
    configure_app_logging()
    _install_genai_usage_hook()
    state = _build_runtime_state()
    state.log_path.parent.mkdir(parents=True, exist_ok=True)
    app.state.rag = state

    if state.llm_provider == "facts":
        try:
            _fact_count()
            yield
        finally:
            close_audit_log_handlers()
        return

    # Warm up embedding, Cross-Encoder, and Qdrant chunk count once at startup so /health & /query stay fast
    await run_in_threadpool(_get_embedding_model, state.embedding_model)
    await run_in_threadpool(get_reranker, state.reranker_model)
    await run_in_threadpool(
        _read_qdrant_chunk_count,
        state.db_path,
        state.collection_name,
        state.qdrant_url,
    )
    logger.info(
        "Verifiable RAG API ready | qdrant=%s | collection=%s | llm=%s (%s)",
        f"server({state.qdrant_url})" if state.qdrant_url else f"local({state.db_path})",
        state.collection_name,
        state.llm_provider,
        state.llm_model,
    )
    try:
        yield
    finally:
        close_audit_log_handlers()


app = FastAPI(
    title="Verifiable RAG Financial QA API",
    description=(
        "Dịch vụ hỏi-đáp Báo cáo Tài chính Việt Nam với Hybrid Search (Dense + BM25 + RRF), "
        "Cross-Encoder Reranking, kiểm chứng trích dẫn & số liệu nhiều tầng."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Restrictive CORS by default (same-origin only unless RAG_CORS_ORIGINS is explicitly configured)
_cors_origins = parse_cors_origins()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )


@app.middleware("http")
async def _security_headers_and_request_id(request: Request, call_next: Any) -> Any:
    if request.method == "POST":
        from fastapi.responses import JSONResponse

        headers = request.headers
        if (headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"
                or len(headers.getlist("content-type")) != 1):
            return JSONResponse({"detail": "Expected JSON."}, status_code=415)
        size = headers.get("content-length", "")
        if ("transfer-encoding" in headers or not size.isdecimal() or len(size) > 5 or int(size) > 16384):
            return JSONResponse({"detail": "Expected a bounded request."}, status_code=413)
        origin = headers.get("origin")
        if origin and origin not in _cors_origins and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Origin rejected."}, status_code=403)
    request_id = sanitize_request_id(request.headers.get("X-Request-ID"))
    request.state.request_id = request_id
    request.state.outcome = None
    request.state.question_sha256 = None
    request.state.question_length = None
    request.state.raw_question = None

    token = set_request_id(request_id)
    started = time.perf_counter()
    status_code = 500
    existing_state = getattr(app.state, "rag", None)
    try:
        with bind_active_metrics(existing_state.metrics if existing_state is not None else None):
            response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        for header_name, header_val in SECURITY_HEADERS.items():
            response.headers.setdefault(header_name, header_val)
        if request.url.path not in _DOCS_PATHS:
            response.headers.setdefault("Content-Security-Policy", APP_CONTENT_SECURITY_POLICY)
        return response
    finally:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        route_template = extract_route_template(request)
        outcome = classify_http_outcome(
            status_code,
            explicit_outcome=getattr(request.state, "outcome", None),
        )
        extra: dict[str, Any] = {
            "request_id": request_id,
            "path": route_template,
            "status_code": status_code,
            "latency_ms": latency_ms,
            "outcome": outcome,
        }
        q_hash = getattr(request.state, "question_sha256", None)
        q_len = getattr(request.state, "question_length", None)
        if q_hash is not None:
            extra["question_sha256"] = q_hash
            extra["question_length"] = q_len
            if should_log_raw_queries():
                extra["question"] = getattr(request.state, "raw_question", None)
        err_cat = getattr(request.state, "error_category", None)
        if err_cat is not None:
            extra["error_category"] = err_cat
            extra["component"] = getattr(request.state, "error_component", "api")

        logger.info(
            "http_request path=%s status=%d latency_ms=%.1f outcome=%s",
            route_template,
            status_code,
            latency_ms,
            outcome,
            extra=extra,
        )
        state = getattr(app.state, "rag", None)
        if state is not None:
            state.metrics.observe_request(route_template, status_code, outcome)
        reset_request_id(token)


def _get_state() -> _AppRuntimeState:
    state: _AppRuntimeState | None = getattr(app.state, "rag", None)
    if state is None:
        _install_genai_usage_hook()
        state = _build_runtime_state()
        app.state.rag = state
    return state


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def demo_ui() -> HTMLResponse:
    """Serve the interactive Verifiable RAG Demo Web UI."""
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy giao diện demo index.html.")
    return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))


def _fact_count() -> int:
    import contextlib
    import sqlite3
    from src.facts.schema import DEFAULT_FACTS_DB_PATH

    with contextlib.closing(sqlite3.connect(
        DEFAULT_FACTS_DB_PATH.resolve().as_uri() + "?mode=ro", uri=True
    )) as connection:
        return int(connection.execute("SELECT count(*) FROM facts").fetchone()[0])


@app.get("/health", response_model=HealthResponse, summary="Kiểm tra trạng thái dịch vụ & chỉ mục Qdrant")
async def health() -> HealthResponse:
    state = _get_state()
    if state.llm_provider == "facts":
        count = await run_in_threadpool(_fact_count)
        return HealthResponse(
            status="ok" if count else "degraded", environment=state.app_env,
            qdrant_mode="disabled", qdrant_collection="", total_chunks=0,
            embedding_model="disabled", reranker_model="disabled", llm_provider="facts",
            llm_model=None, components={"facts": str(count), "llm": "disabled"},
        )
    total_chunks = await run_in_threadpool(
        _read_qdrant_chunk_count,
        state.db_path,
        state.collection_name,
        state.qdrant_url,
    )
    rl_status = state.rate_limiter.backend_status()
    corpus_signature = read_corpus_signature_safe(state.manifest_path)
    qdrant_ok = total_chunks > 0
    rl_degraded = bool(rl_status.get("degraded", False))
    overall_status = "ok" if (qdrant_ok and not rl_degraded) else "degraded"

    return HealthResponse(
        status=overall_status,
        environment=state.app_env,
        qdrant_mode="server" if state.qdrant_url else "local",
        qdrant_collection=state.collection_name,
        total_chunks=total_chunks,
        embedding_model=state.embedding_model,
        reranker_model=state.reranker_model,
        llm_provider=state.llm_provider,
        llm_model=state.llm_model,
        rate_limit_backend=str(rl_status.get("mode", "memory")),
        corpus_signature=corpus_signature,
        components={
            "qdrant": "ok" if qdrant_ok else "degraded",
            "rate_limiter": "degraded" if rl_degraded else "ok",
            "llm": "configured" if state.llm_model else "fallback",
        },
    )


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics(request: Request) -> Response:
    """Expose Prometheus metrics (text/plain; version=0.0.4) with optional bearer/header token."""
    state = _get_state()
    if state.app_env in {"production", "staging"} and not state.metrics_token:
        raise HTTPException(status_code=404, detail="Metrics disabled.")
    if not verify_metrics_token(
        request.headers.get("Authorization"),
        request.headers.get("X-Metrics-Token"),
        state.metrics_token,
    ):
        request.state.outcome = "unauthorized"
        request.state.error_category = "auth_error"
        request.state.error_component = "api"
        state.metrics.observe_error("auth_error", "api")
        raise HTTPException(
            status_code=401,
            detail="Thiếu hoặc sai token truy cập /metrics.",
        )
    payload, content_type = state.metrics.render()
    return Response(content=payload, media_type=content_type)


def _execute_query_sync(
    state: _AppRuntimeState,
    req: QueryRequest,
    request_id: str = "",
) -> QueryResponse:
    started = time.perf_counter()
    req_config = state.base_config.model_copy(
        update={"min_rerank_score": req.min_rerank_score}
    )
    generator = RAGAnswerGenerator(
        db_path=state.db_path,
        reranker_model=state.reranker_model,
        guardrail_config=req_config,
        provider=state.llm_provider,
        llm_model=state.llm_model,
        require_llm=True,
        retrieval_lock=_QDRANT_LOCK,
    )

    # _QDRANT_LOCK is acquired ONLY inside generator.generate() during local retrieval/reranking
    # and released before calling the LLM API, allowing concurrent LLM requests & responsive /health.
    with bind_active_metrics(state.metrics), _capture_token_usage() as usage_acc:
        result = generator.generate(req.question)

    latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
    if result.stage_timings_ms:
        state.metrics.observe_stage_timings_ms(result.stage_timings_ms)
    else:
        state.metrics.observe_stage("total", latency_ms / 1000.0)
    if not result.has_sufficient_context:
        state.metrics.observe_refusal(result.guardrail_reason)

    cost_usd = estimate_cost_usd(
        model_name=result.llm_model or state.llm_model,
        prompt_tokens=usage_acc.prompt_tokens,
        completion_tokens=usage_acc.completion_tokens,
    )

    nv = result.number_verification
    verified_numbers = (
        VerifiedNumbersOut(
            ok=nv.ok,
            exact=list(nv.exact_numbers),
            derived=list(nv.derived_numbers),
            unverified=list(nv.unverified_numbers),
            misattributed=list(nv.misattributed_numbers),
        )
        if nv is not None
        else VerifiedNumbersOut()
    )

    chunk_text_by_id = {chunk.chunk_id: chunk.text for chunk in result.retrieved_chunks}

    response = QueryResponse(
        answer=result.answer,
        has_sufficient_context=result.has_sufficient_context,
        guardrail_reason=result.guardrail_reason,
        rerank_skipped=result.rerank_skipped,
        citations=[
            CitationOut(
                source_file=c.source_file,
                page=c.page,
                chunk_id=c.chunk_id,
                rerank_score=c.rerank_score,
                text=chunk_text_by_id.get(c.chunk_id),
            )
            for c in result.citations
        ],
        verified_numbers=verified_numbers,
        telemetry=TelemetryOut(
            latency_ms=latency_ms,
            prompt_tokens=usage_acc.prompt_tokens,
            completion_tokens=usage_acc.completion_tokens,
            total_tokens=usage_acc.total_tokens,
            estimated_cost_usd=cost_usd,
        ),
        answer_mode=result.answer_mode,
        fact_provenance=result.fact_provenance,
    )

    audit_response = response.model_dump()
    # Keep JSONL audit log compact by omitting full chunk text (preserving file/page/chunk_id)
    for cite in audit_response.get("citations", []):
        cite.pop("text", None)

    rl_status = state.rate_limiter.backend_status()
    q_hash, q_len = hash_question(req.question)
    log_entry: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "qdrant_mode": "server" if state.qdrant_url else "local",
        "rate_limit_backend": str(rl_status.get("mode", "memory")),
        "question_sha256": q_hash,
        "question_length": q_len,
        "min_rerank_score": req.min_rerank_score,
        "provider": result.provider,
        "llm_model": result.llm_model,
        "response": audit_response,
    }
    if should_log_raw_queries():
        log_entry["question"] = req.question
    _append_api_call_log(state.log_path, log_entry)
    return response


def _client_ip_key(request: Request, *, trust_proxy: bool = False) -> str:
    """Resolve client IP for rate limiting; only trusts X-Forwarded-For behind a configured proxy."""
    if trust_proxy:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            first_hop = forwarded.split(",")[0].strip()
            if first_hop:
                return first_hop
    return request.client.host if request.client else "unknown"


@app.post("/query", response_model=QueryResponse, summary="Tra cứu báo cáo tài chính có kiểm chứng")
async def query_financial_rag(req: QueryRequest, request: Request) -> QueryResponse:
    state = _get_state()
    request_id = getattr(request.state, "request_id", "") or sanitize_request_id(
        request.headers.get("X-Request-ID")
    )

    q_hash, q_len = hash_question(req.question)
    request.state.question_sha256 = q_hash
    request.state.question_length = q_len
    if should_log_raw_queries():
        request.state.raw_question = req.question

    if len(request.headers.getlist("X-API-Key")) > 1 or not verify_api_key(
        request.headers.get("X-API-Key"), state.api_key
    ):
        request.state.outcome = "unauthorized"
        request.state.error_category = "auth_error"
        request.state.error_component = "api"
        state.metrics.observe_error("auth_error", "api")
        log_structured_error(
            logger,
            error_category="auth_error",
            component="api",
            message="Xác thực X-API-Key không hợp lệ trên POST /query.",
            request_id=request_id,
            level=logging.WARNING,
        )
        raise HTTPException(
            status_code=401,
            detail="Thiếu hoặc sai khóa xác thực X-API-Key.",
        )

    with bind_active_metrics(state.metrics):
        allowed, retry_after = state.rate_limiter.allow(
            _client_ip_key(request, trust_proxy=state.trust_proxy)
        )
    if not allowed:
        request.state.outcome = "rate_limited"
        request.state.error_category = "rate_limit"
        request.state.error_component = "api"
        state.metrics.observe_error("rate_limit", "api")
        log_structured_error(
            logger,
            error_category="rate_limit",
            component="api",
            message=f"Vượt giới hạn tần suất truy vấn (retry_after={retry_after}s).",
            request_id=request_id,
            level=logging.WARNING,
        )
        raise HTTPException(
            status_code=429,
            detail=f"Vượt quá giới hạn tần suất truy vấn. Vui lòng thử lại sau {retry_after} giây.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        resp = await run_in_threadpool(_execute_query_sync, state, req, request_id)
        request.state.outcome = "verified" if resp.has_sufficient_context else "refused"
        return resp
    except (FileNotFoundError, VectorStoreUnavailableError) as exc:
        request.state.outcome = "unavailable"
        request.state.error_category = "vector_store_error"
        request.state.error_component = "qdrant"
        state.metrics.observe_error("vector_store_error", "qdrant")
        log_structured_error(
            logger,
            error_category="vector_store_error",
            component="qdrant",
            message=f"Chỉ mục Qdrant không sẵn sàng ({type(exc).__name__}).",
            request_id=request_id,
        )
        raise HTTPException(
            status_code=503,
            detail=f"Dịch vụ chưa sẵn sàng: chỉ mục dữ liệu không khả dụng (request_id={request_id}).",
        ) from exc
    except (LLMTimeoutError, TimeoutError, httpx.TimeoutException) as exc:
        request.state.outcome = "timeout"
        request.state.error_category = "llm_timeout"
        request.state.error_component = "llm"
        state.metrics.observe_error("llm_timeout", "llm")
        log_structured_error(
            logger,
            error_category="llm_timeout",
            component="llm",
            message=f"Quá thời gian chờ LLM ({type(exc).__name__}).",
            request_id=request_id,
        )
        raise HTTPException(
            status_code=504,
            detail=f"Quá thời gian chờ phản hồi từ mô hình ngôn ngữ. Vui lòng thử lại sau (request_id={request_id}).",
        ) from exc
    except LLMUpstreamError as exc:
        request.state.outcome = "upstream_error"
        request.state.error_category = "llm_upstream_error"
        request.state.error_component = "llm"
        state.metrics.observe_error("llm_upstream_error", "llm")
        log_structured_error(
            logger,
            error_category="llm_upstream_error",
            component="llm",
            message=f"Lỗi kết nối nhà cung cấp LLM ({type(exc).__name__}).",
            request_id=request_id,
        )
        raise HTTPException(
            status_code=502,
            detail=f"Nhà cung cấp mô hình ngôn ngữ tạm thời gặp sự cố. Vui lòng thử lại sau (request_id={request_id}).",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        request.state.outcome = "error"
        request.state.error_category = "internal_error"
        request.state.error_component = "api"
        state.metrics.observe_error("internal_error", "api")
        log_structured_error(
            logger,
            error_category="internal_error",
            component="api",
            message=f"Lỗi xử lý /query ({type(exc).__name__}).",
            request_id=request_id,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi hệ thống khi xử lý truy vấn. Vui lòng thử lại sau (request_id={request_id}).",
        ) from exc
