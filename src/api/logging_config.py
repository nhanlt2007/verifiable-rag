"""Structured request logging, ``contextvars`` request-ID propagation, and query privacy helpers.

Environment variables (all optional with safe defaults):
- ``RAG_LOG_FORMAT``: ``text`` (default) or ``json``.
- ``RAG_LOG_QUERIES``: ``false`` (default); when ``false``, logs record only
  ``question_sha256`` and ``question_length`` and never raw question text.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from fastapi import Request

DEFAULT_LOG_FORMAT = "text"
DEFAULT_API_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_API_LOG_BACKUP_COUNT = 5
_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "verifiable_rag_request_id",
    default="-",
)

_KNOWN_ROUTE_TEMPLATES = frozenset(
    {"/", "/health", "/query", "/metrics", "/docs", "/redoc", "/openapi.json"}
)


def get_request_id() -> str:
    """Return the active request ID bound to the current execution context."""
    return _REQUEST_ID_CTX.get()


def set_request_id(request_id: str) -> contextvars.Token[str]:
    """Bind ``request_id`` to the current context (propagates into ``run_in_threadpool``)."""
    return _REQUEST_ID_CTX.set(request_id)


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Restore the previous request ID context token."""
    _REQUEST_ID_CTX.reset(token)


def hash_question(question: str) -> tuple[str, int]:
    """Return ``(sha256_hex, char_length)`` for privacy-safe query logging."""
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()
    return digest, len(question)


def should_log_raw_queries() -> bool:
    """Return True only when ``RAG_LOG_QUERIES`` is explicitly enabled (default: False)."""
    raw = (os.getenv("RAG_LOG_QUERIES") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def resolve_log_format(explicit: str | None = None) -> str:
    """Resolve ``RAG_LOG_FORMAT`` as ``'json'`` or ``'text'`` (default: ``'text'``)."""
    raw = (explicit if explicit is not None else os.getenv("RAG_LOG_FORMAT") or DEFAULT_LOG_FORMAT)
    cleaned = raw.strip().lower()
    return "json" if cleaned == "json" else "text"


def extract_route_template(request: Request) -> str:
    """Resolve a bounded-cardinality route template (never raw arbitrary URLs or query strings)."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str):
        if route_path in _KNOWN_ROUTE_TEMPLATES:
            return route_path
        if route_path.startswith("/static"):
            return "/static"
    raw_path = request.url.path
    if raw_path in _KNOWN_ROUTE_TEMPLATES:
        return raw_path
    if raw_path.startswith("/static/"):
        return "/static"
    return "/other"


def classify_http_outcome(status_code: int, explicit_outcome: str | None = None) -> str:
    """Map HTTP status & optional app-level outcome into a finite outcome label."""
    if explicit_outcome:
        return explicit_outcome
    if status_code == 401:
        return "unauthorized"
    if status_code == 422:
        return "validation_error"
    if status_code == 429:
        return "rate_limited"
    if status_code == 502:
        return "upstream_error"
    if status_code == 503:
        return "unavailable"
    if status_code == 504:
        return "timeout"
    if 200 <= status_code < 400:
        return "ok"
    return "error"


class RequestIdLogFilter(logging.Filter):
    """Attach the active ``contextvars`` ``request_id`` to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None):
            record.request_id = get_request_id()
        return True


class JsonLogFormatter(logging.Formatter):
    """Render log records as compact single-line JSON with standard observability fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", None) or get_request_id(),
            "path": getattr(record, "path", None),
            "status_code": getattr(record, "status_code", None),
            "latency_ms": getattr(record, "latency_ms", None),
            "outcome": getattr(record, "outcome", None),
            "message": record.getMessage(),
        }
        for optional_key in (
            "question_sha256",
            "question_length",
            "question",
            "error_category",
            "component",
            "degraded",
        ):
            val = getattr(record, optional_key, None)
            if val is not None:
                payload[optional_key] = val
        return json.dumps(payload, ensure_ascii=False)


def log_structured_error(
    target_logger: logging.Logger,
    *,
    error_category: str,
    component: str,
    message: str,
    request_id: str | None = None,
    degraded: bool = False,
    level: int = logging.ERROR,
) -> None:
    """Emit a structured error log record with bounded ``error_category`` and ``request_id``."""
    extra: dict[str, Any] = {
        "request_id": request_id or get_request_id(),
        "error_category": error_category,
        "component": component,
        "degraded": degraded,
    }
    target_logger.log(level, "%s", message, extra=extra)


class TextLogFormatter(logging.Formatter):
    """Render human-readable text logs always including ``request_id``."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | req=%(request_id)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    def format(self, record: logging.LogRecord) -> str:
        if not getattr(record, "request_id", None):
            record.request_id = get_request_id()
        return super().format(record)


def build_log_formatter(log_format: str | None = None) -> logging.Formatter:
    """Build either ``JsonLogFormatter`` or ``TextLogFormatter`` based on ``RAG_LOG_FORMAT``."""
    return JsonLogFormatter() if resolve_log_format(log_format) == "json" else TextLogFormatter()


def configure_app_logging(
    *,
    log_format: str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure the ``verifiable_rag`` logger hierarchy with ``RequestIdLogFilter`` & formatter."""
    root_ns_logger = logging.getLogger("verifiable_rag")
    root_ns_logger.setLevel(level)

    formatter = build_log_formatter(log_format)
    req_filter = RequestIdLogFilter()

    # Keep any test-attached handlers (e.g. pytest caplog), updating our own stream handler cleanly
    managed_handler: logging.Handler | None = None
    for h in root_ns_logger.handlers:
        if getattr(h, "_verifiable_rag_managed", False):
            managed_handler = h
            break

    if managed_handler is None:
        managed_handler = logging.StreamHandler(sys.stdout)
        managed_handler._verifiable_rag_managed = True  # type: ignore[attr-defined]
        root_ns_logger.addHandler(managed_handler)

    managed_handler.setFormatter(formatter)
    if not any(isinstance(f, RequestIdLogFilter) for f in managed_handler.filters):
        managed_handler.addFilter(req_filter)
    if not any(isinstance(f, RequestIdLogFilter) for f in root_ns_logger.filters):
        root_ns_logger.addFilter(req_filter)

    return root_ns_logger


def resolve_audit_log_rotation_config(
    *,
    max_bytes: int | None = None,
    backup_count: int | None = None,
) -> tuple[int, int]:
    """Resolve ``(max_bytes, backup_count)`` for rotating ``api_calls.jsonl`` from env vars."""
    if max_bytes is not None:
        resolved_max = max(0, int(max_bytes))
    else:
        raw_max = (os.getenv("RAG_API_LOG_MAX_BYTES") or "").strip()
        try:
            resolved_max = max(0, int(raw_max)) if raw_max else DEFAULT_API_LOG_MAX_BYTES
        except ValueError:
            resolved_max = DEFAULT_API_LOG_MAX_BYTES

    if backup_count is not None:
        resolved_backups = max(0, int(backup_count))
    else:
        raw_bkp = (os.getenv("RAG_API_LOG_BACKUP_COUNT") or "").strip()
        try:
            resolved_backups = max(0, int(raw_bkp)) if raw_bkp else DEFAULT_API_LOG_BACKUP_COUNT
        except ValueError:
            resolved_backups = DEFAULT_API_LOG_BACKUP_COUNT

    return resolved_max, resolved_backups


_AUDIT_HANDLER_LOCK = threading.Lock()
_AUDIT_HANDLERS: dict[tuple[str, int, int], RotatingFileHandler] = {}


def append_rotating_audit_log(
    log_path: Path,
    record: dict[str, Any],
    *,
    max_bytes: int | None = None,
    backup_count: int | None = None,
) -> None:
    """Append one compact JSONL audit record using a size-bounded ``RotatingFileHandler``."""
    resolved_max, resolved_backups = resolve_audit_log_rotation_config(
        max_bytes=max_bytes,
        backup_count=backup_count,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    key = (str(log_path.resolve()), resolved_max, resolved_backups)
    line = json.dumps(record, ensure_ascii=False)

    with _AUDIT_HANDLER_LOCK:
        handler = _AUDIT_HANDLERS.get(key)
        # Re-open if a stale handler exists for the same file with different rotation settings
        if handler is None:
            stale_keys = [k for k in _AUDIT_HANDLERS if k[0] == key[0]]
            for sk in stale_keys:
                old_h = _AUDIT_HANDLERS.pop(sk)
                try:
                    old_h.close()
                except Exception:  # noqa: BLE001
                    pass
            handler = RotatingFileHandler(
                filename=str(log_path),
                maxBytes=resolved_max,
                backupCount=resolved_backups,
                encoding="utf-8",
                delay=True,
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            _AUDIT_HANDLERS[key] = handler

        log_rec = logging.LogRecord(
            name="verifiable_rag.audit",
            level=logging.INFO,
            pathname=__file__,
            lineno=0,
            msg=line,
            args=(),
            exc_info=None,
        )
        handler.emit(log_rec)


def close_audit_log_handlers() -> None:
    """Close and clear all cached rotating audit log handlers."""
    with _AUDIT_HANDLER_LOCK:
        for handler in _AUDIT_HANDLERS.values():
            try:
                handler.close()
            except Exception:  # noqa: BLE001
                pass
        _AUDIT_HANDLERS.clear()
