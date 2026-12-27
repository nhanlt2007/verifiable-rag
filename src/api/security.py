"""Security primitives for the Verifiable RAG FastAPI service.

Provides:
- Constant-time API key verification (``verify_api_key`` via ``secrets.compare_digest``).
- Per-client rate limiters:
  - ``SlidingWindowRateLimiter`` (default thread-safe in-memory backend).
  - ``RedisRateLimiter`` (shared multi-worker backend via ``REDIS_URL`` with key prefix,
    window-aligned TTL, and automatic fail-safe fallback to in-memory on Redis outage).
- Request-ID sanitization and strict HTTP security response headers.
"""

from __future__ import annotations

import logging
import math
import os
import re
import secrets
import threading
import time
import uuid
from collections import deque
from typing import Any, Protocol

logger = logging.getLogger("verifiable_rag.security")

DEFAULT_APP_ENV = "development"
NON_DEV_ENVS = frozenset({"production", "staging"})
MIN_PRODUCTION_API_KEY_LENGTH = 16
_WEAK_API_KEY_PLACEHOLDERS = frozenset(
    {
        "changeme",
        "change-me",
        "replace-me",
        "secret",
        "password",
        "test",
        "dev",
        "dummy",
        "your_api_key_here",
        "your-api-key-here",
        "rag_api_key",
    }
)
DEFAULT_RATE_LIMIT_RPM = 30
DEFAULT_RATE_WINDOW_SECONDS = 60.0
DEFAULT_REDIS_KEY_PREFIX = "verifiable_rag:rl"
DEFAULT_REDIS_TIMEOUT_SECONDS = 1.5
_REDIS_INCR_EXPIRE_LUA = (
    "local v = redis.call('INCR', KEYS[1]); "
    "if v == 1 then redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1])) end; "
    "return v"
)
_MAX_TRACKED_CLIENTS = 10_000
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

# Baseline HTTP security headers applied to all responses
SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}

# Strict CSP for the Demo Web UI & JSON endpoints (no 'unsafe-inline', self-hosted assets only)
APP_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


class SecurityConfigError(RuntimeError):
    """Raised on startup when mandatory security configuration is missing or unsafe in non-dev mode."""


def resolve_app_env(explicit: str | None = None) -> str:
    """Resolve normalized runtime environment from ``RAG_ENV`` or ``APP_ENV`` (default: ``development``)."""
    raw = (
        explicit
        if explicit is not None
        else (os.getenv("RAG_ENV") or os.getenv("APP_ENV") or DEFAULT_APP_ENV)
    )
    cleaned = raw.strip().lower()
    aliases = {
        "prod": "production",
        "production": "production",
        "stage": "staging",
        "staging": "staging",
        "dev": "development",
        "development": "development",
        "local": "development",
        "test": "test",
        "testing": "test",
    }
    if cleaned not in aliases:
        raise SecurityConfigError("Invalid RAG_ENV. Choose development, test, staging or production.")
    return aliases[cleaned]


def is_non_dev_env(env_name: str | None = None) -> bool:
    """Return True when running in a non-dev deployment environment (``production`` / ``staging``)."""
    return resolve_app_env(env_name) in NON_DEV_ENVS


def validate_startup_security(
    *,
    env_name: str | None = None,
    api_key: str | None = None,
    min_key_length: int = MIN_PRODUCTION_API_KEY_LENGTH,
) -> str:
    """Fail-fast startup check enforcing strong ``RAG_API_KEY`` in non-dev environments.

    Returns the normalized environment name. Never logs or embeds secret values in error messages.
    """
    resolved_env = resolve_app_env(env_name)
    cleaned_key = (api_key or "").strip()
    if resolved_env in NON_DEV_ENVS:
        if not cleaned_key:
            raise SecurityConfigError(
                f"Khởi động bị từ chối ở môi trường '{resolved_env}': thiếu biến môi trường "
                "RAG_API_KEY. BẮT BUỘC cấu hình khóa xác thực mạnh (>= 16 ký tự) ngoài môi trường dev."
            )
        if len(cleaned_key) < min_key_length or cleaned_key.lower() in _WEAK_API_KEY_PLACEHOLDERS:
            raise SecurityConfigError(
                f"Khởi động bị từ chối ở môi trường '{resolved_env}': RAG_API_KEY quá yếu hoặc "
                f"là chuỗi mẫu mặc định (yêu cầu tối thiểu {min_key_length} ký tự ngẫu nhiên)."
            )
    return resolved_env


def parse_cors_origins(raw: str | None = None) -> list[str]:
    """Parse comma-separated allowed CORS origins from env (empty = same-origin only)."""
    value = raw if raw is not None else os.getenv("RAG_CORS_ORIGINS", "")
    from urllib.parse import urlsplit

    origins = [origin.strip() for origin in value.split(",") if origin.strip()]
    for origin in origins:
        parsed = urlsplit(origin)
        if ("*" in origin or parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.path or parsed.query or parsed.fragment):
            raise SecurityConfigError("RAG_CORS_ORIGINS requires explicit web origins.")
    return origins


def sanitize_request_id(raw_id: str | None) -> str:
    """Return client ``X-Request-ID`` if it matches ``^[A-Za-z0-9._-]{8,64}$``, else generate UUID4."""
    if raw_id:
        cleaned = raw_id.strip()
        if _SAFE_REQUEST_ID_RE.match(cleaned):
            return cleaned
    return str(uuid.uuid4())


def verify_api_key(provided_key: str | None, expected_key: str | None) -> bool:
    """Validate an incoming API key using constant-time comparison.

    When ``expected_key`` is empty/unset (local dev mode), authentication is disabled.
    """
    if not expected_key:
        return True
    if not provided_key:
        return False
    return secrets.compare_digest(provided_key.encode("utf-8"), expected_key.encode("utf-8"))


class RateLimiter(Protocol):
    """Common interface for in-memory and distributed rate limiters."""

    max_requests: int
    window_seconds: float

    def allow(self, client_key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``."""
        ...

    def reset(self) -> None:
        """Clear local rate-limit state."""
        ...

    def backend_status(self) -> dict[str, Any]:
        """Return structured backend telemetry for health checks."""
        ...


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(
        self,
        max_requests: int = DEFAULT_RATE_LIMIT_RPM,
        window_seconds: float = DEFAULT_RATE_WINDOW_SECONDS,
    ) -> None:
        self.max_requests = max(0, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, client_key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Check whether ``client_key`` is within its rate limit.

        Returns ``(allowed, retry_after_seconds)``. When ``max_requests <= 0``,
        rate limiting is disabled and every request is allowed.
        """
        if self.max_requests <= 0:
            return True, 0

        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds

        with self._lock:
            # Guard against unbounded memory growth under spoofed client keys
            if len(self._buckets) >= _MAX_TRACKED_CLIENTS and client_key not in self._buckets:
                stale = [
                    k for k, q in self._buckets.items() if not q or q[-1] <= cutoff
                ]
                for k in stale:
                    del self._buckets[k]
                if len(self._buckets) >= _MAX_TRACKED_CLIENTS:
                    oldest_key = next(iter(self._buckets))
                    del self._buckets[oldest_key]

            bucket = self._buckets.get(client_key)
            if bucket is None:
                bucket = deque()
                self._buckets[client_key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (current - bucket[0])))
                return False, retry_after

            bucket.append(current)
            return True, 0

    def reset(self) -> None:
        """Clear all tracked client rate-limit buckets."""
        with self._lock:
            self._buckets.clear()

    def backend_status(self) -> dict[str, Any]:
        """Return health metadata for this in-memory rate limiter."""
        return {"mode": "memory", "degraded": False}


def _create_redis_client(redis_url: str, timeout_seconds: float) -> Any:
    """Create a Redis client lazily so ``redis`` remains an optional runtime dependency."""
    import redis

    return redis.Redis.from_url(
        redis_url,
        socket_connect_timeout=timeout_seconds,
        socket_timeout=timeout_seconds,
        decode_responses=True,
    )


class RedisRateLimiter:
    """Shared multi-worker rate limiter backed by Redis with safe in-memory fallback.

    Uses fixed-window atomic counters ``{key_prefix}:{client_key}:{window_id}`` with
    window-aligned TTLs so multiple Uvicorn workers or containers enforce one global
    limit. If Redis is unavailable or raises any error, transparently falls back to
    ``SlidingWindowRateLimiter`` and marks ``degraded=True`` without crashing the API.
    """

    def __init__(
        self,
        redis_url: str,
        *,
        max_requests: int = DEFAULT_RATE_LIMIT_RPM,
        window_seconds: float = DEFAULT_RATE_WINDOW_SECONDS,
        key_prefix: str = DEFAULT_REDIS_KEY_PREFIX,
        timeout_seconds: float = DEFAULT_REDIS_TIMEOUT_SECONDS,
        redis_client: Any | None = None,
    ) -> None:
        self.redis_url = redis_url
        self.max_requests = max(0, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self.key_prefix = key_prefix.strip(":") or DEFAULT_REDIS_KEY_PREFIX
        self.timeout_seconds = max(0.2, float(timeout_seconds))
        self._fallback = SlidingWindowRateLimiter(
            max_requests=self.max_requests,
            window_seconds=self.window_seconds,
        )
        self._lock = threading.Lock()
        self._client: Any | None = redis_client
        self._degraded: bool = False
        self._last_warn_ts: float = 0.0

        if self._client is None and self.redis_url:
            try:
                self._client = _create_redis_client(self.redis_url, self.timeout_seconds)
            except Exception as exc:  # noqa: BLE001
                self._mark_degraded(exc)

    def _mark_degraded(self, exc: Exception) -> None:
        from src.api.metrics import record_runtime_error

        record_runtime_error("rate_limit", "redis")
        now_mono = time.monotonic()
        with self._lock:
            self._degraded = True
            if now_mono - self._last_warn_ts >= 30.0:
                self._last_warn_ts = now_mono
                logger.warning(
                    "Redis rate limiter không khả dụng (%s); tự động chuyển sang fallback in-memory.",
                    type(exc).__name__,
                    extra={
                        "error_category": "rate_limit",
                        "component": "redis",
                        "degraded": True,
                    },
                )

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.redis_url:
            return None
        try:
            client = _create_redis_client(self.redis_url, self.timeout_seconds)
            with self._lock:
                self._client = client
            return client
        except Exception as exc:  # noqa: BLE001
            self._mark_degraded(exc)
            return None

    def allow(self, client_key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Enforce rate limit via Redis, transparently falling back to in-memory on failure."""
        if self.max_requests <= 0:
            return True, 0

        client = self._get_client()
        if client is None:
            return self._fallback.allow(client_key, now=now)

        window_sec = max(1, int(math.ceil(self.window_seconds)))
        ts = time.time() if now is None else now
        window_id = int(ts // window_sec)
        redis_key = f"{self.key_prefix}:{client_key}:{window_id}"

        try:
            # Atomic INCR + conditional EXPIRE via Redis Lua script prevents orphan keys
            # without TTL if a worker crashes between two separate round-trips.
            count = int(client.eval(_REDIS_INCR_EXPIRE_LUA, 1, redis_key, window_sec + 1))
            with self._lock:
                self._degraded = False
            if count > self.max_requests:
                retry_after = max(1, math.ceil((window_id + 1) * window_sec - ts))
                return False, retry_after
            return True, 0
        except Exception as exc:  # noqa: BLE001
            self._mark_degraded(exc)
            return self._fallback.allow(client_key, now=now)

    def reset(self) -> None:
        """Clear local fallback buckets."""
        self._fallback.reset()

    def backend_status(self) -> dict[str, Any]:
        """Report whether Redis rate limiting is active or currently degraded to memory fallback."""
        with self._lock:
            degraded = self._degraded or self._client is None
        return {
            "mode": "redis_fallback_memory" if degraded else "redis",
            "degraded": degraded,
        }


def create_rate_limiter(
    *,
    max_requests: int = DEFAULT_RATE_LIMIT_RPM,
    window_seconds: float = DEFAULT_RATE_WINDOW_SECONDS,
    redis_url: str | None = None,
    key_prefix: str | None = None,
    redis_client: Any | None = None,
) -> RateLimiter:
    """Create ``RedisRateLimiter`` when ``REDIS_URL`` is set, else ``SlidingWindowRateLimiter``."""
    resolved_url = (
        redis_url if redis_url is not None else os.getenv("REDIS_URL") or ""
    ).strip() or None
    if resolved_url is not None or redis_client is not None:
        resolved_prefix = (
            key_prefix
            if key_prefix is not None
            else os.getenv("REDIS_RATE_LIMIT_PREFIX", DEFAULT_REDIS_KEY_PREFIX)
        )
        return RedisRateLimiter(
            redis_url=resolved_url or "",
            max_requests=max_requests,
            window_seconds=window_seconds,
            key_prefix=resolved_prefix,
            redis_client=redis_client,
        )
    return SlidingWindowRateLimiter(
        max_requests=max_requests,
        window_seconds=window_seconds,
    )
