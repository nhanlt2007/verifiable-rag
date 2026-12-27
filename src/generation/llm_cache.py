"""Deterministic file-backed record/replay cache for Gemini LLM calls.

Cache key = ``SHA-256(canonical JSON of provider + call_kind + model + full prompts + params)``.
Stored under ``data/llm_cache/<sha256>.json`` (gitignored; never stores API keys).

Modes controlled by environment variables:
- ``RAG_LLM_CACHE_DIR``: directory path (default ``data/llm_cache``).
- ``RAG_LLM_RECORD``: ``1``/``true`` (default ``true``) records every live Gemini response.
- ``RAG_LLM_REPLAY``:
    - ``1`` / ``true`` / ``strict``: replay from cache on key match; on miss, signal
      ``needs_live`` via ``LLMReplayMissError`` and NEVER make a network call.
    - ``fallback`` / ``hybrid``: replay from cache on key match; call live Gemini and
      record only on cache misses.
    - ``0`` / ``false`` / unset (default): live call (still records when ``RAG_LLM_RECORD`` is true).
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from src.api.metrics import record_runtime_error

DEFAULT_LLM_CACHE_DIR = Path("data/llm_cache")
CACHE_SCHEMA_VERSION = 1

ReplayMode = Literal["off", "strict", "hybrid"]
ReplayStatus = Literal["live", "replayed", "needs_live"]

logger = logging.getLogger("verifiable_rag.generation.cache")

_LAST_LLM_REPLAY_STATUS: contextvars.ContextVar[ReplayStatus | None] = contextvars.ContextVar(
    "verifiable_rag_last_llm_replay_status",
    default=None,
)
_LAST_LLM_CACHE_KEY: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "verifiable_rag_last_llm_cache_key",
    default=None,
)


class LLMReplayMissError(RuntimeError):
    """Raised in strict replay mode (``RAG_LLM_REPLAY=1``) when cache has no matching key."""

    def __init__(self, *, cache_key: str, model_name: str, call_kind: str = "generate") -> None:
        self.status: Literal["needs_live"] = "needs_live"
        self.cache_key = cache_key
        self.model_name = model_name
        self.call_kind = call_kind
        super().__init__(
            f"needs_live: thiếu bản ghi LLM replay cho model='{model_name}', "
            f"call_kind='{call_kind}', key='{cache_key[:16]}...'."
        )


def reset_last_llm_replay_meta() -> None:
    _LAST_LLM_REPLAY_STATUS.set(None)
    _LAST_LLM_CACHE_KEY.set(None)


def set_last_llm_replay_meta(status: ReplayStatus, cache_key: str) -> None:
    _LAST_LLM_REPLAY_STATUS.set(status)
    _LAST_LLM_CACHE_KEY.set(cache_key)


def get_last_llm_replay_meta() -> tuple[ReplayStatus | None, str | None]:
    return _LAST_LLM_REPLAY_STATUS.get(), _LAST_LLM_CACHE_KEY.get()


def get_llm_replay_mode() -> ReplayMode:
    """Resolve replay mode from ``RAG_LLM_REPLAY`` env var."""
    raw = (os.getenv("RAG_LLM_REPLAY") or "").strip().lower()
    if raw in {"1", "true", "yes", "on", "strict"}:
        return "strict"
    if raw in {"fallback", "hybrid"}:
        return "hybrid"
    return "off"


def is_llm_replay_strict() -> bool:
    return get_llm_replay_mode() == "strict"


def is_llm_record_enabled() -> bool:
    """Return True unless ``RAG_LLM_RECORD`` explicitly disables recording."""
    raw = os.getenv("RAG_LLM_RECORD")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def get_llm_cache_dir() -> Path:
    raw = (os.getenv("RAG_LLM_CACHE_DIR") or "").strip()
    return Path(raw) if raw else DEFAULT_LLM_CACHE_DIR


def compute_llm_cache_key(
    *,
    provider: str,
    model_name: str,
    system_instruction: str,
    user_prompt: str,
    params: dict[str, Any],
    call_kind: str = "generate",
) -> str:
    """Compute SHA-256 key over model, full prompts, and generation parameters."""
    canonical_payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "provider": provider,
        "call_kind": call_kind,
        "model": model_name,
        "system_instruction": system_instruction,
        "user_prompt": user_prompt,
        "params": params,
    }
    blob = json.dumps(
        canonical_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class LLMCacheEntry:
    cache_key: str
    response: dict[str, Any]
    model: str
    call_kind: str


class LLMCacheStore:
    """Atomic file-per-key JSON store under ``data/llm_cache/``."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir if cache_dir is not None else get_llm_cache_dir()

    def entry_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def get(self, cache_key: str) -> LLMCacheEntry | None:
        path = self.entry_path(cache_key)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            record_runtime_error("cache_error", "cache")
            logger.warning(
                "Không thể đọc bản ghi LLM cache '%s' (%s); tiếp tục ở chế độ fail-open.",
                path.name,
                type(exc).__name__,
                extra={
                    "error_category": "cache_error",
                    "component": "cache",
                    "degraded": True,
                },
            )
            return None
        if not isinstance(raw, dict) or raw.get("cache_key") != cache_key:
            return None
        response = raw.get("response")
        if not isinstance(response, dict):
            return None
        return LLMCacheEntry(
            cache_key=cache_key,
            response=response,
            model=str(raw.get("model", "")),
            call_kind=str(raw.get("call_kind", "generate")),
        )

    def put(
        self,
        *,
        cache_key: str,
        provider: str,
        model_name: str,
        call_kind: str,
        params: dict[str, Any],
        prompt_sha256: str,
        response: dict[str, Any],
    ) -> Path | None:
        """Atomically record a Gemini response without storing any API keys or secrets.

        Fails open (returns ``None`` and records a structured ``cache_error``) when the
        cache directory is read-only or disk writes fail, so live queries are never broken.
        """
        record = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "call_kind": call_kind,
            "model": model_name,
            "params": params,
            "prompt_sha256": prompt_sha256,
            "response": response,
        }
        target = self.entry_path(cache_key)
        tmp_name: str | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{cache_key[:12]}_",
                suffix=".tmp",
                dir=str(self.cache_dir),
            )
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(record, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
            return target
        except OSError as exc:
            if tmp_name and os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            record_runtime_error("cache_error", "cache")
            logger.warning(
                "Không thể ghi LLM cache vào '%s' (%s); bỏ qua ghi cache (fail-open).",
                self.cache_dir,
                type(exc).__name__,
                extra={
                    "error_category": "cache_error",
                    "component": "cache",
                    "degraded": True,
                },
            )
            return None
        except Exception:
            if tmp_name and os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise
