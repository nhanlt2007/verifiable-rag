"""Structured financial fact store (SQLite) for Verifiable RAG (Phase A).

Completely decoupled from retrieval, guardrail, verifier, and FastAPI layers.
"""

from __future__ import annotations

from src.facts.schema import (
    DEFAULT_FACTS_DB_PATH,
    FACTS_SCHEMA_VERSION,
    FactRecord,
    IdentityCheckRecord,
    ParseLineAudit,
    init_facts_db,
)
from src.facts.store import FactStore

__all__ = [
    "DEFAULT_FACTS_DB_PATH",
    "FACTS_SCHEMA_VERSION",
    "FactRecord",
    "FactStore",
    "IdentityCheckRecord",
    "ParseLineAudit",
    "init_facts_db",
]
