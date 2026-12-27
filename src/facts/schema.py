"""SQLite schema and typed records for ``data/facts.db``.

Defines the core ``facts`` table with all required columns:
``company``, ``period_type``, ``period_end``, ``statement``, ``line_code``,
``label_raw``, ``label_norm``, ``value_vnd``, ``column_role``, ``unit_raw``,
``source_file``, ``page``, ``chunk_id``, ``raw_line``, ``flags``;
plus companion audit tables ``identity_checks`` and ``parse_audit``.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_FACTS_DB_PATH = Path("data/facts.db")
FACTS_SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL,
    period_type TEXT,
    period_end TEXT,
    statement TEXT NOT NULL,
    line_code TEXT,
    label_raw TEXT NOT NULL,
    label_norm TEXT,
    value_vnd INTEGER,
    column_role TEXT NOT NULL,
    unit_raw TEXT,
    source_file TEXT NOT NULL,
    page INTEGER NOT NULL,
    chunk_id TEXT NOT NULL,
    raw_line TEXT NOT NULL,
    flags TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_facts_lookup
    ON facts (company, statement, line_code, period_end, column_role);

CREATE INDEX IF NOT EXISTS idx_facts_source_page
    ON facts (source_file, page, statement);

CREATE INDEX IF NOT EXISTS idx_facts_label_norm
    ON facts (company, statement, label_norm, period_end);

CREATE TABLE IF NOT EXISTS identity_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    company TEXT NOT NULL,
    statement TEXT NOT NULL,
    period_type TEXT,
    period_end TEXT,
    column_role TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    formula TEXT NOT NULL,
    expected_vnd INTEGER NOT NULL,
    actual_vnd INTEGER NOT NULL,
    diff_vnd INTEGER NOT NULL,
    tolerance_vnd INTEGER NOT NULL,
    unit_raw TEXT,
    passed INTEGER NOT NULL,
    involved_fact_ids TEXT NOT NULL DEFAULT '[]',
    detail TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_identity_source
    ON identity_checks (source_file, statement, passed);

CREATE TABLE IF NOT EXISTS parse_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    is_scan_ocr INTEGER NOT NULL,
    page INTEGER NOT NULL,
    statement TEXT,
    chunk_id TEXT NOT NULL,
    raw_line TEXT NOT NULL,
    status TEXT NOT NULL,
    error_type TEXT,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_parse_audit_source
    ON parse_audit (source_file, status);

CREATE TABLE IF NOT EXISTS file_status (
    source_file TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    is_scan_ocr INTEGER NOT NULL,
    data_rows INTEGER NOT NULL,
    parsed_rows INTEGER NOT NULL,
    parse_rate REAL NOT NULL,
    total_facts INTEGER NOT NULL,
    facts_with_period_end INTEGER NOT NULL,
    period_end_rate REAL NOT NULL,
    identity_total INTEGER NOT NULL,
    identity_passed INTEGER NOT NULL,
    identity_pass_rate REAL NOT NULL,
    fact_store_enabled INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT ''
);
"""


@dataclass(slots=True)
class FactRecord:
    """Single structured financial fact row persisted in ``facts``."""

    company: str
    period_type: str | None
    period_end: str | None
    statement: str
    line_code: str | None
    label_raw: str
    label_norm: str | None
    value_vnd: int | None
    column_role: str
    unit_raw: str | None
    source_file: str
    page: int
    chunk_id: str
    raw_line: str
    flags: list[str] = field(default_factory=list)
    fact_id: int | None = None

    def flags_json(self) -> str:
        deduped = sorted(set(str(f).strip() for f in self.flags if str(f).strip()))
        return json.dumps(deduped, ensure_ascii=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.fact_id,
            "company": self.company,
            "period_type": self.period_type,
            "period_end": self.period_end,
            "statement": self.statement,
            "line_code": self.line_code,
            "label_raw": self.label_raw,
            "label_norm": self.label_norm,
            "value_vnd": self.value_vnd,
            "column_role": self.column_role,
            "unit_raw": self.unit_raw,
            "source_file": self.source_file,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "raw_line": self.raw_line,
            "flags": sorted(set(self.flags)),
        }


@dataclass(slots=True)
class IdentityCheckRecord:
    """Single accounting identity verification outcome for a ``(file, period, column)``."""

    source_file: str
    company: str
    statement: str
    period_type: str | None
    period_end: str | None
    column_role: str
    rule_name: str
    formula: str
    expected_vnd: int
    actual_vnd: int
    diff_vnd: int
    tolerance_vnd: int
    unit_raw: str | None
    passed: bool
    involved_fact_ids: list[int] = field(default_factory=list)
    detail: str = ""
    check_id: int | None = None


@dataclass(slots=True)
class ParseLineAudit:
    """Audit row for every table line encountered on primary statement pages."""

    source_file: str
    is_scan_ocr: bool
    page: int
    statement: str | None
    chunk_id: str
    raw_line: str
    status: str  # parsed | flagged | skipped_header | skipped_section | skipped_empty | parse_error
    error_type: str | None = None
    detail: str = ""


@dataclass(slots=True)
class FileStatusRecord:
    """Per-file quality status & ``fact_store_enabled`` gate decision (Phase A2)."""

    source_file: str
    company: str
    is_scan_ocr: bool
    data_rows: int
    parsed_rows: int
    parse_rate: float
    total_facts: int
    facts_with_period_end: int
    period_end_rate: float
    identity_total: int
    identity_passed: int
    identity_pass_rate: float
    fact_store_enabled: bool
    reason: str = ""


def init_facts_db(db_path: Path | str = DEFAULT_FACTS_DB_PATH) -> sqlite3.Connection:
    """Create or open SQLite ``facts.db`` with WAL mode and all required tables/indexes."""
    path = Path(db_path)
    if str(db_path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(_DDL)
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
        ("schema_version", str(FACTS_SCHEMA_VERSION)),
    )
    conn.commit()
    return conn
