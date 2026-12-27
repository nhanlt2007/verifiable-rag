"""SQLite persistence and query API for the structured financial fact store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from src.facts.schema import (
    DEFAULT_FACTS_DB_PATH,
    FactRecord,
    FileStatusRecord,
    IdentityCheckRecord,
    ParseLineAudit,
    init_facts_db,
)


def _row_to_fact(row: sqlite3.Row) -> FactRecord:
    raw_flags = row["flags"]
    try:
        parsed_flags = json.loads(raw_flags) if raw_flags else []
    except json.JSONDecodeError:
        parsed_flags = [raw_flags]
    return FactRecord(
        fact_id=int(row["id"]),
        company=str(row["company"]),
        period_type=row["period_type"],
        period_end=row["period_end"],
        statement=str(row["statement"]),
        line_code=row["line_code"],
        label_raw=str(row["label_raw"]),
        label_norm=row["label_norm"],
        value_vnd=int(row["value_vnd"]) if row["value_vnd"] is not None else None,
        column_role=str(row["column_role"]),
        unit_raw=row["unit_raw"],
        source_file=str(row["source_file"]),
        page=int(row["page"]),
        chunk_id=str(row["chunk_id"]),
        raw_line=str(row["raw_line"]),
        flags=[str(f) for f in parsed_flags],
    )


def _row_to_identity(row: sqlite3.Row) -> IdentityCheckRecord:
    raw_ids = row["involved_fact_ids"]
    try:
        parsed_ids = [int(x) for x in json.loads(raw_ids)] if raw_ids else []
    except (json.JSONDecodeError, ValueError):
        parsed_ids = []
    return IdentityCheckRecord(
        check_id=int(row["id"]),
        source_file=str(row["source_file"]),
        company=str(row["company"]),
        statement=str(row["statement"]),
        period_type=row["period_type"],
        period_end=row["period_end"],
        column_role=str(row["column_role"]),
        rule_name=str(row["rule_name"]),
        formula=str(row["formula"]),
        expected_vnd=int(row["expected_vnd"]),
        actual_vnd=int(row["actual_vnd"]),
        diff_vnd=int(row["diff_vnd"]),
        tolerance_vnd=int(row["tolerance_vnd"]),
        unit_raw=row["unit_raw"],
        passed=bool(row["passed"]),
        involved_fact_ids=parsed_ids,
        detail=str(row["detail"]),
    )


class FactStore:
    """Context-managed wrapper around SQLite ``data/facts.db``."""

    def __init__(self, db_path: Path | str = DEFAULT_FACTS_DB_PATH, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        self.read_only = read_only
        if read_only and str(db_path) != ":memory:":
            uri = f"file:{Path(db_path).resolve()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True)
            self.conn.row_factory = sqlite3.Row
        else:
            self.conn = init_facts_db(db_path)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> FactStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def clear_all(self) -> None:
        """Remove all rows from ``facts``, ``identity_checks``, ``parse_audit``, and ``file_status``."""
        with self.conn:
            self.conn.execute("DELETE FROM facts")
            self.conn.execute("DELETE FROM identity_checks")
            self.conn.execute("DELETE FROM parse_audit")
            self.conn.execute("DELETE FROM file_status")

    def insert_facts(self, facts: Sequence[FactRecord]) -> list[int]:
        """Insert fact rows and assign ``fact_id`` back onto each ``FactRecord``."""
        ids: list[int] = []
        with self.conn:
            cur = self.conn.cursor()
            for rec in facts:
                cur.execute(
                    """
                    INSERT INTO facts (
                        company, period_type, period_end, statement, line_code,
                        label_raw, label_norm, value_vnd, column_role, unit_raw,
                        source_file, page, chunk_id, raw_line, flags
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.company,
                        rec.period_type,
                        rec.period_end,
                        rec.statement,
                        rec.line_code,
                        rec.label_raw,
                        rec.label_norm,
                        rec.value_vnd,
                        rec.column_role,
                        rec.unit_raw,
                        rec.source_file,
                        rec.page,
                        rec.chunk_id,
                        rec.raw_line,
                        rec.flags_json(),
                    ),
                )
                row_id = int(cur.lastrowid or 0)
                rec.fact_id = row_id
                ids.append(row_id)
        return ids

    def append_flags(self, fact_ids: Iterable[int], new_flags: Sequence[str]) -> None:
        """Append flags to existing facts WITHOUT deleting or modifying numeric values."""
        clean_new = [str(f).strip() for f in new_flags if str(f).strip()]
        if not clean_new:
            return
        with self.conn:
            for fid in set(int(x) for x in fact_ids if x is not None):
                row = self.conn.execute(
                    "SELECT flags FROM facts WHERE id = ?",
                    (fid,),
                ).fetchone()
                if row is None:
                    continue
                try:
                    existing = json.loads(row["flags"]) if row["flags"] else []
                except json.JSONDecodeError:
                    existing = []
                merged = sorted(set(str(x) for x in existing) | set(clean_new))
                self.conn.execute(
                    "UPDATE facts SET flags = ? WHERE id = ?",
                    (json.dumps(merged, ensure_ascii=False), fid),
                )

    def insert_identity_checks(self, checks: Sequence[IdentityCheckRecord]) -> None:
        """Persist accounting identity verification results."""
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO identity_checks (
                    source_file, company, statement, period_type, period_end,
                    column_role, rule_name, formula, expected_vnd, actual_vnd,
                    diff_vnd, tolerance_vnd, unit_raw, passed, involved_fact_ids, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.source_file,
                        c.company,
                        c.statement,
                        c.period_type,
                        c.period_end,
                        c.column_role,
                        c.rule_name,
                        c.formula,
                        c.expected_vnd,
                        c.actual_vnd,
                        c.diff_vnd,
                        c.tolerance_vnd,
                        c.unit_raw,
                        1 if c.passed else 0,
                        json.dumps(c.involved_fact_ids),
                        c.detail,
                    )
                    for c in checks
                ],
            )

    def insert_parse_audits(self, audits: Sequence[ParseLineAudit]) -> None:
        """Persist line-level table parsing audit records."""
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO parse_audit (
                    source_file, is_scan_ocr, page, statement, chunk_id,
                    raw_line, status, error_type, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        a.source_file,
                        1 if a.is_scan_ocr else 0,
                        a.page,
                        a.statement,
                        a.chunk_id,
                        a.raw_line,
                        a.status,
                        a.error_type,
                        a.detail,
                    )
                    for a in audits
                ],
            )

    def query_facts(
        self,
        *,
        source_file: str | None = None,
        company: str | None = None,
        statement: str | None = None,
        line_code: str | None = None,
        label_norm: str | None = None,
        period_end: str | None = None,
        column_role: str | None = None,
        page: int | None = None,
    ) -> list[FactRecord]:
        """Query structured facts using static parameterized SQL filters."""
        rows = self.conn.execute(
            """
            SELECT * FROM facts
            WHERE (? IS NULL OR source_file = ?)
              AND (? IS NULL OR company = ?)
              AND (? IS NULL OR statement = ?)
              AND (? IS NULL OR line_code = ?)
              AND (? IS NULL OR label_norm = ?)
              AND (? IS NULL OR period_end = ?)
              AND (? IS NULL OR column_role = ?)
              AND (? IS NULL OR page = ?)
            ORDER BY source_file, page, id
            """,
            (
                source_file,
                source_file,
                company,
                company,
                statement,
                statement,
                line_code,
                line_code,
                label_norm,
                label_norm,
                period_end,
                period_end,
                column_role,
                column_role,
                page,
                page,
            ),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def query_identity_checks(
        self,
        *,
        source_file: str | None = None,
        passed: bool | None = None,
    ) -> list[IdentityCheckRecord]:
        passed_int = (1 if passed else 0) if passed is not None else None
        rows = self.conn.execute(
            """
            SELECT * FROM identity_checks
            WHERE (? IS NULL OR source_file = ?)
              AND (? IS NULL OR passed = ?)
            ORDER BY source_file, statement, id
            """,
            (source_file, source_file, passed_int, passed_int),
        ).fetchall()
        return [_row_to_identity(r) for r in rows]

    def upsert_file_statuses(self, statuses: Sequence[FileStatusRecord]) -> None:
        """Persist per-file quality stats and ``fact_store_enabled`` flags."""
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO file_status (
                    source_file, company, is_scan_ocr, data_rows, parsed_rows, parse_rate,
                    total_facts, facts_with_period_end, period_end_rate,
                    identity_total, identity_passed, identity_pass_rate,
                    fact_store_enabled, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s.source_file,
                        s.company,
                        1 if s.is_scan_ocr else 0,
                        s.data_rows,
                        s.parsed_rows,
                        s.parse_rate,
                        s.total_facts,
                        s.facts_with_period_end,
                        s.period_end_rate,
                        s.identity_total,
                        s.identity_passed,
                        s.identity_pass_rate,
                        1 if s.fact_store_enabled else 0,
                        s.reason,
                    )
                    for s in statuses
                ],
            )

    def query_file_statuses(self) -> list[FileStatusRecord]:
        """Return all per-file status rows (handles older DBs gracefully if table empty)."""
        try:
            rows = self.conn.execute(
                "SELECT * FROM file_status ORDER BY source_file"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            FileStatusRecord(
                source_file=str(r["source_file"]),
                company=str(r["company"]),
                is_scan_ocr=bool(r["is_scan_ocr"]),
                data_rows=int(r["data_rows"]),
                parsed_rows=int(r["parsed_rows"]),
                parse_rate=float(r["parse_rate"]),
                total_facts=int(r["total_facts"]),
                facts_with_period_end=int(r["facts_with_period_end"]),
                period_end_rate=float(r["period_end_rate"]),
                identity_total=int(r["identity_total"]),
                identity_passed=int(r["identity_passed"]),
                identity_pass_rate=float(r["identity_pass_rate"]),
                fact_store_enabled=bool(r["fact_store_enabled"]),
                reason=str(r["reason"]),
            )
            for r in rows
        ]

    def query_parse_audits(self, *, source_file: str | None = None) -> list[ParseLineAudit]:
        if source_file is not None:
            rows = self.conn.execute(
                "SELECT * FROM parse_audit WHERE source_file = ? ORDER BY page, id",
                (source_file,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM parse_audit ORDER BY source_file, page, id"
            ).fetchall()
        return [
            ParseLineAudit(
                source_file=str(r["source_file"]),
                is_scan_ocr=bool(r["is_scan_ocr"]),
                page=int(r["page"]),
                statement=r["statement"],
                chunk_id=str(r["chunk_id"]),
                raw_line=str(r["raw_line"]),
                status=str(r["status"]),
                error_type=r["error_type"],
                detail=str(r["detail"]),
            )
            for r in rows
        ]
