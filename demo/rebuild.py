"""Rebuild the demo from financial tables without PDF ingestion, embeddings, or LLM access."""

import argparse
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from src.facts.build_facts import build_fact_store
from src.factstore.router import FactStoreRouter
from src.retrieval.entity_registry import EntityRegistry

TABLES = Path("demo/tables.json")
SCAN = Path("demo/scan.json")
DEST = Path("data/facts.db")


def audit(db):
    """Known deltas were checked against lines 60, 61 and 62 on the original pages."""
    expected = {
        ("ITC", "2024-12-31", "cumulative_current", 1),
        ("SVC", "2023-09-30", "quarter_prior", 91),
        ("SVC", "2024-09-30", "quarter_current", -1),
    }
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        errors = conn.execute(
            "SELECT source_file,period_end,column_role,diff_vnd,rule_name,involved_fact_ids "
            "FROM identity_checks WHERE passed=0"
        ).fetchall()
        if len(errors) != 3 or {(s.split("_")[0], p, r, d) for s, p, r, d, _, _ in errors} != expected:
            raise ValueError("Unexpected source discrepancy. Review the table rows before using this snapshot.")
        for *_, rule, ids in errors:
            for key in json.loads(ids):
                (flags,) = conn.execute("SELECT flags FROM facts WHERE id=?", (key,)).fetchone()
                if "identity_violation:" + rule not in json.loads(flags):
                    raise ValueError("Discrepant fact is not flagged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Create data/facts.db only if absent.")
    parser.add_argument("--ask", help="Ask a question against a temporary database.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir="data") as tmp:
        db = Path(tmp) / "tables.db"
        summary = build_fact_store(
            chunks_path=TABLES,
            scan_ocr_override=json.loads(SCAN.read_text()),
            db_path=db,
            mwg_q2_out_md=Path(tmp) / "repair.md",
        )
        audit(db)
        if (summary["total_facts"], summary["identity_checks_passed"], summary["identity_checks_total"]) != (
            1496,
            130,
            133,
        ):
            raise ValueError("The demo snapshot has changed. Reconcile the source tables.")
        print("1,496 facts · 130/133 checks passed · 3 documented exceptions retained")
        if args.ask:
            registry = EntityRegistry.from_sources(
                config_path=Path("config/entities.yaml"), chunks_path=TABLES, db_path=None
            )
            result = FactStoreRouter(db_path=db, registry=registry).route(args.ask)
            print(result.answer or "Chưa có dữ kiện đã kiểm chứng cho câu hỏi này.")
        if args.install:
            if any(Path(str(DEST) + s).exists() for s in ("-wal", "-shm", "-journal")):
                raise SystemExit("Existing SQLite sidecars found. Use a fresh clone.")
            try:
                os.link(db, DEST)
            except FileExistsError:
                raise SystemExit("Existing data/facts.db preserved. Run without --install.") from None
            print("Created data/facts.db")


if __name__ == "__main__":
    main()
