"""CLI builder to populate ``data/facts.db`` from ``data/processed/chunks.json``, apply
verified A2b scan repairs, run accounting identity checks, and compute per-file
``fact_store_enabled`` gate statuses.

Strictly read-only on ``data/raw/``, ``data/processed/chunks.json``, ``data/qdrant_db/``,
and ``data/ingest_manifest.json``. Never calls any LLM.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.facts.extractor import (
    DEFAULT_LINE_CODES_PATH,
    extract_facts_from_chunks,
    load_line_code_catalog,
)
from src.facts.identities import evaluate_identities
from src.facts.repair import MWG_Q2_OCR_JSON, MWG_Q2_REPAIRED_MD, apply_verified_repairs
from src.facts.schema import (
    DEFAULT_FACTS_DB_PATH,
    FactRecord,
    FileStatusRecord,
    IdentityCheckRecord,
    ParseLineAudit,
)
from src.facts.store import FactStore
from src.ingestion.parse_pdf import DEFAULT_OUTPUT_PATH, DEFAULT_RAW_DIR


def detect_scan_ocr_map(raw_dir: Path, source_files: set[str]) -> dict[str, bool]:
    """Classify each indexed PDF as text-layer (False) vs scan OCR (True) using ``inspect_pdf_text_layer``."""
    from src.ingestion.incremental_ingest import inspect_pdf_text_layer
    out: dict[str, bool] = {}
    for sf in sorted(source_files):
        pdf_path = raw_dir / sf
        if pdf_path.exists():
            out[sf] = bool(inspect_pdf_text_layer(pdf_path).is_weak_text_layer)
        else:
            out[sf] = False
    return out


def compute_file_statuses(
    *,
    source_files: set[str],
    company_by_file: dict[str, str],
    scan_map: dict[str, bool],
    facts: list[FactRecord],
    audits: list[ParseLineAudit],
    checks: list[IdentityCheckRecord],
) -> list[FileStatusRecord]:
    """Compute Gate A2 per-file parse/period/identity stats and ``fact_store_enabled`` policy.

    Gate A2 rules:
    - Text-layer files: ``fact_store_enabled=True`` when ``data_rows > 0``, ``parse_rate >= 0.95``,
      and ``period_end_rate >= 0.95``.
    - Scan OCR files: ``fact_store_enabled=True`` ONLY when ``parse_rate >= 0.90`` AND
      ``identity_total > 0`` AND ``identity_passed == identity_total`` (100% identities PASS);
      otherwise ``False`` (router falls back to RAG instead of refusing).
    """
    audits_by_file: dict[str, list[ParseLineAudit]] = defaultdict(list)
    for a in audits:
        audits_by_file[a.source_file].append(a)
    facts_by_file: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        facts_by_file[f.source_file].append(f)
    checks_by_file: dict[str, list[IdentityCheckRecord]] = defaultdict(list)
    for c in checks:
        checks_by_file[c.source_file].append(c)

    statuses: list[FileStatusRecord] = []
    for sf in sorted(source_files):
        is_ocr = bool(scan_map.get(sf, False))
        st = Counter(a.status for a in audits_by_file.get(sf, []))
        parsed_rows = st["parsed"] + st["flagged"]
        data_rows = parsed_rows + st["parse_error"]
        parse_rate = (parsed_rows / data_rows) if data_rows else 0.0

        f_list = facts_by_file.get(sf, [])
        tot_facts = len(f_list)
        with_pe = sum(1 for f in f_list if f.period_end is not None)
        pe_rate = (with_pe / tot_facts) if tot_facts else 0.0

        c_list = checks_by_file.get(sf, [])
        id_tot = len(c_list)
        id_pass = sum(1 for c in c_list if c.passed)
        id_rate = (id_pass / id_tot) if id_tot else 0.0

        if data_rows == 0:
            enabled = False
            reason = "no_primary_bctc_tables"
        elif not is_ocr:
            if parse_rate >= 0.95 and pe_rate >= 0.95:
                enabled = True
                reason = "text_layer_gate_pass"
            else:
                enabled = False
                reason = f"text_layer_below_95pct(parse={parse_rate:.3f},period={pe_rate:.3f})"
        else:
            if parse_rate >= 0.90 and id_tot > 0 and id_pass == id_tot:
                enabled = True
                reason = "scan_gate_pass(parse>=90%_and_identities_100%_pass)"
            else:
                enabled = False
                reasons: list[str] = []
                if parse_rate < 0.90:
                    reasons.append(f"parse={parse_rate * 100:.1f}%<90%")
                if id_tot == 0 or id_pass != id_tot:
                    reasons.append(f"identities={id_pass}/{id_tot}")
                reason = "scan_fallback_to_rag(" + ",".join(reasons) + ")"

        statuses.append(
            FileStatusRecord(
                source_file=sf,
                company=company_by_file.get(sf, sf),
                is_scan_ocr=is_ocr,
                data_rows=data_rows,
                parsed_rows=parsed_rows,
                parse_rate=round(parse_rate, 6),
                total_facts=tot_facts,
                facts_with_period_end=with_pe,
                period_end_rate=round(pe_rate, 6),
                identity_total=id_tot,
                identity_passed=id_pass,
                identity_pass_rate=round(id_rate, 6),
                fact_store_enabled=enabled,
                reason=reason,
            )
        )
    return statuses


def build_fact_store(
    *,
    chunks_path: Path = DEFAULT_OUTPUT_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    line_codes_path: Path = DEFAULT_LINE_CODES_PATH,
    db_path: Path | str = DEFAULT_FACTS_DB_PATH,
    scan_ocr_override: dict[str, bool] | None = None,
    enable_verified_repairs: bool = True,
    mwg_q2_ocr_json: Path = MWG_Q2_OCR_JSON,
    mwg_q2_out_md: Path = MWG_Q2_REPAIRED_MD,
) -> dict[str, Any]:
    """Extract facts, apply verified A2b repairs, evaluate identities, and persist to SQLite."""
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    source_files = {str(c["source_file"]) for c in chunks}
    company_by_file: dict[str, str] = {}
    for c in chunks:
        sf = str(c["source_file"])
        if sf not in company_by_file:
            company_by_file[sf] = str(c.get("company") or sf)

    scan_map = (
        dict(scan_ocr_override)
        if scan_ocr_override is not None
        else detect_scan_ocr_map(raw_dir, source_files)
    )
    catalog = load_line_code_catalog(line_codes_path)
    extracted = extract_facts_from_chunks(chunks, scan_ocr_by_file=scan_map, catalog=catalog)

    repair_summary = None
    if enable_verified_repairs:
        repair_summary = apply_verified_repairs(
            extracted.facts,
            extracted.parse_audits,
            catalog=catalog,
            mwg_q2_ocr_json=mwg_q2_ocr_json,
            mwg_q2_out_md=mwg_q2_out_md,
        )

    with FactStore(db_path) as store:
        store.clear_all()
        store.insert_facts(extracted.facts)
        checks = evaluate_identities(extracted.facts)
        # Persist violation flags onto involved facts WITHOUT altering or deleting numbers
        for chk in checks:
            if not chk.passed and chk.involved_fact_ids:
                store.append_flags(chk.involved_fact_ids, [f"identity_violation:{chk.rule_name}"])
        store.insert_identity_checks(checks)
        store.insert_parse_audits(extracted.parse_audits)

        file_statuses = compute_file_statuses(
            source_files=source_files,
            company_by_file=company_by_file,
            scan_map=scan_map,
            facts=extracted.facts,
            audits=extracted.parse_audits,
            checks=checks,
        )
        store.upsert_file_statuses(file_statuses)

    passed_checks = sum(1 for c in checks if c.passed)
    failed_checks = sum(1 for c in checks if not c.passed)
    flagged_facts = sum(1 for f in extracted.facts if f.flags)

    return {
        "db_path": str(db_path),
        "files_processed": len(source_files),
        "total_facts": len(extracted.facts),
        "flagged_facts": flagged_facts,
        "identity_checks_total": len(checks),
        "identity_checks_passed": passed_checks,
        "identity_checks_failed": failed_checks,
        "parse_audit_rows": len(extracted.parse_audits),
        "repair_summary": (
            {
                "ocr_repaired_count": repair_summary.ocr_repaired_count,
                "merged_rows_repaired": repair_summary.merged_rows_repaired,
                "transposed_pages_accepted": repair_summary.transposed_pages_accepted,
                "transposed_facts_added": repair_summary.transposed_facts_added,
                "transposed_identities": (
                    f"{repair_summary.transposed_identities_passed}/{repair_summary.transposed_identities_total}"
                ),
            }
            if repair_summary is not None
            else None
        ),
        "file_statuses": [
            {
                "source_file": s.source_file,
                "is_scan_ocr": s.is_scan_ocr,
                "parse_rate": round(s.parse_rate * 100.0, 1),
                "period_end_rate": round(s.period_end_rate * 100.0, 1),
                "identities": f"{s.identity_passed}/{s.identity_total}",
                "fact_store_enabled": s.fact_store_enabled,
                "reason": s.reason,
            }
            for s in file_statuses
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Xây dựng kho dữ kiện có cấu trúc SQLite data/facts.db.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--line-codes", type=Path, default=DEFAULT_LINE_CODES_PATH)
    parser.add_argument("--db", type=Path, default=DEFAULT_FACTS_DB_PATH)
    parser.add_argument("--no-repair", action="store_true", help="Tắt bước sửa chữa có kiểm chứng A2b.")
    args = parser.parse_args(argv)

    summary = build_fact_store(
        chunks_path=args.chunks,
        raw_dir=args.raw_dir,
        line_codes_path=args.line_codes,
        db_path=args.db,
        enable_verified_repairs=not args.no_repair,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
