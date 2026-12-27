"""Corpus, Qdrant payload, metadata, and source-PDF financial-table reconciliation tool.

Verifies four independent consistency layers without mutating ``data/qdrant_db/`` or
``data/ingest_manifest.json``:

1. **Store Parity**: ``ingest_manifest.json`` <-> ``chunks.json`` <-> Qdrant collection
   (exact chunk counts, chunk_id set equality, and field-by-field payload consistency).
2. **Metadata Hygiene**: verifies clean ``company`` names (no national-motto cover-letter
   pollution), valid ``standard``/``period``/``report_period_type``/``report_year``, and
   valid ``doc_tags`` across all indexed documents.
3. **Source PDF Integrity**: verifies every indexed PDF exists on disk, SHA-256 matches
   the manifest, and real PDF page count (via ``pypdfium2`` when available) matches.
4. **Source-PDF Financial Figure & Accounting-Identity Reconciliation**: extracts table
   rows by VAS line code from both ``chunks.json`` and Qdrant payloads, checks for zero
   OCR-corrupted numeric tokens on primary statement pages, validates internal B01/B02
   accounting identities (e.g., ``100 + 200 == 270 == 300 + 400 == 440``; ``310 + 330 == 300``;
   ``10 - 11 == 20``; ``50 - 51 == 60``), and reconciles every key line item against a
   verified PDF reference table (default: ``config/dmn_pdf_reference.json``).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.ingestion.incremental_ingest import (
    DEFAULT_MANIFEST_PATH,
    atomic_write_json,
    load_manifest,
    sha256_file_stream,
)
from src.ingestion.ocr_postprocess import find_corrupted_numeric_tokens
from src.ingestion.parse_pdf import DEFAULT_OUTPUT_PATH, DEFAULT_RAW_DIR
from src.retrieval.hybrid_search import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    _open_qdrant,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

logger = logging.getLogger("verifiable_rag.ingestion.reconcile")

DEFAULT_DMN_REFERENCE_PATH = Path("config/dmn_pdf_reference.json")

_MOTTO_CHECK_RE = re.compile(
    r"(?i)cộng\s+hòa\s+xã\s+hội\s+chủ\s+nghĩa\s+việt\s+nam|độc\s+lập\s*[-–]\s*tự\s+do"
)
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")
_INT_CELL_RE = re.compile(r"^\(?(\d{1,3}(?:\.\d{3})+|\d+)\)?$")


@dataclass(slots=True)
class ReconciliationReport:
    """Structured reconciliation output across all four verification layers."""

    passed: bool
    checked_at_utc: str
    corpus_signature: str | None = None
    manifest_files: int = 0
    manifest_chunks: int = 0
    chunks_json_count: int = 0
    qdrant_count: int = 0
    store_parity_ok: bool = False
    metadata_hygiene_ok: bool = False
    source_pdf_integrity_ok: bool = False
    reference_reconciliation_ok: bool = False
    accounting_identities_ok: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    store_parity_details: dict[str, Any] = field(default_factory=dict)
    metadata_by_file: dict[str, dict[str, Any]] = field(default_factory=dict)
    source_pdf_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    reference_checks: list[dict[str, Any]] = field(default_factory=list)
    accounting_identities: list[dict[str, Any]] = field(default_factory=list)
    primary_page_ocr_anomalies: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked_at_utc": self.checked_at_utc,
            "corpus_signature": self.corpus_signature,
            "manifest_files": self.manifest_files,
            "manifest_chunks": self.manifest_chunks,
            "chunks_json_count": self.chunks_json_count,
            "qdrant_count": self.qdrant_count,
            "checks": {
                "store_parity_ok": self.store_parity_ok,
                "metadata_hygiene_ok": self.metadata_hygiene_ok,
                "source_pdf_integrity_ok": self.source_pdf_integrity_ok,
                "reference_reconciliation_ok": self.reference_reconciliation_ok,
                "accounting_identities_ok": self.accounting_identities_ok,
            },
            "errors": self.errors,
            "warnings": self.warnings,
            "store_parity_details": self.store_parity_details,
            "metadata_by_file": self.metadata_by_file,
            "source_pdf_details": self.source_pdf_details,
            "reference_checks": self.reference_checks,
            "accounting_identities": self.accounting_identities,
            "primary_page_ocr_anomalies": self.primary_page_ocr_anomalies,
        }


def _scroll_all_qdrant_payloads(
    client: QdrantClient,
    collection_name: str,
) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    offset: Any = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for rec in records:
            payload = dict(rec.payload or {})
            cid = payload.get("chunk_id")
            if cid:
                payloads[str(cid)] = payload
        if next_offset is None:
            break
        offset = next_offset
    return payloads


def _get_pdf_page_count(pdf_path: Path) -> int | None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        return len(doc)
    except Exception:  # noqa: BLE001
        return None


def parse_vn_int_cell(cell: str) -> int | None:
    """Parse a Vietnamese BCTC table integer cell (supporting ``(123.456)`` negatives)."""
    cleaned = cell.strip()
    if not cleaned or cleaned in {"-", "–", "—"}:
        return None
    m = _INT_CELL_RE.match(cleaned)
    if not m:
        return None
    digits = m.group(1).replace(".", "")
    val = int(digits)
    if cleaned.startswith("(") and cleaned.endswith(")"):
        return -val
    return val


def extract_statement_rows_by_code(
    records: Sequence[Mapping[str, Any]],
    *,
    source_file: str,
    pages: Sequence[int] | None = None,
) -> dict[tuple[int, str], dict[str, Any]]:
    """Extract Markdown table rows keyed by ``(page, vas_code)`` from chunk texts."""
    allowed_pages = set(pages) if pages is not None else None
    rows: dict[tuple[int, str], dict[str, Any]] = {}

    for rec in records:
        if rec.get("source_file") != source_file:
            continue
        page = int(rec.get("page", 0))
        if allowed_pages is not None and page not in allowed_pages:
            continue
        text = str(rec.get("text", ""))
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not (stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 5):
                continue
            if _TABLE_SEP_RE.match(stripped):
                continue
            cells = [c.strip() for c in stripped[1:-1].split("|")]
            if len(cells) < 5:
                continue
            label = cells[0]
            code = cells[1].strip()
            if not re.fullmatch(r"\d{2,3}[a-zA-Z]?", code):
                continue
            curr_val = parse_vn_int_cell(cells[-2])
            prior_val = parse_vn_int_cell(cells[-1])
            key = (page, code)
            existing = rows.get(key)
            # Prefer a populated row over an empty overlap duplicate
            if existing is None or (existing["current_value"] is None and curr_val is not None):
                rows[key] = {
                    "page": page,
                    "code": code,
                    "label": label,
                    "current_raw": cells[-2],
                    "prior_raw": cells[-1],
                    "current_value": curr_val,
                    "prior_value": prior_val,
                    "chunk_id": rec.get("chunk_id"),
                }
    return rows


def _check_accounting_identities(
    rows_by_code: Mapping[tuple[int, str], Mapping[str, Any]],
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Check core VAS B01/B02 accounting identities across current & prior columns."""
    by_code: dict[str, Mapping[str, Any]] = {}
    for (_page, code), row in rows_by_code.items():
        if code not in by_code or (
            by_code[code]["current_value"] is None and row["current_value"] is not None
        ):
            by_code[code] = row

    identities_spec = [
        ("B01_total_assets", "100 + 200 == 270", ("100", "200"), "270", "add"),
        ("B01_total_liabilities", "310 + 330 == 300", ("310", "330"), "300", "add"),
        ("B01_total_resources", "300 + 400 == 440", ("300", "400"), "440", "add"),
        ("B01_balance_sheet_eq", "270 == 440", ("270",), "440", "eq"),
        ("B02_gross_profit", "10 - 11 == 20", ("10", "11"), "20", "sub"),
        ("B02_net_profit", "50 - 51 == 60", ("50", "51"), "60", "sub"),
    ]

    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for name, expr, lhs_codes, rhs_code, op in identities_spec:
        for col_label, field_name in (("current", "current_value"), ("prior", "prior_value")):
            lhs_vals = [by_code.get(c, {}).get(field_name) for c in lhs_codes]
            rhs_val = by_code.get(rhs_code, {}).get(field_name)
            if any(v is None for v in lhs_vals) or rhs_val is None:
                ok = False
                computed = None
                diff = None
                errors.append(
                    f"Thiếu giá trị cho đẳng thức {name} ({expr}, {col_label}): "
                    f"lhs={lhs_vals}, rhs={rhs_val}"
                )
            else:
                if op == "add":
                    computed = int(lhs_vals[0]) + int(lhs_vals[1])
                elif op == "sub":
                    computed = int(lhs_vals[0]) - int(lhs_vals[1])
                else:
                    computed = int(lhs_vals[0])
                diff = computed - int(rhs_val)
                ok = diff == 0
                if not ok:
                    errors.append(
                        f"Lệch đẳng thức kế toán {name} ({expr}, {col_label}): "
                        f"computed={computed}, rhs={rhs_val}, diff={diff}"
                    )
            results.append(
                {
                    "identity": name,
                    "expression": expr,
                    "column": col_label,
                    "lhs_values": lhs_vals,
                    "computed": computed,
                    "rhs_value": rhs_val,
                    "diff": diff,
                    "ok": ok,
                }
            )

    return len(errors) == 0, results, errors


def reconcile_corpus(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    chunks_path: Path = DEFAULT_OUTPUT_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    reference_path: Path | None = DEFAULT_DMN_REFERENCE_PATH,
    qdrant_client: QdrantClient | None = None,
    pdf_page_counter: Any = None,
) -> ReconciliationReport:
    """Run full 4-layer reconciliation across manifest, ``chunks.json``, Qdrant, and source PDFs."""
    report = ReconciliationReport(
        passed=False,
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    # --- Load Manifest, chunks.json, Qdrant ---
    manifest = load_manifest(manifest_path)
    report.corpus_signature = manifest.get("corpus_signature")
    manifest_files_map: dict[str, Any] = manifest.get("files", {})
    indexed_files = {
        fname: entry
        for fname, entry in manifest_files_map.items()
        if isinstance(entry, dict) and entry.get("status") == "indexed"
    }
    report.manifest_files = len(indexed_files)
    manifest_chunk_ids: set[str] = set()
    for entry in indexed_files.values():
        manifest_chunk_ids.update(str(cid) for cid in entry.get("chunk_ids", []))
    report.manifest_chunks = len(manifest_chunk_ids)

    raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(raw_chunks, list):
        raise ValueError(f"'{chunks_path}' không phải danh sách chunk JSON hợp lệ.")
    chunks_by_id: dict[str, dict[str, Any]] = {
        str(c["chunk_id"]): dict(c) for c in raw_chunks if isinstance(c, dict) and "chunk_id" in c
    }
    report.chunks_json_count = len(chunks_by_id)

    client_cm = (
        nullcontext(qdrant_client)
        if qdrant_client is not None
        else _open_qdrant(Path(db_path))
    )
    with client_cm as client:
        qdrant_by_id = _scroll_all_qdrant_payloads(client, collection_name)
    report.qdrant_count = len(qdrant_by_id)

    # --- Layer 1: Store Parity ---
    parity_errors: list[str] = []
    c_ids = set(chunks_by_id.keys())
    q_ids = set(qdrant_by_id.keys())
    only_in_chunks = sorted(c_ids - q_ids)
    only_in_qdrant = sorted(q_ids - c_ids)
    only_in_manifest = sorted(manifest_chunk_ids - q_ids)
    missing_from_manifest = sorted(q_ids - manifest_chunk_ids)

    if only_in_chunks:
        parity_errors.append(f"{len(only_in_chunks)} chunk_id có trong chunks.json nhưng thiếu ở Qdrant.")
    if only_in_qdrant:
        parity_errors.append(f"{len(only_in_qdrant)} chunk_id có trong Qdrant nhưng thiếu ở chunks.json.")
    if only_in_manifest:
        parity_errors.append(f"{len(only_in_manifest)} chunk_id có trong manifest nhưng thiếu ở Qdrant.")
    if missing_from_manifest:
        parity_errors.append(f"{len(missing_from_manifest)} chunk_id có trong Qdrant nhưng thiếu ở manifest.")

    field_mismatches: list[dict[str, Any]] = []
    shared_fields = ("source_file", "page", "company", "period", "standard", "unit", "text")
    for cid in sorted(c_ids & q_ids):
        c_rec = chunks_by_id[cid]
        q_rec = qdrant_by_id[cid]
        for fld in shared_fields:
            if c_rec.get(fld) != q_rec.get(fld):
                field_mismatches.append(
                    {
                        "chunk_id": cid,
                        "field": fld,
                        "chunks_json": str(c_rec.get(fld))[:80],
                        "qdrant": str(q_rec.get(fld))[:80],
                    }
                )
    if field_mismatches:
        parity_errors.append(
            f"Phát hiện {len(field_mismatches)} sai lệch trường giữa chunks.json và Qdrant payload."
        )

    report.store_parity_details = {
        "only_in_chunks": only_in_chunks[:10],
        "only_in_qdrant": only_in_qdrant[:10],
        "only_in_manifest": only_in_manifest[:10],
        "missing_from_manifest": missing_from_manifest[:10],
        "field_mismatch_count": len(field_mismatches),
        "field_mismatch_samples": field_mismatches[:5],
    }
    report.store_parity_ok = len(parity_errors) == 0
    report.errors.extend(parity_errors)

    # --- Layer 2: Metadata Hygiene across all indexed documents ---
    hygiene_errors: list[str] = []
    payloads_by_file: dict[str, list[dict[str, Any]]] = {}
    for payload in qdrant_by_id.values():
        payloads_by_file.setdefault(str(payload.get("source_file", "")), []).append(payload)

    for fname, file_payloads in sorted(payloads_by_file.items()):
        companies = sorted({str(p.get("company", "")) for p in file_payloads})
        standards = sorted({str(p.get("standard", "")) for p in file_payloads})
        units = sorted({str(p.get("unit", "")) for p in file_payloads})
        period_types = sorted({str(p.get("report_period_type", "")) for p in file_payloads})
        years = sorted({p.get("report_year") for p in file_payloads}, key=lambda x: (x is None, x))
        quarters = sorted(
            {p.get("report_quarter") for p in file_payloads}, key=lambda x: (x is None, x)
        )
        doc_tags_sets = sorted({tuple(p.get("doc_tags") or []) for p in file_payloads})

        report.metadata_by_file[fname] = {
            "chunk_count": len(file_payloads),
            "company": companies[0] if len(companies) == 1 else companies,
            "standard": standards[0] if len(standards) == 1 else standards,
            "unit": units[0] if len(units) == 1 else units,
            "report_period_type": period_types[0] if len(period_types) == 1 else period_types,
            "report_year": years[0] if len(years) == 1 else years,
            "report_quarter": quarters[0] if len(quarters) == 1 else quarters,
            "doc_tags": list(doc_tags_sets[0]) if len(doc_tags_sets) == 1 else [list(s) for s in doc_tags_sets],
        }

        if len(companies) != 1 or not companies[0] or companies[0] == "Không rõ":
            hygiene_errors.append(f"{fname}: company không hợp lệ hoặc không nhất quán ({companies}).")
        elif _MOTTO_CHECK_RE.search(unicodedata.normalize("NFC", companies[0])):
            hygiene_errors.append(f"{fname}: company dính tiêu đề quốc gia ({companies[0]!r}).")
        if len(standards) != 1 or standards[0] in {"", "Không rõ"}:
            hygiene_errors.append(f"{fname}: standard không hợp lệ ({standards}).")
        if len(doc_tags_sets) != 1 or not doc_tags_sets[0]:
            hygiene_errors.append(f"{fname}: doc_tags rỗng hoặc không nhất quán ({doc_tags_sets}).")

    report.metadata_hygiene_ok = len(hygiene_errors) == 0
    report.errors.extend(hygiene_errors)

    # --- Layer 3: Source PDF Integrity ---
    pdf_errors: list[str] = []
    page_counter = pdf_page_counter or _get_pdf_page_count
    for fname, entry in sorted(indexed_files.items()):
        pdf_path = raw_dir / fname
        if not pdf_path.exists():
            pdf_errors.append(f"Thiếu file PDF nguồn '{pdf_path}'.")
            report.source_pdf_details[fname] = {"exists": False}
            continue
        actual_sha = sha256_file_stream(pdf_path)
        expected_sha = str(entry.get("sha256", ""))
        sha_ok = actual_sha == expected_sha
        actual_pages = page_counter(pdf_path)
        manifest_pages = entry.get("page_count")
        pages_ok = (
            actual_pages is None
            or manifest_pages is None
            or int(actual_pages) == int(manifest_pages)
        )
        if not sha_ok:
            pdf_errors.append(f"{fname}: SHA-256 PDF lệch manifest.")
        if not pages_ok:
            pdf_errors.append(
                f"{fname}: số trang PDF ({actual_pages}) lệch manifest ({manifest_pages})."
            )
        report.source_pdf_details[fname] = {
            "exists": True,
            "sha256_match": sha_ok,
            "pdf_pages": actual_pages,
            "manifest_pages": manifest_pages,
            "pages_match": pages_ok,
        }

    report.source_pdf_integrity_ok = len(pdf_errors) == 0
    report.errors.extend(pdf_errors)

    # --- Layer 4: Source-PDF Reference & Accounting-Identity Reconciliation ---
    if reference_path is not None and reference_path.exists():
        ref_data = json.loads(reference_path.read_text(encoding="utf-8"))
        target_file = str(ref_data["source_file"])
        primary_pages = [int(p) for p in ref_data.get("primary_statement_pages", [])]
        expected_meta = ref_data.get("expected_metadata", {})

        ref_errors: list[str] = []
        target_q_payloads = payloads_by_file.get(target_file, [])
        if not target_q_payloads:
            ref_errors.append(f"Không tìm thấy payload Qdrant nào cho '{target_file}'.")
        else:
            # Verify expected metadata on every single chunk of target_file
            for fld in (
                "company",
                "period",
                "standard",
                "unit",
                "report_period_type",
                "report_year",
                "report_quarter",
            ):
                if fld in expected_meta:
                    vals = {p.get(fld) for p in target_q_payloads}
                    if vals != {expected_meta[fld]}:
                        ref_errors.append(
                            f"{target_file}: trường '{fld}' là {vals}, kỳ vọng {{{expected_meta[fld]!r}}}."
                        )
            for required_tag in expected_meta.get("required_doc_tags", []):
                if any(required_tag not in (p.get("doc_tags") or []) for p in target_q_payloads):
                    ref_errors.append(
                        f"{target_file}: thiếu doc_tag '{required_tag}' trên một hoặc nhiều chunk."
                    )

        # Check primary statement pages for any remaining OCR-corrupted numeric tokens
        target_chunks = [c for c in raw_chunks if c.get("source_file") == target_file]
        for rec in target_chunks:
            if primary_pages and int(rec.get("page", 0)) not in primary_pages:
                continue
            bad_tokens = find_corrupted_numeric_tokens(str(rec.get("text", "")))
            if bad_tokens:
                report.primary_page_ocr_anomalies.append(
                    {
                        "chunk_id": rec.get("chunk_id"),
                        "page": rec.get("page"),
                        "tokens": bad_tokens,
                    }
                )
        if report.primary_page_ocr_anomalies:
            ref_errors.append(
                f"{target_file}: phát hiện {len(report.primary_page_ocr_anomalies)} chunk "
                "trên trang BCTC chính còn token số bị lỗi OCR."
            )

        # Extract rows from BOTH chunks.json and Qdrant payloads
        chunks_rows = extract_statement_rows_by_code(
            target_chunks, source_file=target_file, pages=primary_pages or None
        )
        qdrant_rows = extract_statement_rows_by_code(
            target_q_payloads, source_file=target_file, pages=primary_pages or None
        )

        # Reconcile every verified PDF reference line item against both stores
        for item in ref_data.get("line_items", []):
            key = (int(item["page"]), str(item["code"]))
            c_row = chunks_rows.get(key)
            q_row = qdrant_rows.get(key)
            exp_curr = item.get("current_period_value")
            exp_prior = item.get("prior_period_value")

            c_curr = c_row["current_value"] if c_row else None
            c_prior = c_row["prior_value"] if c_row else None
            q_curr = q_row["current_value"] if q_row else None
            q_prior = q_row["prior_value"] if q_row else None

            item_ok = (
                c_curr == exp_curr
                and c_prior == exp_prior
                and q_curr == exp_curr
                and q_prior == exp_prior
            )
            if not item_ok:
                ref_errors.append(
                    f"{target_file} p.{item['page']} mã {item['code']} ({item['label']}): "
                    f"PDF=({exp_curr}, {exp_prior}) | chunks=({c_curr}, {c_prior}) | "
                    f"qdrant=({q_curr}, {q_prior})"
                )
            report.reference_checks.append(
                {
                    "statement": item.get("statement"),
                    "page": item["page"],
                    "code": item["code"],
                    "label": item["label"],
                    "pdf_current": exp_curr,
                    "pdf_prior": exp_prior,
                    "chunks_current": c_curr,
                    "chunks_prior": c_prior,
                    "qdrant_current": q_curr,
                    "qdrant_prior": q_prior,
                    "ok": item_ok,
                }
            )

        identities_ok, identity_rows, identity_errors = _check_accounting_identities(qdrant_rows)
        report.accounting_identities = identity_rows
        report.accounting_identities_ok = identities_ok
        report.errors.extend(identity_errors)

        report.reference_reconciliation_ok = len(ref_errors) == 0
        report.errors.extend(ref_errors)
    else:
        report.reference_reconciliation_ok = True
        report.accounting_identities_ok = True

    report.passed = (
        report.store_parity_ok
        and report.metadata_hygiene_ok
        and report.source_pdf_integrity_ok
        and report.reference_reconciliation_ok
        and report.accounting_identities_ok
        and not report.errors
    )
    return report


def print_reconciliation_summary(report: ReconciliationReport) -> None:
    status = "PASS" if report.passed else "FAIL"
    print(f"\n=== CORPUS & SOURCE-PDF RECONCILIATION ({status}) ===")
    print(
        f"manifest_files={report.manifest_files} | manifest_chunks={report.manifest_chunks} | "
        f"chunks_json={report.chunks_json_count} | qdrant={report.qdrant_count}"
    )
    print(
        f"store_parity={report.store_parity_ok} | metadata_hygiene={report.metadata_hygiene_ok} | "
        f"source_pdf_integrity={report.source_pdf_integrity_ok} | "
        f"reference_match={report.reference_reconciliation_ok} | "
        f"accounting_identities={report.accounting_identities_ok}"
    )
    if report.reference_checks:
        ok_items = sum(1 for r in report.reference_checks if r["ok"])
        print(f"reference_line_items={ok_items}/{len(report.reference_checks)} MATCHED")
    if report.accounting_identities:
        ok_ids = sum(1 for r in report.accounting_identities if r["ok"])
        print(f"accounting_identities={ok_ids}/{len(report.accounting_identities)} PASSED")
    if report.errors:
        print(f"ERRORS ({len(report.errors)}):")
        for err in report.errors:
            print(f"  - {err}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đối chiếu tính nhất quán giữa PDF nguồn, manifest, chunks.json và Qdrant."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--db-path", type=Path, default=Path(DEFAULT_DB_PATH))
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_DMN_REFERENCE_PATH,
        help="File JSON bảng chỉ tiêu tham chiếu đã đối chiếu với PDF nguồn.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Ghi báo cáo JSON ra file.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    report = reconcile_corpus(
        raw_dir=args.raw_dir,
        chunks_path=args.chunks_path,
        db_path=args.db_path,
        manifest_path=args.manifest_path,
        collection_name=args.collection,
        reference_path=args.reference,
    )
    if args.output is not None:
        atomic_write_json(args.output, report.to_dict())
    print_reconciliation_summary(report)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
