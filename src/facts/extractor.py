"""Structured VAS & IFRS financial fact extractor from Markdown table chunks.

Reads chunked BCTC tables (``data/processed/chunks.json``), classifies primary statement
pages via ``statement_classifier``, resolves table headers strictly via ``header_parser``,
maps VAS codes & controlled IFRS labels via ``config/line_codes.yaml``, converts currency
units & accounting parentheses to signed integer VND, and records every parse error
honestly WITHOUT mutating or inventing numbers.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from src.facts.header_parser import (
    PagePeriodContext,
    TableLayout,
    extract_page_period_context,
    parse_table_header,
)
from src.facts.schema import FactRecord, ParseLineAudit
from src.facts.statement_classifier import classify_document_pages, strip_diacritics

DEFAULT_LINE_CODES_PATH = Path("config/line_codes.yaml")

UNIT_MULTIPLIERS: dict[str, int] = {
    "VND": 1,
    "Nghìn VND": 1_000,
    "Triệu VND": 1_000_000,
    "Tỷ VND": 1_000_000_000,
}

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_VAS_CODE_SINGLE_RE = re.compile(r"^(?:(?:ma\s+so|ma|so)\s+)?(\d{2,3}[ab]?)$", re.IGNORECASE)
_VAS_CODE_MULTI_RE = re.compile(r"\b(\d{2,3}[ab]?)\b", re.IGNORECASE)

# Strictly valid accounting number formats: 1.234.567, (1.234.567), -1.234.567, 303, 123.45
_VN_INT_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$|^\d+$")
_EN_INT_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_VN_DEC_RE = re.compile(r"^\d{1,3}(?:\.\d{3})*,\d{1,4}$")
_EN_DEC_RE = re.compile(r"^\d{1,3}(?:,\d{3})*\.\d{1,4}$")
_NON_ASCII_GARBAGE_RE = re.compile(r"[^\d.,()\-\s]")


@dataclass(slots=True)
class LineCodeCatalog:
    """Loaded VAS code & controlled IFRS label taxonomy from ``config/line_codes.yaml``."""

    vas_codes: dict[str, dict[str, dict[str, str]]]
    ifrs_labels: dict[str, dict[str, dict[str, str]]]
    default_equity_code: str = "400"
    _vas_label_to_code: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for stmt, mapping in self.vas_codes.items():
            rev: dict[str, str] = {}
            for code, entry in mapping.items():
                norm_vi = strip_diacritics(entry.get("display_vi", ""))
                if norm_vi and norm_vi not in rev:
                    rev[norm_vi] = code
            self._vas_label_to_code[stmt] = rev

    def resolve_vas(self, statement: str, line_code: str) -> str | None:
        entry = self.vas_codes.get(statement, {}).get(line_code)
        return entry.get("label_norm") if entry else None

    def infer_vas_code_from_label(self, statement: str, label_raw: str) -> str | None:
        """Infer VAS total/line code ONLY on exact normalized label match (e.g. SVC p.5 TỔNG CỘNG TÀI SẢN)."""
        norm = _clean_label_for_match(label_raw)
        rev = self._vas_label_to_code.get(statement, {})
        if norm in rev:
            return rev[norm]
        # Handle canonical exact total aliases
        if statement == "B01":
            if norm in {"tong cong tai san", "tong tai san"}:
                return "270"
            if norm in {"tong cong nguon von", "tong nguon von"}:
                return "440"
            if norm == "loi the thuong mai":
                return "269"
        return None

    def resolve_ifrs(
        self,
        statement: str,
        label_raw: str,
        section: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Resolve ``(line_code, label_norm)`` from controlled IFRS label dictionary."""
        norm = _clean_label_for_match(label_raw)
        table = self.ifrs_labels.get(statement, {})
        if section:
            scoped = table.get(f"{section}::{norm}")
            if scoped:
                return scoped.get("line_code"), scoped.get("label_norm")
        entry = table.get(norm)
        if entry:
            return entry.get("line_code"), entry.get("label_norm")
        return None, None


def load_line_code_catalog(path: Path = DEFAULT_LINE_CODES_PATH) -> LineCodeCatalog:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    conv = raw.get("conventions") or {}
    return LineCodeCatalog(
        vas_codes=raw.get("vas_codes") or {},
        ifrs_labels=raw.get("ifrs_labels") or {},
        default_equity_code=str(conv.get("default_equity_code", "400")),
    )


def _clean_label_for_match(label: str) -> str:
    norm = strip_diacritics(label)
    # Strip leading Roman/Arabic numbering ("I.", "1.", "A.", "II.", "-")
    norm = re.sub(r"^(?:[ivx]+\.|[a-z]\.|[0-9]+\.|\-)\s*", "", norm).strip()
    norm = re.sub(r"\s+", " ", norm)
    return norm


def _split_md_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


@dataclass(frozen=True, slots=True)
class ParsedMoneyCell:
    """Result of parsing one numeric cell without modifying or guessing corrupted OCR values."""

    status: str  # value | empty | error
    value_vnd: int | None = None
    error_type: str | None = None
    detail: str = ""
    flags: tuple[str, ...] = ()


def parse_money_cell(
    raw_cell: str,
    *,
    unit_raw: str | None = "VND",
    is_eps: bool = False,
) -> ParsedMoneyCell:
    """Parse an accounting cell into signed integer VND (parentheses -> negative), never repairing OCR."""
    s = raw_cell.strip()
    if not s or s in {"-", "–", "—", "−", "0", "(0)", "(-)"}:
        if s in {"0", "(0)"}:
            return ParsedMoneyCell(status="value", value_vnd=0)
        return ParsedMoneyCell(status="empty")

    # Detect multiple separate values mashed into a single cell (e.g. "225.938.746.851 (302.664.445.477)" or "... / ...")
    if "/" in s:
        return ParsedMoneyCell(
            status="error",
            error_type="merged_multi_value_cell",
            detail=f"Ô chứa dấu '/' ghép nhiều giá trị: '{s[:60]}'",
        )
    parts_ws = s.split()
    if len(parts_ws) >= 2:
        # Check if multiple numeric tokens or OCR garbage + text got fused in one cell
        if _NON_ASCII_GARBAGE_RE.search(s):
            return ParsedMoneyCell(
                status="error",
                error_type="ocr_corrupted_number",
                detail=f"Ô số chứa ký tự rác OCR: '{s[:60]}'",
            )
        return ParsedMoneyCell(
            status="error",
            error_type="merged_multi_value_cell",
            detail=f"Ô chứa nhiều số/chuỗi tách khoảng trắng: '{s[:60]}'",
        )

    # Reject any OCR garbage characters (e.g., ćł, Ął, šŚ, :, °, Ż, ¿)
    if _NON_ASCII_GARBAGE_RE.search(s):
        return ParsedMoneyCell(
            status="error",
            error_type="ocr_corrupted_number",
            detail=f"Ô số chứa ký tự không hợp lệ/OCR: '{s[:60]}'",
        )

    negative = False
    core = s
    if core.startswith("(") and core.endswith(")"):
        negative = True
        core = core[1:-1].strip()
    elif core.startswith("-"):
        negative = True
        core = core[1:].strip()
    elif "(" in core or ")" in core:
        return ParsedMoneyCell(
            status="error",
            error_type="ocr_corrupted_number",
            detail=f"Dấu ngoặc không cân xứng: '{s[:60]}'",
        )

    if not core:
        return ParsedMoneyCell(status="empty")

    dec_val: Decimal | None = None
    if _VN_INT_RE.fullmatch(core):
        dec_val = Decimal(core.replace(".", ""))
    elif _EN_INT_RE.fullmatch(core):
        dec_val = Decimal(core.replace(",", ""))
    elif _VN_DEC_RE.fullmatch(core):
        dec_val = Decimal(core.replace(".", "").replace(",", "."))
    elif _EN_DEC_RE.fullmatch(core):
        dec_val = Decimal(core.replace(",", ""))
    else:
        return ParsedMoneyCell(
            status="error",
            error_type="ocr_corrupted_number",
            detail=f"Định dạng số không hợp lệ: '{s[:60]}'",
        )

    flags: list[str] = []
    if is_eps:
        mult = 1
        if unit_raw and unit_raw != "VND":
            flags.append("eps_unit_override_vnd")
    else:
        mult = UNIT_MULTIPLIERS.get(unit_raw or "VND", 1)
        if unit_raw and unit_raw not in UNIT_MULTIPLIERS:
            flags.append("unit_unrecognized_assumed_1")

    try:
        scaled = dec_val * Decimal(mult)
        int_val = int(scaled.to_integral_value())
    except InvalidOperation:
        return ParsedMoneyCell(
            status="error",
            error_type="ocr_corrupted_number",
            detail=f"Lỗi chuyển đổi Decimal: '{s[:60]}'",
        )

    if negative:
        int_val = -abs(int_val)
    return ParsedMoneyCell(status="value", value_vnd=int_val, flags=tuple(flags))


@dataclass(slots=True)
class _RawTableRow:
    chunk_id: str
    raw_line: str
    cells: list[str]


@dataclass(slots=True)
class _ReconstructedTable:
    header_row: _RawTableRow
    data_rows: list[_RawTableRow]


def _is_overlap_partial_suffix(prev_cells: Sequence[str], cur_cells: Sequence[str]) -> bool:
    """Return True when ``cur_cells`` is a truncated chunk-overlap suffix of ``prev_cells``."""
    if not prev_cells or not cur_cells or len(cur_cells) >= len(prev_cells):
        return False
    tail = prev_cells[-len(cur_cells) :]
    return [c.strip() for c in cur_cells] == [c.strip() for c in tail]


def _reconstruct_page_tables(page_chunks: Sequence[Mapping[str, Any]]) -> list[_ReconstructedTable]:
    """Reconstruct unified Markdown tables on a page, deduplicating chunk-overlap rows & repeated headers."""
    tables: list[_ReconstructedTable] = []
    current_table: _ReconstructedTable | None = None
    last_full_cells: list[str] | None = None

    for ch in page_chunks:
        chunk_id = str(ch["chunk_id"])
        lines = str(ch["text"]).splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            if not _TABLE_LINE_RE.match(line):
                i += 1
                continue

            # Check if this line + next line starts a table header ("|...| \n |---|")
            if i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
                hdr_cells = _split_md_cells(line)
                hdr_row = _RawTableRow(chunk_id=chunk_id, raw_line=line.strip(), cells=hdr_cells)
                # Merge with active table if identical header (or same column count repeated blank header)
                if current_table is not None and current_table.header_row.cells == hdr_cells:
                    i += 2
                    continue
                current_table = _ReconstructedTable(header_row=hdr_row, data_rows=[])
                tables.append(current_table)
                i += 2
                continue

            if _TABLE_SEP_RE.match(line):
                i += 1
                continue

            cells = _split_md_cells(line)
            if current_table is None:
                # Truncated fragment at start of page/chunk without preceding header
                i += 1
                continue

            # Deduplicate exact chunk-overlap repeats and partial suffix lines at chunk boundaries
            if last_full_cells is not None:
                if cells == last_full_cells:
                    i += 1
                    continue
                if _is_overlap_partial_suffix(last_full_cells, cells):
                    i += 1
                    continue
            # Also check exact duplicate anywhere in the last 3 rows of this table (overlap window)
            if any(prev.cells == cells for prev in current_table.data_rows[-3:]):
                i += 1
                continue
            # Skip repeated header line appearing mid-table
            if cells == current_table.header_row.cells:
                i += 1
                continue

            current_table.data_rows.append(
                _RawTableRow(chunk_id=chunk_id, raw_line=line.strip(), cells=cells)
            )
            if len(cells) == len(current_table.header_row.cells):
                last_full_cells = cells
            i += 1

    return tables


def _is_signature_or_footer_row(cells: Sequence[str]) -> bool:
    """Detect non-financial signatory footer rows, mid-table headers, or column-index rows (1|2|3|4|5)."""
    non_empty = [c.strip() for c in cells if c.strip()]
    if not non_empty:
        return True
    # Pure column-numbering rows like "| | 1 | 2 | 3 | 4 | 5 |"
    if len(non_empty) >= 3 and all(re.fullmatch(r"\d{1,2}", c) for c in non_empty):
        nums = [int(c) for c in non_empty]
        if nums == list(range(nums[0], nums[0] + len(nums))):
            return True
    norm = strip_diacritics(" ".join(non_empty))
    # Mid-table repeated column header (e.g. ITC p.3 "NGUỒN VỐN | Mã số | Thuyết minh | SỐ CUỐI KỲ | SỐ ĐẦU NĂM")
    if (
        "ma so" in norm
        and any(k in norm for k in ("thuyet minh", "so cuoi ky", "so dau nam", "nguon von", "tai san"))
        and not re.search(r"\d{1,3}(?:\.\d{3}){2,}", norm)
    ):
        return True
    sig_cues = ("nguoi lap", "ke toan truong", "giam doc tai chinh", "tong giam doc", "chu ky")
    return any(cue in norm for cue in sig_cues) and not re.search(r"\d{1,3}(?:\.\d{3}){2,}", norm)


def _update_ifrs_section(statement: str, label_raw: str, current_section: str | None) -> str | None:
    norm = _clean_label_for_match(label_raw)
    if statement == "IFRS_BS":
        if norm == "tai san ngan han":
            return "current_assets"
        if norm == "tai san dai han":
            return "non_current_assets"
        if norm == "no ngan han":
            return "current_liabilities"
        if norm == "no dai han":
            return "non_current_liabilities"
        if norm == "von chu so huu":
            return "equity"
    elif statement == "IFRS_IS":
        if "loi nhuan thuan phan bo cho" in norm:
            return "profit_alloc"
        if "tong cac nhom thu nhap phan bo cho" in norm or "tong thu nhap toan dien phan bo cho" in norm:
            return "oci_alloc"
        if norm.startswith("bao cao lai lo"):
            return "pnl"
        if norm.startswith("bao cao thu nhap toan dien"):
            return "oci"
        if "lai tren co phieu" in norm:
            return "eps"
    return current_section


def _extract_label_from_row(cells: Sequence[str], layout: TableLayout) -> str:
    parts: list[str] = []
    for idx in layout.label_cols:
        if idx < len(cells):
            txt = cells[idx].strip()
            if txt and txt not in {"-", "–"}:
                parts.append(txt)
    # Collapse duplicate label text across ITC's 2-column label (e.g. "I." + "Tiền..." or duplicate text)
    if len(parts) == 2 and parts[0] == parts[1]:
        return parts[0]
    return " ".join(parts).strip()


def _parse_vas_code_cell(
    raw_code: str,
    *,
    statement: str,
    label_raw: str,
    catalog: LineCodeCatalog,
) -> tuple[str | None, list[str], str | None]:
    """Return ``(line_code, flags, error_type)`` from a VAS code cell."""
    cleaned = raw_code.strip()
    if not cleaned:
        inferred = catalog.infer_vas_code_from_label(statement, label_raw)
        if inferred is not None:
            return inferred, ["code_inferred_from_label"], None
        return None, [], None

    norm = strip_diacritics(cleaned)
    m_single = _VAS_CODE_SINGLE_RE.fullmatch(norm)
    if m_single:
        return m_single.group(1).lower(), [], None

    tokens = _VAS_CODE_MULTI_RE.findall(norm)
    if len(tokens) >= 2:
        # Special case: SVC p.5 "269 270" on row "3. Lợi thế thương mại" (single value per column)
        inferred = catalog.infer_vas_code_from_label(statement, label_raw)
        if inferred is not None and inferred in [t.lower() for t in tokens]:
            return inferred, ["multi_code_disambiguated_by_label"], None
        return None, [], "merged_multi_code_row"

    return None, [], "invalid_code_cell"


def _merge_wrapped_ifrs_rows(
    rows: Sequence[_RawTableRow],
    layout: TableLayout,
) -> list[_RawTableRow]:
    """Join 2-line wrapped IFRS labels (where one line has only text and its neighbor has the values)."""
    if not layout.value_columns or layout.code_col is not None:
        return list(rows)

    def _has_values(cells: Sequence[str]) -> bool:
        return any(
            c.col_index < len(cells) and cells[c.col_index].strip() not in {"", "-", "–", "—"}
            for c in layout.value_columns
        )

    merged: list[_RawTableRow] = []
    i = 0
    while i < len(rows):
        cur = rows[i]
        if len(cur.cells) != layout.num_cols:
            merged.append(cur)
            i += 1
            continue

        cur_lbl = _extract_label_from_row(cur.cells, layout)
        cur_has_val = _has_values(cur.cells)

        # Case 1: label-only continuation line BEFORE a value row (e.g. "Tiền thu từ thanh lý..." / "bị và tài sản sinh học | 113.649 |")
        if (
            cur_lbl
            and not cur_has_val
            and i + 1 < len(rows)
            and len(rows[i + 1].cells) == layout.num_cols
            and _has_values(rows[i + 1].cells)
        ):
            nxt = rows[i + 1]
            nxt_lbl = _extract_label_from_row(nxt.cells, layout)
            # Only merge when cur_lbl looks like a wrapped sentence fragment (not a section header like "I. Báo cáo lãi lỗ" or "Lưu chuyển tiền từ...")
            cur_norm = strip_diacritics(cur_lbl)
            is_section = (
                cur_norm.startswith(("i.", "ii.", "iii.", "luu chuyen tien tu", "dieu chinh cho", "cac khoan muc", "loi nhuan thuan phan bo", "tong cac nhom thu nhap phan bo", "lai tren co phieu", "no phai tra va von"))
            )
            if not is_section and nxt_lbl and (nxt_lbl[0].islower() or cur_lbl.endswith(("từ", "theo", "thiết", "đầu", "không", "kiểm", "thuần", "những", "vốn", "được"))):
                new_cells = list(nxt.cells)
                lbl_col = layout.label_cols[0] if layout.label_cols else 0
                new_cells[lbl_col] = f"{cur_lbl} {nxt_lbl}".strip()
                merged.append(
                    _RawTableRow(
                        chunk_id=nxt.chunk_id,
                        raw_line=f"{cur.raw_line} // {nxt.raw_line}",
                        cells=new_cells,
                    )
                )
                i += 2
                continue

        # Case 2: value row followed by lowercase continuation label line (e.g. "Lãi/(lỗ) được chia..." + "được hạch toán theo...")
        if (
            cur_lbl
            and cur_has_val
            and i + 1 < len(rows)
            and len(rows[i + 1].cells) == layout.num_cols
            and not _has_values(rows[i + 1].cells)
        ):
            nxt = rows[i + 1]
            nxt_lbl = _extract_label_from_row(nxt.cells, layout)
            if nxt_lbl and nxt_lbl[0].islower():
                new_cells = list(cur.cells)
                lbl_col = layout.label_cols[0] if layout.label_cols else 0
                new_cells[lbl_col] = f"{cur_lbl} {nxt_lbl}".strip()
                merged.append(
                    _RawTableRow(
                        chunk_id=cur.chunk_id,
                        raw_line=f"{cur.raw_line} // {nxt.raw_line}",
                        cells=new_cells,
                    )
                )
                i += 2
                continue

        merged.append(cur)
        i += 1
    return merged


@dataclass(slots=True)
class ExtractionOutput:
    """Combined facts and per-line parse audit emitted by ``extract_facts_from_chunks``."""

    facts: list[FactRecord] = field(default_factory=list)
    parse_audits: list[ParseLineAudit] = field(default_factory=list)
    page_classifications: dict[tuple[str, int], str | None] = field(default_factory=dict)


def extract_facts_from_document_pages(
    *,
    source_file: str,
    company: str,
    standard: str,
    unit_default: str | None,
    is_scan_ocr: bool,
    chunks_by_page: Mapping[int, Sequence[Mapping[str, Any]]],
    catalog: LineCodeCatalog,
) -> ExtractionOutput:
    """Extract all structured facts & line-level audit records from one PDF's pages."""
    output = ExtractionOutput()
    pages_text = {
        pg: "\n".join(str(c["text"]) for c in ch_list)
        for pg, ch_list in chunks_by_page.items()
    }
    cls_map = classify_document_pages(pages_text, standard=standard)

    prev_stmt: str | None = None
    prev_pg: int | None = None
    prev_page_period: PagePeriodContext | None = None

    for pg in sorted(chunks_by_page):
        stmt = cls_map[pg].statement
        output.page_classifications[(source_file, pg)] = stmt
        if stmt is None:
            prev_stmt = None
            prev_pg = pg
            prev_page_period = None
            continue

        # Extract report period strictly from the statement page's own headings;
        # continuation pages of the same statement inherit from the previous page.
        page_period = extract_page_period_context(pages_text[pg])
        if (
            page_period is None
            and prev_page_period is not None
            and prev_stmt == stmt
            and prev_pg is not None
            and pg == prev_pg + 1
        ):
            page_period = PagePeriodContext(
                period_end=prev_page_period.period_end,
                period_type=prev_page_period.period_type,
                year=prev_page_period.year,
                quarter=prev_page_period.quarter,
                source_line=prev_page_period.source_line,
                inherited=True,
            )

        prev_stmt = stmt
        prev_pg = pg
        prev_page_period = page_period

        tables = _reconstruct_page_tables(chunks_by_page[pg])
        is_ifrs = stmt.startswith("IFRS_")
        active_ifrs_section: str | None = None

        for tbl in tables:
            following_cells = [r.cells for r in tbl.data_rows[:4]]
            layout = parse_table_header(
                tbl.header_row.cells,
                following_cells,
                statement=stmt,
                page_unit_hint=unit_default if unit_default and unit_default != "Không nêu rõ" else None,
                page_period=page_period,
            )

            # Audit the header row itself as skipped_header
            output.parse_audits.append(
                ParseLineAudit(
                    source_file=source_file,
                    is_scan_ocr=is_scan_ocr,
                    page=pg,
                    statement=stmt,
                    chunk_id=tbl.header_row.chunk_id,
                    raw_line=tbl.header_row.raw_line,
                    status="skipped_header" if not layout.is_transposed else "parse_error",
                    error_type="transposed_table_ocr" if layout.is_transposed else None,
                    detail=(
                        "Bảng bị xoay ngang 90 độ khi OCR (hàng/cột bị đảo trục)."
                        if layout.is_transposed
                        else ""
                    ),
                )
            )

            if layout.is_transposed:
                for row in tbl.data_rows:
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="parse_error",
                            error_type="transposed_table_ocr",
                            detail="Dòng thuộc bảng scan xoay ngang không thể ánh xạ cột.",
                        )
                    )
                continue

            # Audit consumed sub-header rows as skipped_header
            for sub_r in tbl.data_rows[: layout.subheader_rows_consumed]:
                output.parse_audits.append(
                    ParseLineAudit(
                        source_file=source_file,
                        is_scan_ocr=is_scan_ocr,
                        page=pg,
                        statement=stmt,
                        chunk_id=sub_r.chunk_id,
                        raw_line=sub_r.raw_line,
                        status="skipped_header",
                        detail="Dòng tiêu đề phụ đầu bảng.",
                    )
                )

            body_rows = tbl.data_rows[layout.subheader_rows_consumed :]
            if is_ifrs:
                body_rows = _merge_wrapped_ifrs_rows(body_rows, layout)

            for row in body_rows:
                if _is_signature_or_footer_row(row.cells):
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="skipped_header",
                            detail="Dòng chữ ký/chân trang ngoài dữ liệu số.",
                        )
                    )
                    continue

                if len(row.cells) != layout.num_cols:
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="parse_error",
                            error_type="column_count_mismatch",
                            detail=f"Số cột dòng ({len(row.cells)}) != header ({layout.num_cols}).",
                        )
                    )
                    continue

                label_raw = _extract_label_from_row(row.cells, layout)
                if is_ifrs and label_raw:
                    active_ifrs_section = _update_ifrs_section(stmt, label_raw, active_ifrs_section)

                # Check if row has any non-empty value cell
                val_cells_raw = [
                    (col, row.cells[col.col_index].strip()) for col in layout.value_columns
                ]
                has_any_non_empty_val = any(v not in {"", "-", "–", "—"} for _, v in val_cells_raw)

                # Parse VAS code or IFRS controlled label
                line_code: str | None = None
                label_norm: str | None = None
                row_flags: list[str] = []

                if is_ifrs:
                    if not has_any_non_empty_val:
                        output.parse_audits.append(
                            ParseLineAudit(
                                source_file=source_file,
                                is_scan_ocr=is_scan_ocr,
                                page=pg,
                                statement=stmt,
                                chunk_id=row.chunk_id,
                                raw_line=row.raw_line,
                                status="skipped_section" if label_raw else "skipped_empty",
                                detail="Dòng tiêu đề mục / không có giá trị.",
                            )
                        )
                        continue
                    if not label_raw:
                        # Subtotal line in IFRS_CF with blank label (e.g. cash generated from operations)
                        label_raw = "(Cộng trước lãi vay & thuế TNDN)"
                        line_code = f"{stmt}_UNLABELED_SUBTOTAL"
                        label_norm = None
                        row_flags.append("unmapped_label")
                    else:
                        line_code, label_norm = catalog.resolve_ifrs(
                            stmt, label_raw, section=active_ifrs_section
                        )
                        if label_norm is None:
                            row_flags.append("unmapped_label")
                else:
                    raw_code = (
                        row.cells[layout.code_col].strip()
                        if layout.code_col is not None and layout.code_col < len(row.cells)
                        else ""
                    )
                    line_code, code_flags, code_err = _parse_vas_code_cell(
                        raw_code,
                        statement=stmt,
                        label_raw=label_raw,
                        catalog=catalog,
                    )
                    row_flags.extend(code_flags)

                    if code_err is not None:
                        output.parse_audits.append(
                            ParseLineAudit(
                                source_file=source_file,
                                is_scan_ocr=is_scan_ocr,
                                page=pg,
                                statement=stmt,
                                chunk_id=row.chunk_id,
                                raw_line=row.raw_line,
                                status="parse_error",
                                error_type=code_err,
                                detail=f"Ô mã số lỗi ('{raw_code[:40]}').",
                            )
                        )
                        continue

                    if not has_any_non_empty_val:
                        output.parse_audits.append(
                            ParseLineAudit(
                                source_file=source_file,
                                is_scan_ocr=is_scan_ocr,
                                page=pg,
                                statement=stmt,
                                chunk_id=row.chunk_id,
                                raw_line=row.raw_line,
                                status="skipped_section" if (label_raw and line_code is None) else "skipped_empty",
                                detail="Dòng mục lục/dòng trống không có số liệu.",
                            )
                        )
                        continue

                    if line_code is not None:
                        label_norm = catalog.resolve_vas(stmt, line_code)
                        if label_norm is None:
                            row_flags.append("unmapped_code")
                    else:
                        row_flags.append("missing_line_code")
                        row_flags.append("unmapped_label")

                # Parse each value column on this row
                is_eps = (
                    (stmt == "B02" and line_code in {"70", "71"})
                    or (line_code == "IFRS_IS_70")
                    or ("tren co phieu" in strip_diacritics(label_raw))
                )
                row_had_valid_val = False
                row_errors: list[tuple[str, str]] = []
                row_any_flag = bool(row_flags)

                for col, raw_val in val_cells_raw:
                    parsed = parse_money_cell(raw_val, unit_raw=col.unit_raw, is_eps=is_eps)
                    if parsed.status == "empty":
                        continue

                    col_flags = [*row_flags, *col.flags, *parsed.flags]
                    if parsed.status == "error":
                        col_flags.append(parsed.error_type or "parse_error")
                        row_errors.append((parsed.error_type or "parse_error", parsed.detail))
                        row_any_flag = True
                        # Preserve flagged fact with value_vnd=None (never silently dropped or repaired)
                        output.facts.append(
                            FactRecord(
                                company=company,
                                period_type=col.period_type,
                                period_end=col.period_end,
                                statement=stmt,
                                line_code=line_code,
                                label_raw=label_raw,
                                label_norm=label_norm,
                                value_vnd=None,
                                column_role=col.column_role,
                                unit_raw="VND" if is_eps else col.unit_raw,
                                source_file=source_file,
                                page=pg,
                                chunk_id=row.chunk_id,
                                raw_line=row.raw_line,
                                flags=col_flags,
                            )
                        )
                        continue

                    row_had_valid_val = True
                    if col_flags:
                        row_any_flag = True
                    output.facts.append(
                        FactRecord(
                            company=company,
                            period_type=col.period_type,
                            period_end=col.period_end,
                            statement=stmt,
                            line_code=line_code,
                            label_raw=label_raw,
                            label_norm=label_norm,
                            value_vnd=parsed.value_vnd,
                            column_role=col.column_role,
                            unit_raw="VND" if is_eps else col.unit_raw,
                            source_file=source_file,
                            page=pg,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            flags=col_flags,
                        )
                    )

                if row_errors and not row_had_valid_val:
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="parse_error",
                            error_type=row_errors[0][0],
                            detail="; ".join(d for _, d in row_errors),
                        )
                    )
                elif row_errors:
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="flagged",
                            error_type=row_errors[0][0],
                            detail="Một cột hợp lệ, cột khác lỗi: " + "; ".join(d for _, d in row_errors),
                        )
                    )
                elif row_had_valid_val:
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="flagged" if row_any_flag else "parsed",
                            error_type=None,
                            detail=",".join(sorted(set(row_flags))) if row_flags else "",
                        )
                    )
                else:
                    output.parse_audits.append(
                        ParseLineAudit(
                            source_file=source_file,
                            is_scan_ocr=is_scan_ocr,
                            page=pg,
                            statement=stmt,
                            chunk_id=row.chunk_id,
                            raw_line=row.raw_line,
                            status="skipped_empty",
                            detail="Tất cả ô giá trị trống/gạch ngang.",
                        )
                    )

    return output


def extract_facts_from_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    scan_ocr_by_file: Mapping[str, bool],
    catalog: LineCodeCatalog | None = None,
) -> ExtractionOutput:
    """Extract structured facts across all documents present in ``chunks``."""
    cat = catalog or load_line_code_catalog()
    by_file_page: dict[str, dict[int, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    meta_by_file: dict[str, tuple[str, str, str | None]] = {}

    for ch in chunks:
        sf = str(ch["source_file"])
        pg = int(ch["page"])
        by_file_page[sf][pg].append(ch)
        if sf not in meta_by_file:
            meta_by_file[sf] = (
                str(ch.get("company") or sf),
                str(ch.get("standard") or "VAS"),
                ch.get("unit"),
            )

    combined = ExtractionOutput()
    for sf in sorted(by_file_page):
        company, standard, unit_default = meta_by_file[sf]
        # Sort chunks within each page by chunk_id
        sorted_pages = {
            pg: sorted(ch_list, key=lambda x: str(x["chunk_id"]))
            for pg, ch_list in by_file_page[sf].items()
        }
        doc_out = extract_facts_from_document_pages(
            source_file=sf,
            company=company,
            standard=standard,
            unit_default=unit_default,
            is_scan_ocr=bool(scan_ocr_by_file.get(sf, False)),
            chunks_by_page=sorted_pages,
            catalog=cat,
        )
        combined.facts.extend(doc_out.facts)
        combined.parse_audits.extend(doc_out.parse_audits)
        combined.page_classifications.update(doc_out.page_classifications)
    return combined
