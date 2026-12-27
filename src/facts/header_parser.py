"""Table header parser for period, column role, and unit extraction WITHOUT guessing.

Strictly obeys Phase A Item 3:
- Period (``period_type``, ``period_end``) and ``column_role`` are derived ONLY from
  the table header (including multi-row sub-headers inside the table itself).
- Whenever a column's period cannot be determined unambiguously from the table header
  (e.g., relative headers like ``Số cuối kỳ`` / ``Số đầu năm`` or ``Năm nay`` without a
  date/quarter), ``period_end`` (and ``period_type`` if unknown) are left as ``None``
  and flagged with ``period_unresolved_from_header`` — NEVER guessed from filenames.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.facts.statement_classifier import strip_diacritics

_QUARTER_END_MD: dict[int, str] = {
    1: "03-31",
    2: "06-30",
    3: "09-30",
    4: "12-31",
}
_ROMAN_QUARTER: dict[str, int] = {"i": 1, "ii": 2, "iii": 3, "iv": 4}

_DATE_DMY_RE = re.compile(r"\b(\d{1,2})\s*[/.]\s*(\d{1,2})\s*[/.]\s*(20\d{2})\b")
_DATE_VN_RE = re.compile(
    r"\bngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s*(?:[-–]\s*)?(20\d{2})\b"
)
_QUARTER_NUM_RE = re.compile(
    r"\bquy\s*(1|2|3|4|iv|iii|ii|i)\s*(?:nam\s*|/\s*|-?\s*)?(20\d{2})\b"
)
_QUARTER_ONLY_RE = re.compile(r"\bquy\s*(1|2|3|4|iv|iii|ii|i)\b")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_LARGE_MONEY_RE = re.compile(r"\(?(\d{1,3}(?:\.\d{3}){2,})\)?")

_SUBHEADER_KEYWORDS_RE = re.compile(
    r"\b(ma|so|thuyet|minh|vnd|nguon\s+von|tai\s+san|chi\s+tieu|nam\s+tai\s+chinh|"
    r"bao\s+cao\s+ket\s+qua|ngay\s+\d|20\d{2})\b"
)

_PAGE_IGNORE_LINE_RE = re.compile(
    r"\b("
    r"ban\s+hanh\s+theo\s+thong\s+tu|"
    r"cua\s+bo\s+tai\s+chinh|"
    r"giay\s+chung\s+nhan\s+dang\s+ky|"
    r"lap\s+bieu|"
    r"nguoi\s+lap|"
    r"ke\s+toan\s+truong|"
    r"giam\s+doc|"
    r"s\.d\.n|"
    r"tp\.?\s*hcm\s*,\s*ngay|"
    r"ha\s+noi\s*,\s*ngay|"
    r"dong\s+thap\s*,\s*ngay|"
    r"binh\s+duong\s*,\s*ngay"
    r")\b"
)
_PAGE_REPORT_DATE_VN_RE = re.compile(
    r"\b(?:tai|vao|ket\s+thuc|den)\s+ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s*(?:[-–]\s*)?(20\d{2})\b"
)
_PAGE_REPORT_DATE_DMY_RE = re.compile(
    r"\b(?:tai|vao|ket\s+thuc|den)\s+ngay\s+(\d{1,2})\s*[/.]\s*(\d{1,2})\s*[/.]\s*(20\d{2})\b"
)
_PAGE_CUM_MONTHS_RE = re.compile(r"\b(?:chin|9|sau|6)\s+thang\b")
_PAGE_3M_RE = re.compile(r"\b(?:ba|3)\s+thang\b")


@dataclass(slots=True)
class PagePeriodContext:
    """Report period extracted strictly from heading text ON the statement page itself (never filename)."""

    period_end: str  # YYYY-MM-DD
    period_type: str  # annual | quarter | cumulative
    year: int
    quarter: int | None = None
    source_line: str = ""
    inherited: bool = False


def extract_page_period_context(page_text: str) -> PagePeriodContext | None:
    """Extract report period strictly from non-table heading lines on the statement page.

    Explicitly ignores circular promulgation dates (e.g. Thông tư 202/2014) and
    bottom-of-page signing dates (e.g. ``TP. HCM, ngày 30 tháng 10 năm 2024``).
    NEVER reads or guesses from filenames.
    """
    for raw_line in page_text.splitlines():
        s = raw_line.strip()
        if not s or s.startswith("|") or s.startswith("<!--"):
            continue
        norm = strip_diacritics(s.lstrip("#").strip())
        if not norm or _PAGE_IGNORE_LINE_RE.search(norm):
            continue

        # 1. Explicit report date phrase ("Tại ngày 30 tháng 09 năm 2024", "Cho kỳ kế toán 9 tháng kết thúc ngày ...")
        m_vn = _PAGE_REPORT_DATE_VN_RE.search(norm)
        m_dmy = _PAGE_REPORT_DATE_DMY_RE.search(norm) if not m_vn else None
        m_dt = m_vn or m_dmy
        if m_dt:
            day, month, year = int(m_dt.group(1)), int(m_dt.group(2)), int(m_dt.group(3))
            iso = _format_iso_date(day, month, year)
            if iso:
                q_num = month // 3 if month in {3, 6, 9} else None
                if _PAGE_CUM_MONTHS_RE.search(norm):
                    ptype = "cumulative"
                elif _PAGE_3M_RE.search(norm) or _QUARTER_ONLY_RE.search(norm):
                    ptype = "quarter"
                    if q_num is None and month == 12:
                        q_num = 4
                elif month == 12 and day == 31:
                    ptype = "annual"
                else:
                    ptype = "quarter"
                return PagePeriodContext(
                    period_end=iso,
                    period_type=ptype,
                    year=year,
                    quarter=q_num,
                    source_line=s,
                )

        # 2. Explicit Quarter + Year on statement heading ("Quý 3 năm 2024", "Qúy IV năm 2024", "Quý III/2024")
        m_q = _QUARTER_NUM_RE.search(norm)
        if m_q:
            q_num = _parse_quarter_token(m_q.group(1))
            q_year = int(m_q.group(2))
            if q_num in _QUARTER_END_MD:
                return PagePeriodContext(
                    period_end=f"{q_year:04d}-{_QUARTER_END_MD[q_num]}",
                    period_type="quarter",
                    year=q_year,
                    quarter=q_num,
                    source_line=s,
                )

    return None


@dataclass(slots=True)
class ColumnSpec:
    """Parsed column metadata for one numeric value column in a financial table."""

    col_index: int
    header_raw: str
    column_role: str  # current | prior | quarter_current | quarter_prior | cumulative_current | cumulative_prior | unknown
    period_type: str | None  # annual | quarter | cumulative | None
    period_end: str | None  # YYYY-MM-DD | None
    unit_raw: str | None = None
    flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TableLayout:
    """Structural layout of a Markdown financial table derived from its header rows."""

    num_cols: int
    code_col: int | None
    label_cols: tuple[int, ...]
    note_col: int | None
    value_columns: list[ColumnSpec]
    subheader_rows_consumed: int = 0
    is_transposed: bool = False
    header_unit_raw: str | None = None


def parse_unit_from_text(text: str) -> str | None:
    """Detect explicit currency unit from a table header or cell (diacritic-safe for ``đồng`` vs ``động``)."""
    norm = strip_diacritics(text)
    if not norm:
        return None
    low_raw = text.lower()
    if re.search(r"\bty\s*(?:vnd|đồng)\b", low_raw) or re.search(r"\bty\s*vnd\b", norm):
        return "Tỷ VND"
    if re.search(r"\btrieu\s*(?:vnd)\b", norm) or re.search(r"\btriệu\s*(?:vnd|đồng)\b", low_raw):
        return "Triệu VND"
    if re.search(r"\b(?:nghin|ngan)\s*vnd\b", norm) or re.search(r"\b(?:nghìn|ngàn)\s*(?:vnd|đồng)\b", low_raw):
        return "Nghìn VND"
    if re.search(r"\bvnd\b", norm) or re.search(r"(?:đơn\s+vị(?:\s+tính)?\s*[:\-]?\s*đồng|\(đồng\))", low_raw):
        return "VND"
    return None


def _parse_quarter_token(tok: str) -> int | None:
    low = tok.strip().lower()
    if low in {"1", "2", "3", "4"}:
        return int(low)
    return _ROMAN_QUARTER.get(low)


def _format_iso_date(day: int, month: int, year: int) -> str | None:
    if not (1 <= month <= 12 and 1 <= day <= 31 and 2000 <= year <= 2099):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def _extract_date_from_cell(norm_cell: str) -> str | None:
    m_vn = _DATE_VN_RE.search(norm_cell)
    if m_vn:
        return _format_iso_date(int(m_vn.group(1)), int(m_vn.group(2)), int(m_vn.group(3)))
    m_dmy = _DATE_DMY_RE.search(norm_cell)
    if m_dmy:
        return _format_iso_date(int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3)))
    return None


def _is_repeated_banner_row(cells: Sequence[str]) -> bool:
    """Return True for OCR title banners duplicated across >=3 table cells (e.g. FPT IS p.9)."""
    non_empty = [c.strip() for c in cells if c.strip()]
    if len(non_empty) < 3 or len(set(non_empty)) != 1:
        return False
    return "bao cao" in strip_diacritics(non_empty[0])


def _is_subheader_row(cells: Sequence[str]) -> bool:
    """Return True when a data row immediately below ``|---|`` is actually a table sub-header."""
    non_empty = [c.strip() for c in cells if c.strip()]
    if not non_empty:
        return False
    joined = " ".join(non_empty)
    # Real data rows contain monetary figures (e.g. 6.323.273.081.726); sub-headers do not
    if _LARGE_MONEY_RE.search(joined):
        return False
    if _is_repeated_banner_row(cells):
        return True
    norm_joined = strip_diacritics(joined)
    # Must NOT start with a real VAS line code like 100/300/01
    first_norm = strip_diacritics(cells[0]) if cells else ""
    if re.fullmatch(r"\d{2,3}[ab]?", first_norm):
        return False
    # Single-cell section headers like "TÀI SẢN", "LƯU CHUYỂN TIỀN TỪ HOẠT ĐỘNG..." are NOT sub-headers
    if len(non_empty) == 1 and not re.search(r"\b(vnd|20\d{2})\b", norm_joined):
        return False
    has_col_cue = bool(
        re.search(r"\b(ma|so|thuyet|minh|vnd|20\d{2}|ngay\s+\d)\b", norm_joined)
    )
    return has_col_cue and bool(_SUBHEADER_KEYWORDS_RE.search(norm_joined))


def _detect_transposed_header(header_cells: Sequence[str]) -> bool:
    """Detect OCR-rotated/transposed tables where monetary figures appear in the header row itself."""
    all_money = _LARGE_MONEY_RE.findall(" ".join(header_cells))
    return len(all_money) >= 2


def _classify_header_cell_kind(norm_cell: str, col_idx: int, total_cols: int) -> str:
    """Classify a column header as ``code``, ``note``, ``label``, ``value``, or ``empty``."""
    if not norm_cell:
        return "empty"
    # Note column (must be checked before generic text, watch out for DMN "Mã số Thuyết | minh")
    if "thuyet minh" in norm_cell and not re.search(r"\b20\d{2}\b", norm_cell):
        if "ma" in norm_cell:
            return "code"
        return "note"
    if norm_cell in {"minh", "thuyet", "tm", "note", "notes"} or re.fullmatch(
        r"thuyet\s*minh(?:\s*-\s*\d+)?", norm_cell
    ):
        return "note"
    if re.search(r"tai\s+ngay.*thuyet(?:\s+minh)?$", norm_cell) and not re.search(
        r"\b20\d{2}\b", norm_cell
    ):
        return "note"

    # Code column
    if re.search(r"\bma\s*so\b|\bso\s*-\s*ma\b", norm_cell) or norm_cell in {
        "ma",
        "ma so",
        "ma so - 2",
        "so - ma - 2",
        "ma so thuyet",
    }:
        return "code"

    # Explicit value/period column cues
    if (
        _DATE_DMY_RE.search(norm_cell)
        or _DATE_VN_RE.search(norm_cell)
        or _QUARTER_NUM_RE.search(norm_cell)
        or _YEAR_RE.search(norm_cell)
        or any(
            kw in norm_cell
            for kw in (
                "so cuoi ky",
                "so dau nam",
                "cuoi ky",
                "dau nam",
                "luy ke",
                "nam nay",
                "nam truoc",
                "ky nay",
                "ky truoc",
                "quy nay",
                "quy truoc",
                "cung ky",
                "vnd",
                "trieu",
                "ba thang",
                "sau thang",
            )
        )
    ):
        return "value"

    # Label column cues
    if any(
        kw in norm_cell
        for kw in ("chi tieu", "tai san", "nguon von", "khoan muc", "noi dung")
    ):
        return "label"

    # Positional fallback: last 2 columns with unknown text could be values; earlier cols are labels
    if col_idx >= total_cols - 2 and total_cols >= 3:
        return "value"
    return "label"


def _parse_value_column(
    *,
    col_index: int,
    header_raw: str,
    statement: str,
    table_quarter_hint: int | None,
    table_year_end_hint: str | None,
    fallback_unit: str | None,
) -> ColumnSpec:
    """Parse ``column_role``, ``period_type``, ``period_end`` strictly from header text."""
    norm = strip_diacritics(header_raw)
    unit_raw = parse_unit_from_text(header_raw) or fallback_unit
    flags: list[str] = []

    is_bs = statement in {"B01", "IFRS_BS"}
    is_cum_cue = bool(
        re.search(r"\bluy\s+ke\b|\bsau\s+thang\b|\b6\s+thang\b|\bchin\s+thang\b|\b9\s+thang\b", norm)
    )
    is_3m_cue = bool(re.search(r"\bba\s+thang\b|\b3\s+thang\b", norm))
    m_q_num = _QUARTER_NUM_RE.search(norm)
    m_q_only = _QUARTER_ONLY_RE.search(norm)
    iso_date = _extract_date_from_cell(norm)
    years = [int(y) for y in _YEAR_RE.findall(norm)]
    year = years[-1] if years else None

    period_type: str | None = None
    period_end: str | None = None
    column_role = "unknown"

    # 1. Explicit full date in header (DD/MM/YYYY or Ngày DD tháng MM năm YYYY)
    if iso_date is not None:
        period_end = iso_date
        mm_dd = iso_date[5:]
        if is_3m_cue:
            period_type = "quarter"
            column_role = "quarter_current"
        elif is_cum_cue:
            period_type = "cumulative"
            column_role = "cumulative_current"
        elif is_bs:
            if mm_dd in {"12-31", "01-01"}:
                period_type = "annual"
            elif mm_dd in {"03-31", "06-30", "09-30"}:
                period_type = "quarter"
            else:
                period_type = "annual"
            column_role = "prior" if mm_dd == "01-01" else "current"
        else:
            period_type = "annual" if mm_dd == "12-31" else "quarter"
            column_role = "current"

    # 2. Explicit Quarter + Year (e.g. "Quý 3/2024", "Qúy IV năm 2024")
    elif m_q_num is not None:
        q_num = _parse_quarter_token(m_q_num.group(1))
        q_year = int(m_q_num.group(2))
        if q_num in _QUARTER_END_MD:
            period_end = f"{q_year:04d}-{_QUARTER_END_MD[q_num]}"
            period_type = "cumulative" if is_cum_cue else "quarter"
            column_role = "cumulative_current" if is_cum_cue else "quarter_current"

    # 3. Cumulative column (e.g. "Lũy kế đến Quý báo cáo năm 2024", "Lũy kế năm nay", "Lũy kế cùng kỳ")
    elif is_cum_cue:
        period_type = "cumulative"
        if "nam truoc" in norm or "ky truoc" in norm or "cung ky" in norm:
            column_role = "cumulative_prior"
        elif "nam nay" in norm or "ky nay" in norm:
            column_role = "cumulative_current"
        else:
            column_role = "cumulative_current"

        if year is not None:
            if "kiem toan" in norm and table_quarter_hint == 4:
                period_end = f"{year:04d}-12-31"
            elif table_quarter_hint in _QUARTER_END_MD:
                period_end = f"{year:04d}-{_QUARTER_END_MD[table_quarter_hint]}"
            else:
                # Header specifies year + "đến cuối quý này" WITHOUT stating which quarter -> do NOT guess!
                period_end = None
                flags.append("period_unresolved_from_header")
        else:
            period_end = None
            flags.append("period_unresolved_from_header")

    # 4. Year-only header (e.g. "Năm 2024 VND", "2024 Triệu VND", "Tại ngày 31 tháng 12 năm - 2024 VND")
    elif year is not None:
        if "tai ngay 31 thang 12" in norm or table_year_end_hint == "12-31":
            period_type = "annual"
            period_end = f"{year:04d}-12-31"
            column_role = "current"
        elif not is_bs and (
            "nam" in norm or "trieu vnd" in norm or "vnd" in norm or re.fullmatch(r"20\d{2}", norm)
        ):
            period_type = "annual"
            period_end = f"{year:04d}-12-31"
            column_role = "current"
        elif is_bs and "tai ngay" in norm:
            period_type = "annual"
            period_end = f"{year:04d}-12-31"
            column_role = "current"
        else:
            flags.append("period_unresolved_from_header")
            column_role = "current"

    # 5. Relative headers without explicit date/year (e.g. "Số cuối kỳ", "Số đầu năm", "Quý này", "Quý cùng kỳ") -> DO NOT GUESS!
    elif any(kw in norm for kw in ("quy cung ky", "quy truoc")) or (
        "quy" in norm and ("nam truoc" in norm or "cung ky" in norm)
    ):
        column_role = "quarter_prior"
        period_type = None
        period_end = None
        flags.append("period_unresolved_from_header")
    elif any(kw in norm for kw in ("quy nay", "quy bao cao")):
        column_role = "quarter_current"
        period_type = None
        period_end = None
        flags.append("period_unresolved_from_header")
    elif any(kw in norm for kw in ("so cuoi ky", "cuoi ky", "ky nay", "nam nay")):
        column_role = "quarter_current" if m_q_only else "current"
        period_type = None
        period_end = None
        flags.append("period_unresolved_from_header")
    elif any(kw in norm for kw in ("so dau nam", "dau nam", "ky truoc", "nam truoc", "cung ky")):
        column_role = "quarter_prior" if m_q_only else "prior"
        period_type = None
        period_end = None
        flags.append("period_unresolved_from_header")
    else:
        column_role = "unknown"
        period_type = None
        period_end = None
        flags.extend(["column_role_unresolved", "period_unresolved_from_header"])

    return ColumnSpec(
        col_index=col_index,
        header_raw=header_raw.strip(),
        column_role=column_role,
        period_type=period_type,
        period_end=period_end,
        unit_raw=unit_raw,
        flags=flags,
    )


def _normalize_comparative_roles(value_cols: list[ColumnSpec]) -> None:
    """Assign ``*_current`` vs ``*_prior`` across paired columns sharing the same role family."""
    # Group by family: generic (current/prior), quarter, cumulative
    families: dict[str, list[ColumnSpec]] = {"generic": [], "quarter": [], "cumulative": []}
    for col in value_cols:
        if col.column_role.startswith("quarter_"):
            families["quarter"].append(col)
        elif col.column_role.startswith("cumulative_"):
            families["cumulative"].append(col)
        elif col.column_role in {"current", "prior"}:
            families["generic"].append(col)

    for fam_name, cols in families.items():
        if len(cols) < 2:
            continue
        dated = [c for c in cols if c.period_end is not None]
        if len(dated) >= 2:
            max_end = max(c.period_end for c in dated if c.period_end is not None)
            for c in dated:
                is_latest = c.period_end == max_end
                if fam_name == "quarter":
                    c.column_role = "quarter_current" if is_latest else "quarter_prior"
                elif fam_name == "cumulative":
                    c.column_role = "cumulative_current" if is_latest else "cumulative_prior"
                else:
                    c.column_role = "current" if is_latest else "prior"
        elif len(cols) == 2 and cols[0].column_role == cols[1].column_role:
            # Two undated columns in the same family without "năm trước" text -> second is prior
            if fam_name == "cumulative":
                cols[0].column_role = "cumulative_current"
                cols[1].column_role = "cumulative_prior"
            elif fam_name == "quarter":
                cols[0].column_role = "quarter_current"
                cols[1].column_role = "quarter_prior"
            else:
                cols[0].column_role = "current"
                cols[1].column_role = "prior"


def _apply_page_period_resolution(
    value_cols: list[ColumnSpec],
    *,
    statement: str,
    page_period: PagePeriodContext | None,
) -> None:
    """Resolve undated relative column headers strictly using the page's own report period context.

    Conventions (Phase A2a):
    - Balance sheet (B01/IFRS_BS): ``Số cuối kỳ`` = report ``period_end``;
      ``Số đầu năm`` = ``31/12`` of prior year (``YYYY-1-12-31``).
    - Income statement / Cash flow (B02/B03): resolve ``Quý này`` / ``Quý cùng kỳ`` /
      ``Lũy kế năm nay`` / ``Lũy kế cùng kỳ`` (and ``Năm YYYY`` without quarter) using
      the page's quarter/month-day; NEVER guess when ``page_period`` is ``None``.
    """
    if page_period is None:
        return

    is_bs = statement in {"B01", "IFRS_BS"}
    mm_dd = page_period.period_end[5:]  # e.g. "09-30", "12-31"
    cur_year = page_period.year
    prior_year = cur_year - 1

    for col in value_cols:
        if col.period_end is not None:
            continue

        norm = strip_diacritics(col.header_raw)
        col_years = [int(y) for y in _YEAR_RE.findall(norm)]
        explicit_year = col_years[-1] if col_years else None

        if is_bs:
            if col.column_role == "current" or any(kw in norm for kw in ("so cuoi ky", "cuoi ky", "ky nay")):
                col.period_end = page_period.period_end
                col.period_type = (
                    "annual"
                    if (mm_dd == "12-31" and page_period.period_type == "annual")
                    else "quarter"
                )
            elif col.column_role == "prior" or any(kw in norm for kw in ("so dau nam", "dau nam", "ky truoc")):
                col.period_end = f"{prior_year:04d}-12-31"
                col.period_type = "annual"
        else:
            if col.column_role == "quarter_current":
                y = explicit_year or cur_year
                col.period_end = f"{y:04d}-{mm_dd}"
                col.period_type = "quarter"
            elif col.column_role == "quarter_prior":
                y = explicit_year or prior_year
                col.period_end = f"{y:04d}-{mm_dd}"
                col.period_type = "quarter"
            elif col.column_role == "cumulative_current":
                y = explicit_year or cur_year
                col.period_end = f"{y:04d}-{mm_dd}"
                col.period_type = "cumulative"
            elif col.column_role == "cumulative_prior":
                y = explicit_year or prior_year
                col.period_end = f"{y:04d}-{mm_dd}"
                col.period_type = "cumulative"
            elif col.column_role == "current":
                y = explicit_year or cur_year
                col.period_end = f"{y:04d}-{mm_dd}"
                col.period_type = page_period.period_type
            elif col.column_role == "prior":
                y = explicit_year or prior_year
                col.period_end = f"{y:04d}-{mm_dd}"
                col.period_type = page_period.period_type

        if col.period_end is not None and "period_unresolved_from_header" in col.flags:
            col.flags = [f for f in col.flags if f != "period_unresolved_from_header"]


def parse_table_header(
    header_cells: Sequence[str],
    following_rows: Sequence[Sequence[str]],
    *,
    statement: str,
    page_unit_hint: str | None = None,
    page_period: PagePeriodContext | None = None,
) -> TableLayout:
    """Parse table column layout, periods, roles, and units strictly from table header rows."""
    num_cols = len(header_cells)
    if _detect_transposed_header(header_cells):
        return TableLayout(
            num_cols=num_cols,
            code_col=None,
            label_cols=(),
            note_col=None,
            value_columns=[],
            subheader_rows_consumed=0,
            is_transposed=True,
            header_unit_raw=page_unit_hint,
        )

    # Merge up to 3 sub-header rows immediately following the separator line
    merged_headers = [c.strip() for c in header_cells]
    consumed = 0
    for row in following_rows[:3]:
        if len(row) != num_cols:
            break
        if _is_subheader_row(row):
            consumed += 1
            if _is_repeated_banner_row(row):
                continue
            for idx, cell in enumerate(row):
                txt = cell.strip()
                if txt:
                    merged_headers[idx] = (
                        f"{merged_headers[idx]} {txt}".strip()
                        if merged_headers[idx]
                        else txt
                    )
        else:
            break

    # Detect table-wide hints strictly within the table's own merged header
    header_blob = " | ".join(merged_headers)
    header_blob_norm = strip_diacritics(header_blob)
    header_unit = parse_unit_from_text(header_blob) or page_unit_hint

    table_quarter_hint: int | None = None
    m_tq = _QUARTER_NUM_RE.search(header_blob_norm)
    if m_tq:
        table_quarter_hint = _parse_quarter_token(m_tq.group(1))
    table_year_end_hint = "12-31" if "31 thang 12" in header_blob_norm else None

    kinds = [
        _classify_header_cell_kind(strip_diacritics(h), i, num_cols)
        for i, h in enumerate(merged_headers)
    ]

    code_col: int | None = None
    note_col: int | None = None
    label_cols: list[int] = []
    value_col_indices: list[int] = []

    for idx, kind in enumerate(kinds):
        if kind == "code" and code_col is None:
            code_col = idx
        elif kind == "note" and note_col is None:
            note_col = idx
        elif kind == "value":
            value_col_indices.append(idx)
        elif kind == "label":
            label_cols.append(idx)

    # Handle IFRS tables where col 0 header is empty (e.g. "| | 31/12/2024 - Triệu VND | 31/12/2023 - Triệu VND |")
    if not label_cols:
        for idx, kind in enumerate(kinds):
            if kind == "empty" and idx not in {code_col, note_col} and idx not in value_col_indices:
                label_cols.append(idx)
                break

    # Also capture empty col 1 in FPT IS B01 ("| Mã | | Tại ngày ... Thuyết minh | 2024 | 2023 |")
    if code_col == 0 and 1 < num_cols and kinds[1] == "empty" and 1 not in label_cols:
        label_cols.insert(0, 1)

    value_columns = [
        _parse_value_column(
            col_index=idx,
            header_raw=merged_headers[idx],
            statement=statement,
            table_quarter_hint=table_quarter_hint,
            table_year_end_hint=table_year_end_hint,
            fallback_unit=header_unit,
        )
        for idx in value_col_indices
    ]
    _normalize_comparative_roles(value_columns)
    _apply_page_period_resolution(value_columns, statement=statement, page_period=page_period)
    _normalize_comparative_roles(value_columns)

    return TableLayout(
        num_cols=num_cols,
        code_col=code_col,
        label_cols=tuple(sorted(set(label_cols))),
        note_col=note_col,
        value_columns=value_columns,
        subheader_rows_consumed=consumed,
        is_transposed=False,
        header_unit_raw=header_unit,
    )
