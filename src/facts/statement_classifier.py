"""Financial statement page classifier using VAS code sets, fuzzy OCR-tolerant titles, and inheritance.

Classifies each document page into one of:
- ``B01`` (Balance Sheet — Bảng cân đối kế toán)
- ``B02`` (Income Statement — Báo cáo kết quả hoạt động kinh doanh)
- ``B03`` (Cash Flow Statement — Báo cáo lưu chuyển tiền tệ)
- ``IFRS_BS``, ``IFRS_IS``, ``IFRS_CF`` (IFRS consolidated primary statements)
- ``None`` (cover, table of contents, audit report, or footnotes / B09)

Design rules (Phase A, Item 2):
1. Primary signal is the **set of line codes** on the page (e.g., B01 ``100/270/300/400/440``;
   B02 ``01/10/20/60``) and controlled table-body labels for IFRS — NOT exact title strings.
2. Fuzzy title matching tolerates OCR diacritic/character errors (e.g., ``BẢNG CÂN ĐÓI``,
   ``BẢNG CÂN ĐỔI``, ``KẾT QUÁ``, ``LƯU CHUYỀN``).
3. Continuation pages lacking a statement heading inherit the statement type from the
   immediately preceding page (until a stop boundary such as ``THUYẾT MINH`` / ``B 09``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher

# Canonical VAS code anchors per statement
B01_ANCHOR_CODES = frozenset(
    {
        "100", "110", "111", "112", "120", "130", "131", "140", "150",
        "200", "210", "220", "221", "230", "240", "250", "260", "270",
        "300", "310", "311", "320", "330", "338",
        "400", "410", "411", "412", "415", "417", "418", "421", "429", "430", "440",
    }
)
B01_KEY_TOTALS = frozenset({"100", "200", "270", "300", "310", "330", "400", "410", "440"})

B02_ANCHOR_CODES = frozenset(
    {
        "01", "02", "10", "11", "20", "21", "22", "23", "24", "25", "26",
        "30", "31", "32", "40", "50", "51", "52", "60", "61", "62", "70", "71",
    }
)
B02_DISTINCT_CODES = frozenset({"10", "11", "25", "26", "51", "52", "62", "71"})
B02_KEY_TOTALS = frozenset({"01", "10", "20", "30", "50", "60"})

B03_DISTINCT_CODES = frozenset({"03", "04", "05", "06", "07", "08", "09", "33", "34", "35", "36"})

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_CODE_TOKEN_RE = re.compile(r"\b(\d{2,3}[ab]?)\b", re.IGNORECASE)

_STOP_BOUNDARY_RE = re.compile(
    r"\b("
    r"thuyet\s+minh\s+bao\s+cao\s+tai\s+chinh|"
    r"thong\s+tin\s+bo\s+sung\s+cho\s+cac\s+khoan\s+muc|"
    r"mau\s+so\s+b\s*0?9|"
    r"bao\s+cao\s+kiem\s+toan|"
    r"bao\s+cao\s+cua\s+ban\s+(?:tong\s+)?giam\s+doc|"
    r"bao\s+cao\s+cua\s+tong\s+giam\s+doc|"
    r"muc\s+luc|"
    r"thong\s+tin\s+(?:chung|ve\s+doanh\s+nghiep|doanh\s+nghiep)|"
    r"giay\s+chung\s+nhan\s+dang\s+ky\s+doanh\s+nghiep|"
    r"dac\s+diem\s+hoat\s+dong|"
    r"co\s+so\s+trinh\s+bay|"
    r"co\s+so\s+lap\s+bao\s+cao|"
    r"tom\s+tat\s+cac\s+chinh\s+sach\s+ke\s+toan|"
    r"cac\s+chinh\s+sach\s+ke\s+toan\s+chu\s+yeu"
    r")\b"
)

_NOTES_SECTION_START_RE = re.compile(
    r"\b("
    r"thuyet\s+minh\s+bao\s+cao\s+tai\s+chinh|"
    r"thong\s+tin\s+bo\s+sung\s+cho\s+cac\s+khoan\s+muc|"
    r"mau\s+so\s+b\s*0?9|"
    r"dac\s+diem\s+hoat\s+dong\s+cua|"
    r"co\s+so\s+trinh\s+bay|"
    r"co\s+so\s+lap\s+bao\s+cao"
    r")\b"
)

_TOC_TABLE_RE = re.compile(r"^\s*\|\s*(?:noi\s+dung|ni\s+dung|muc\s+luc)?\s*\|\s*trang\s*\|")

_CASHFLOW_BODY_RE = re.compile(
    r"\b("
    r"luu\s+chuyen\s+tien|"
    r"tien\s+thu\s+tu\s+ban\s+hang|"
    r"tien\s+chi\s+tra\s+cho\s+nguoi|"
    r"tien\s+chi\s+tra\s+no\s+goc\s+vay|"
    r"tien\s+chi\s+mua\s+(?:sam|nha\s+xuong)|"
    r"tien\s+thu\s+tu\s+di\s+vay|"
    r"tien\s+va\s+(?:cac\s+khoan\s+)?tuong\s+duong\s+tien\s+(?:dau|cuoi)|"
    r"theo\s+phuong\s+phap\s+(?:gian\s+tiep|truc\s+tiep)"
    r")\b"
)

_B02_BODY_RE = re.compile(
    r"\b("
    r"doanh\s+thu\s+(?:ban\s+hang|thuan)|"
    r"gia\s+von\s+hang\s+ban|"
    r"loi\s+nhuan\s+gop|"
    r"loi\s+nhuan\s+sau\s+thue|"
    r"chi\s+phi\s+ban\s+hang|"
    r"chi\s+phi\s+quan\s+ly\s+doanh\s+nghiep"
    r")\b"
)

_B01_BODY_RE = re.compile(
    r"\b("
    r"tai\s+san\s+ngan\s+han|"
    r"tai\s+san\s+dai\s+han|"
    r"tong\s+(?:cong\s+)?tai\s+san|"
    r"no\s+phai\s+tra|"
    r"von\s+chu\s+so\s+huu|"
    r"tong\s+(?:cong\s+)?nguon\s+von"
    r")\b"
)

_FUZZY_TITLE_TARGETS: tuple[tuple[str, str], ...] = (
    ("bang can doi ke toan", "B01"),
    ("bao cao tinh hinh tai chinh", "B01"),
    ("bao cao ket qua hoat dong kinh doanh", "B02"),
    ("bao cao ket qua kinh doanh", "B02"),
    ("bao cao luu chuyen tien te", "B03"),
)


@dataclass(frozen=True, slots=True)
class StatementClassification:
    """Statement classification result for one page."""

    statement: str | None
    method: str  # code_set | fuzzy_title | body_labels | inherited | stop_boundary | none
    detected_codes: tuple[str, ...] = ()
    detail: str = ""


def strip_diacritics(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics (mapping ``đ/Đ`` -> ``d``) for OCR-resilient matching."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", replaced)
    without_marks = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    # Collapse whitespace & common OCR lookalike punctuation
    cleaned = re.sub(r"[^a-z0-9\s/.\-]", " ", without_marks.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_vas_codes_from_table_lines(page_text: str) -> set[str]:
    """Extract plausible VAS line codes from Markdown table cells on a page."""
    codes: set[str] = set()
    all_valid = B01_ANCHOR_CODES | B02_ANCHOR_CODES | B03_DISTINCT_CODES
    for line in page_text.splitlines():
        if not _TABLE_LINE_RE.match(line) or _TABLE_SEP_RE.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        # VAS code column is always among the first 3 cells (col 0, col 1, or col 2)
        for cell in cells[:3]:
            norm_cell = strip_diacritics(cell)
            # Strip OCR prefixes like "so 100", "ma 100"
            norm_cell = re.sub(r"^(?:ma\s+so|ma|so)\s+", "", norm_cell).strip()
            # Reject long narrative cells (only pure code cells or short multi-code OCR cells)
            if not norm_cell or len(norm_cell) > 45:
                continue
            tokens = norm_cell.split()
            if not tokens:
                continue
            if all(_CODE_TOKEN_RE.fullmatch(t) for t in tokens):
                for t in tokens:
                    base = t.lower()
                    if base in all_valid or (base[:-1] in all_valid and base[-1] in {"a", "b"}):
                        codes.add(base)
    return codes


def fuzzy_match_statement_title(page_text: str) -> str | None:
    """Match primary financial statement titles tolerating OCR errors (e.g. ``CÂN ĐÓI``, ``KẾT QUÁ``)."""
    # Inspect heading lines and first ~15 non-empty lines of the page
    candidate_lines: list[str] = []
    non_empty = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    for ln in non_empty[:20]:
        if ln.startswith("#") or len(ln) <= 140:
            candidate_lines.append(ln)
    for ln in non_empty[20:]:
        if ln.startswith("#"):
            candidate_lines.append(ln)

    for raw_ln in candidate_lines:
        if _TABLE_LINE_RE.match(raw_ln):
            continue
        norm = strip_diacritics(raw_ln.lstrip("#").strip())
        if not norm or len(norm) < 12:
            continue
        # Explicit VAS form codes (B 01 - DN, B 02 - DN, B 03 - DN)
        if re.search(r"\bmau\s+so\s+b\s*0?1\b", norm):
            return "B01"
        if re.search(r"\bmau\s+so\s+b\s*0?2\b", norm):
            return "B02"
        if re.search(r"\bmau\s+so\s+b\s*0?3\b", norm):
            return "B03"

        # Direct substring after accent folding (handles CÂN ĐÓI -> can doi, KẾT QUÁ -> ket qua)
        if "bang can doi ke toan" in norm or "tinh hinh tai chinh" in norm:
            return "B01"
        if "ket qua hoat dong kinh doanh" in norm or "ket qua kinh doanh" in norm:
            return "B02"
        if "luu chuyen tien" in norm:
            return "B03"

        # Fuzzy sliding window (handles missing/substituted OCR letters like 'can d0i', 'luu chuen')
        words = norm.split()
        for target, stmt in _FUZZY_TITLE_TARGETS:
            t_words = target.split()
            n_w = len(t_words)
            if len(words) < max(3, n_w - 1):
                continue
            for i in range(0, max(1, len(words) - n_w + 2)):
                window = " ".join(words[i : i + n_w])
                if SequenceMatcher(None, window, target).ratio() >= 0.82:
                    return stmt
    return None


def _has_stop_boundary(page_text: str) -> bool:
    """Return True when the page explicitly starts footnotes/audit/cover/TOC/policy sections."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    for ln in lines[:10]:
        if _TOC_TABLE_RE.match(strip_diacritics(ln).replace(" | ", "|")):
            return True
        if _TABLE_LINE_RE.match(ln):
            cells = [strip_diacritics(c) for c in ln.strip("|").split("|")]
            if len(cells) == 2 and cells[1] == "trang" and cells[0] in {"", "noi dung", "ni dung", "muc luc"}:
                return True
    top_lines = [ln for ln in lines[:12] if not _TABLE_LINE_RE.match(ln)]
    headings = [ln.lstrip("#").strip() for ln in lines if ln.startswith("#")]
    check_blob = strip_diacritics("\n".join([*top_lines, *headings]))
    return bool(_STOP_BOUNDARY_RE.search(check_blob))


def _starts_notes_section(page_text: str) -> bool:
    """Return True when a page marks the beginning of the footnotes (Thuyết minh / B09) section."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    top_lines = [ln for ln in lines[:12] if not _TABLE_LINE_RE.match(ln)]
    headings = [ln.lstrip("#").strip() for ln in lines if ln.startswith("#")]
    check_blob = strip_diacritics("\n".join([*top_lines, *headings]))
    return bool(_NOTES_SECTION_START_RE.search(check_blob))


def _has_table_content(page_text: str) -> bool:
    data_lines = [
        ln for ln in page_text.splitlines()
        if _TABLE_LINE_RE.match(ln) and not _TABLE_SEP_RE.match(ln)
    ]
    return len(data_lines) >= 2


def _classify_ifrs_page(page_text: str, prev_statement: str | None) -> StatementClassification:
    """Classify IFRS pages prioritizing controlled table-body labels over repeated headers."""
    table_lines = [
        ln for ln in page_text.splitlines()
        if _TABLE_LINE_RE.match(ln) and not _TABLE_SEP_RE.match(ln)
    ]
    body_norm = strip_diacritics("\n".join(table_lines))

    # Cash flow body signal overrides misprinted repeated headings (e.g. bctc-ifrs.pdf p.3)
    cf_hits = len(_CASHFLOW_BODY_RE.findall(body_norm))
    if cf_hits >= 2 or "luu chuyen tien tu hoat dong" in body_norm:
        return StatementClassification("IFRS_CF", "body_labels", (), f"cf_hits={cf_hits}")

    bs_hits = len(set(_B01_BODY_RE.findall(body_norm)))
    is_hits = len(set(_B02_BODY_RE.findall(body_norm)))
    if bs_hits >= 2 and bs_hits >= is_hits:
        return StatementClassification("IFRS_BS", "body_labels", (), f"bs_hits={bs_hits}")
    if is_hits >= 2 or "bao cao lai lo" in body_norm or "thu nhap toan dien" in body_norm:
        return StatementClassification("IFRS_IS", "body_labels", (), f"is_hits={is_hits}")

    title = fuzzy_match_statement_title(page_text)
    if title == "B01":
        return StatementClassification("IFRS_BS", "fuzzy_title")
    if title == "B02":
        return StatementClassification("IFRS_IS", "fuzzy_title")
    if title == "B03":
        return StatementClassification("IFRS_CF", "fuzzy_title")

    if prev_statement and prev_statement.startswith("IFRS_") and _has_table_content(page_text):
        return StatementClassification(prev_statement, "inherited", (), "continuation_ifrs")
    return StatementClassification(None, "none")


def classify_page_statement(
    page_text: str,
    *,
    standard: str = "VAS",
    prev_statement: str | None = None,
) -> StatementClassification:
    """Classify a single financial report page without relying on exact verbatim headings."""
    if _has_stop_boundary(page_text):
        return StatementClassification(None, "stop_boundary", (), "notes_or_cover_boundary")

    if standard.strip().upper() == "IFRS":
        return _classify_ifrs_page(page_text, prev_statement)

    codes = extract_vas_codes_from_table_lines(page_text)
    norm_full = strip_diacritics(page_text)
    title_hint = fuzzy_match_statement_title(page_text)

    # 1. Code-set based primary detection (B01 vs B02 vs B03)
    b01_matches = {c for c in codes if c in B01_ANCHOR_CODES or c[:-1] in B01_ANCHOR_CODES}
    b01_totals = codes & B01_KEY_TOTALS
    if len(b01_matches) >= 3 or len(b01_totals) >= 2 or (len(b01_matches) >= 2 and title_hint == "B01"):
        return StatementClassification(
            "B01",
            "code_set",
            tuple(sorted(b01_matches)),
            f"b01_codes={len(b01_matches)},totals={len(b01_totals)}",
        )

    b02_matches = codes & B02_ANCHOR_CODES
    b02_distinct = codes & B02_DISTINCT_CODES
    b02_totals = codes & B02_KEY_TOTALS
    b03_distinct = codes & B03_DISTINCT_CODES
    cf_body_hits = len(_CASHFLOW_BODY_RE.findall(norm_full))
    b02_body_hits = len(_B02_BODY_RE.findall(norm_full))

    # Disambiguate B03 vs B02 when 2-digit codes are present
    if (len(b03_distinct) >= 2 and cf_body_hits >= 1) or (
        title_hint == "B03" and (len(codes) >= 2 or cf_body_hits >= 1)
    ):
        return StatementClassification(
            "B03",
            "code_set" if b03_distinct else "fuzzy_title",
            tuple(sorted(codes)),
            f"b03_distinct={len(b03_distinct)},cf_hits={cf_body_hits}",
        )

    if cf_body_hits >= 2 and b02_body_hits == 0 and _has_table_content(page_text):
        return StatementClassification("B03", "body_labels", tuple(sorted(codes)), f"cf_hits={cf_body_hits}")

    if (len(b02_totals) >= 2 or len(b02_distinct) >= 2 or len(b02_matches) >= 4) and cf_body_hits == 0:
        return StatementClassification(
            "B02",
            "code_set",
            tuple(sorted(b02_matches)),
            f"b02_codes={len(b02_matches)},totals={len(b02_totals)}",
        )

    # 2. Fuzzy title fallback (tolerates OCR errors like CÂN ĐÓI / KẾT QUÁ)
    if title_hint is not None and _has_table_content(page_text):
        return StatementClassification(title_hint, "fuzzy_title", tuple(sorted(codes)), "ocr_tolerant_title")

    # 3. Body-label detection for OCR-rotated / garbled tables without readable codes (e.g. MWG Q2 B02 p.7-8)
    if _has_table_content(page_text):
        if b02_body_hits >= 2 and cf_body_hits == 0:
            return StatementClassification("B02", "body_labels", tuple(sorted(codes)), f"b02_body={b02_body_hits}")
        b01_body_hits = len(set(_B01_BODY_RE.findall(norm_full)))
        if b01_body_hits >= 2 and cf_body_hits == 0:
            return StatementClassification("B01", "body_labels", tuple(sorted(codes)), f"b01_body={b01_body_hits}")

    # 4. Continuation page inheritance from previous page (no heading, still has table rows)
    if prev_statement is not None and _has_table_content(page_text):
        return StatementClassification(
            prev_statement,
            "inherited",
            tuple(sorted(codes)),
            f"inherited_from_prev_page({prev_statement})",
        )

    return StatementClassification(None, "none", tuple(sorted(codes)))


def classify_document_pages(
    pages_text: Mapping[int, str],
    *,
    standard: str = "VAS",
) -> dict[int, StatementClassification]:
    """Classify all pages of a document in ascending page order with continuation inheritance."""
    results: dict[int, StatementClassification] = {}
    prev_stmt: str | None = None
    prev_page: int | None = None
    seen_primary = False
    in_notes_section = False

    for page_num in sorted(pages_text):
        text = pages_text[page_num]
        if seen_primary and _starts_notes_section(text):
            in_notes_section = True
        if in_notes_section:
            results[page_num] = StatementClassification(None, "stop_boundary", (), "in_notes_section")
            prev_stmt = None
            prev_page = page_num
            continue

        # Only inherit across immediately adjacent pages (p-1 -> p)
        carry = prev_stmt if (prev_page is not None and page_num == prev_page + 1) else None
        cls = classify_page_statement(
            text,
            standard=standard,
            prev_statement=carry,
        )
        results[page_num] = cls
        if cls.statement is not None:
            seen_primary = True
        prev_stmt = cls.statement
        prev_page = page_num
    return results
