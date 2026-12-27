"""Focused verification rules for sign, currency unit/rounding, period dates, and report scope.

Supports ``src.generation.number_verifier`` with deterministic, fail-closed checks:
- Accounting negative sign detection (parentheses ``(123.456)``, minus ``-123.456``,
  and Vietnamese loss/outflow prose cues).
- Currency unit scale detection (``VND``, ``nghìn VND``, ``triệu VND``, ``tỷ VND``, ``%``)
  and decimal-precision-aware rounding tolerance.
- Multi-period date/column disambiguation (``31/12/2024`` vs ``01/01/2024``, ``Năm 2024``
  vs ``Năm 2023``, single-quarter ``Quý 2/2024`` vs cumulative ``6 tháng đầu năm``).
- Report consolidation (``hợp nhất`` vs ``riêng lẻ``) and accounting standard
  (``VAS`` vs ``IFRS``) consistency checks.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

# ---------------------------------------------------------------------------
# Sign detection
# ---------------------------------------------------------------------------

_NEGATIVE_PROSE_CUE_RE = re.compile(
    r"(?i)(?:\b(?:lỗ|âm|giảm|thiếu\s+hụt|chi\s+ra|chi\s+trả|tiền\s+chi|"
    r"chi\s+phí|giá\s+vốn|khấu\s+hao|"
    r"hao\s+mòn|khấu\s+hao\s+lũy\s+kế|khấu\s+trừ|lưu\s+chuyển\s+tiền\s+thuần\s+âm|"
    r"loss|negative|deficit|outflow|expense|cost\s+of\s+sales)\b)"
)
_POSITIVE_PROSE_CUE_RE = re.compile(
    r"(?i)(?:\b(?:lãi(?!\s*/\s*lỗ|\s+cơ\s+bản|\s+vay|\s+tiền\s+gửi|\s+suất)|"
    r"dương|thặng\s+dư|lợi\s+nhuận\s+dương|positive|surplus)\b)"
)


def is_negative_token(raw_token: str) -> bool:
    """Return True if ``raw_token`` carries an explicit minus sign or accounting parentheses."""
    s = raw_token.strip()
    if s.startswith("(") and s.endswith(")"):
        return True
    return s.startswith("-")


def is_explicit_positive_token(raw_token: str) -> bool:
    """Return True if ``raw_token`` starts with an explicit ``+`` sign."""
    return raw_token.strip().startswith("+")


def has_negative_prose_cue(left_context: str) -> bool:
    """Return True if the prose immediately before a figure expresses a loss/negative/outflow."""
    norm = unicodedata.normalize("NFC", left_context)
    return bool(_NEGATIVE_PROSE_CUE_RE.search(norm))


def has_positive_prose_cue(left_context: str) -> bool:
    """Return True if the prose immediately before a figure explicitly claims a gain/positive."""
    norm = unicodedata.normalize("NFC", left_context)
    return bool(_POSITIVE_PROSE_CUE_RE.search(norm))


def sign_matches_occurrence(
    *,
    source_is_negative: bool,
    token_is_negative: bool,
    token_is_explicit_pos: bool,
    left_context: str,
) -> bool:
    """Verify whether an answer figure's sign agrees with a source cell/prose sign."""
    if source_is_negative:
        if token_is_explicit_pos:
            return False
        if token_is_negative:
            return True
        # Natural Vietnamese phrasing (e.g. "lỗ 238.779.728 VND", "hao mòn 74.977.752.210")
        # is allowed ONLY when negative prose cue is present AND no explicit positive claim.
        return has_negative_prose_cue(left_context) and not has_positive_prose_cue(left_context)

    # Source is non-negative: answer MUST NOT flip it negative
    return not token_is_negative


# ---------------------------------------------------------------------------
# Currency unit scale & decimal-precision rounding tolerance
# ---------------------------------------------------------------------------

UNIT_SCALE_VND = 1
UNIT_SCALE_THOUSAND = 1_000
UNIT_SCALE_MILLION = 1_000_000
UNIT_SCALE_BILLION = 1_000_000_000

_UNIT_SCALE_LABELS: dict[int, str] = {
    UNIT_SCALE_VND: "VND",
    UNIT_SCALE_THOUSAND: "nghìn VND",
    UNIT_SCALE_MILLION: "triệu VND",
    UNIT_SCALE_BILLION: "tỷ VND",
}

_DECLARED_UNIT_LINE_RE = re.compile(
    r"(?i)(?:đơn\s*vị\s*tính|đơn\s*vị|unit)\s*[:\-]?\s*([^\n|]{2,40})"
)
_BILLION_UNIT_RE = re.compile(r"(?i)\btỷ\s*(?:vnd|vnđ|đồng|đ\b)")
_MILLION_UNIT_RE = re.compile(r"(?i)\btriệu\s*(?:vnd|vnđ|đồng|đ\b)")
_THOUSAND_UNIT_RE = re.compile(r"(?i)\b(?:nghìn|ngàn)\s*(?:vnd|vnđ|đồng|đ\b)")
_PLAIN_VND_RE = re.compile(
    r"(?i)(?<!tỷ\s)(?<!triệu\s)(?<!nghìn\s)(?<!ngàn\s)\b(?:vnd|vnđ|đồng\s+việt\s+nam)\b"
)

_ANSWER_UNIT_HEAD_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?P<per_share>(?:vnd|vnđ|đồng)\s*/\s*(?:cp|cổ\s*phiếu)|cổ\s*phiếu)"
    r"|(?P<pct>%|phần\s+trăm)"
    r"|(?P<ratio>lần\b|x\b)"
    r"|(?P<billion>tỷ(?:\s*(?:vnd|vnđ|đồng|đ\b))?)"
    r"|(?P<million>triệu(?:\s*(?:vnd|vnđ|đồng|đ\b))?)"
    r"|(?P<thousand>(?:nghìn|ngàn)(?:\s*(?:vnd|vnđ|đồng|đ\b))?)"
    r"|(?P<vnd>(?:vnd|vnđ|đồng)(?!\s*/))"
    r")"
)


def unit_scale_label(scale: int | None) -> str:
    if scale is None:
        return "không rõ"
    return _UNIT_SCALE_LABELS.get(scale, f"×{scale}")


def detect_unit_scale_in_text(text: str) -> int | None:
    """Detect currency unit scale declared in a table column header or chunk header."""
    if not text:
        return None
    norm = unicodedata.normalize("NFC", text)
    if _BILLION_UNIT_RE.search(norm):
        return UNIT_SCALE_BILLION
    if _MILLION_UNIT_RE.search(norm):
        return UNIT_SCALE_MILLION
    if _THOUSAND_UNIT_RE.search(norm):
        return UNIT_SCALE_THOUSAND
    if _PLAIN_VND_RE.search(norm):
        return UNIT_SCALE_VND
    return None


def detect_chunk_unit_scale(chunk_text: str) -> int | None:
    """Detect the document/table currency unit scale from explicit headers in a chunk."""
    norm = unicodedata.normalize("NFC", chunk_text)
    head = norm[:1000]
    m_decl = _DECLARED_UNIT_LINE_RE.search(head)
    if m_decl:
        found = detect_unit_scale_in_text(m_decl.group(1))
        if found is not None:
            return found
    # Check Markdown table header lines (first 25 lines)
    lines = norm.splitlines()
    for idx, line in enumerate(lines[:25]):
        stripped = line.strip()
        if stripped.startswith("|") and idx + 1 < len(lines) and "---" in lines[idx + 1]:
            found = detect_unit_scale_in_text(stripped)
            if found is not None:
                return found
    return detect_unit_scale_in_text(head[:400])


def extract_answer_unit_after(raw_token: str, after_text: str) -> tuple[str | None, int | None]:
    """Extract the unit immediately following ``raw_token`` in the answer.

    Returns ``(unit_kind, currency_scale)``, where ``unit_kind`` is one of
    ``"pct"``, ``"ratio"``, ``"per_share"``, ``"currency"``, or ``None``.
    """
    if "%" in raw_token:
        return "pct", None
    window = unicodedata.normalize("NFC", after_text[:32])
    m = _ANSWER_UNIT_HEAD_RE.match(window)
    if not m:
        return None, None
    if m.group("per_share"):
        return "per_share", None
    if m.group("pct"):
        return "pct", None
    if m.group("ratio"):
        return "ratio", None
    if m.group("billion"):
        return "currency", UNIT_SCALE_BILLION
    if m.group("million"):
        return "currency", UNIT_SCALE_MILLION
    if m.group("thousand"):
        return "currency", UNIT_SCALE_THOUSAND
    if m.group("vnd"):
        return "currency", UNIT_SCALE_VND
    return None, None


def decimal_places_of_token(raw_token: str, canonical: str) -> int:
    """Return the number of explicit decimal digits written in ``raw_token``.

    Preserves trailing zeros (e.g., ``"804,20"`` -> ``2``) so rounding tolerance
    reflects the exact display precision of the answer.
    """
    s = raw_token.strip().strip("()%+- ")
    if "." in canonical:
        # Canonical already indicates a decimal fraction; recover original displayed dp
        sep = "," if s.rfind(",") > s.rfind(".") else "."
        if sep in s:
            return len(s.rsplit(sep, 1)[1])
        return len(canonical.split(".", 1)[1])
    # Handle trailing-zero decimals like "804,00" or "5.0"
    if "," in s and "." not in s:
        right = s.rsplit(",", 1)[1]
        if len(right) != 3:
            return len(right)
    elif "." in s and "," not in s and s.count(".") == 1:
        right = s.rsplit(".", 1)[1]
        if len(right) != 3:
            return len(right)
    elif "." in s and "," in s:
        sep = "," if s.rfind(",") > s.rfind(".") else "."
        return len(s.rsplit(sep, 1)[1])
    return 0


def rounding_tolerance(
    raw_token: str,
    canonical: str,
    expected_val: Decimal,
    *,
    is_unit_conversion: bool = False,
    is_pct_or_ratio: bool = False,
) -> Decimal:
    """Compute tight rounding tolerance based on displayed decimal places ``dp``.

    Standard round-half-up error is ``<= 0.5 * 10^(-dp)``. We allow a tight margin
    (``1.05 * 10^(-dp)`` for ``dp >= 1`` and ``0.55`` for integer-rounded conversions)
    so legitimate rounding (e.g. ``804.254B -> 804,25 tỷ`` or ``804,3 tỷ`` or ``804 tỷ``)
    passes while material distortion (e.g. ``804,50 tỷ`` or ``805 tỷ``) is rejected.
    """
    dp = decimal_places_of_token(raw_token, canonical)
    if dp >= 1:
        step = Decimal("10") ** (-dp)
        # Allow half-step rounding plus minimal truncation/intermediate rounding slack
        base = step * Decimal("1.05")
        if is_pct_or_ratio:
            return max(base, Decimal("0.02") if dp >= 2 else Decimal("0.11"))
        return base
    # dp == 0 (integer)
    if is_unit_conversion:
        return Decimal("0.55")
    if is_pct_or_ratio:
        return Decimal("0.55")
    # Same-unit integer sum/diff (e.g., VND exact arithmetic): allow at most ±1 VND rounding
    return Decimal("1") if abs(expected_val) >= 100 else Decimal("0.05")


# ---------------------------------------------------------------------------
# Multi-period date & cumulative disambiguation
# ---------------------------------------------------------------------------

_DATE_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20[1-3]\d)\b")
_DATE_VI_RE = re.compile(r"(?i)\bngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(20[1-3]\d)\b")
_YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")
_Q_NUM_RE = re.compile(r"(?i)\b(?:quý|quy|q)\s*([1-4])\b")
_Q_ROMAN_RE = re.compile(r"(?i)\b(?:quý|quy)\s*(iv|iii|ii|i)\b")
_ROMAN_MAP = {"i": 1, "ii": 2, "iii": 3, "iv": 4}

_OPENING_CUE_RE = re.compile(
    r"(?i)\b(?:đầu\s+năm|dau\s+nam|đầu\s+kỳ|dau\s+ky|kỳ\s+trước|ky\s+truoc|"
    r"năm\s+trước|nam\s+truoc|số\s+đầu\s+năm|so\s+dau\s+nam)\b"
)
_CLOSING_CUE_RE = re.compile(
    r"(?i)\b(?:cuối\s+kỳ|cuoi\s+ky|cuối\s+năm|cuoi\s+nam|kỳ\s+này|ky\s+nay|"
    r"năm\s+nay|nam\s+nay|số\s+cuối\s+kỳ|so\s+cuoi\s+ky)\b"
)
_CUMULATIVE_6M_RE = re.compile(
    r"(?i)\b(?:6\s*tháng|sáu\s*tháng|sau\s*thang|bán\s*niên|ban\s*nien|lũy\s*kế\s*6|luy\s*ke\s*6)\b"
)
_CUMULATIVE_9M_RE = re.compile(
    r"(?i)\b(?:9\s*tháng|chín\s*tháng|chin\s*thang|lũy\s*kế\s*9|luy\s*ke\s*9)\b"
)
_CUMULATIVE_ANY_RE = re.compile(
    r"(?i)\b(?:lũy\s*kế|luy\s*ke|6\s*tháng|sáu\s*tháng|sau\s*thang|bán\s*niên|ban\s*nien|"
    r"9\s*tháng|chín\s*tháng|chin\s*thang|cả\s*năm|ca\s*nam|cho\s+năm)\b"
)
_SINGLE_QUARTER_RE = re.compile(
    r"(?i)\b(?:quý\s*(?:[1-4]|iv|iii|ii|i)|q\s*[1-4]|ba\s+tháng|3\s+tháng)\b"
)


@dataclass(frozen=True, slots=True)
class PeriodSpec:
    """Structured reporting-period cues extracted from a column header, query, or answer clause."""

    years: frozenset[int] = frozenset()
    quarters: frozenset[int] = frozenset()
    dates: frozenset[tuple[int, int, int]] = frozenset()  # (day, month, year)
    is_cumulative: bool | None = None
    cum_months: int | None = None  # 6 or 9 when explicit
    is_ending: bool | None = None  # True=closing/31-12, False=opening/01-01

    @property
    def is_empty(self) -> bool:
        return (
            not self.years
            and not self.quarters
            and not self.dates
            and self.is_cumulative is None
            and self.is_ending is None
        )


def extract_period_spec(text: str) -> PeriodSpec:
    """Extract dates, years, quarters, cumulative-vs-single-quarter, and opening-vs-closing cues."""
    if not text:
        return PeriodSpec()
    norm = unicodedata.normalize("NFC", text)
    years = frozenset(int(y) for y in _YEAR_RE.findall(norm))

    dates_set: set[tuple[int, int, int]] = set()
    for d, m, y in _DATE_SLASH_RE.findall(norm):
        dates_set.add((int(d), int(m), int(y)))
    for d, m, y in _DATE_VI_RE.findall(norm):
        dates_set.add((int(d), int(m), int(y)))
    dates = frozenset(dates_set)

    cum_months: int | None = None
    if _CUMULATIVE_6M_RE.search(norm):
        cum_months = 6
    elif _CUMULATIVE_9M_RE.search(norm):
        cum_months = 9

    has_cum = bool(_CUMULATIVE_ANY_RE.search(norm))
    has_single_q = bool(_SINGLE_QUARTER_RE.search(norm))
    is_cum: bool | None = None
    if has_cum and not has_single_q:
        is_cum = True
    elif has_cum and cum_months is not None:
        # e.g. "lũy kế 6 tháng đầu năm" or "6 tháng kết thúc 30/06/2024" -> cumulative
        is_cum = True
    elif has_single_q and not has_cum:
        is_cum = False

    quarters_set: set[int] = set()
    for q in _Q_NUM_RE.findall(norm):
        quarters_set.add(int(q))
    for qr in _Q_ROMAN_RE.findall(norm):
        mapped = _ROMAN_MAP.get(qr.lower())
        if mapped is not None:
            quarters_set.add(mapped)
    # Only infer quarter from balance/cutoff dates when NOT explicitly a 6m/9m cumulative period
    if is_cum is not True:
        for d, m, _y in dates:
            if (d, m) == (31, 3):
                quarters_set.add(1)
            elif (d, m) == (30, 6):
                quarters_set.add(2)
            elif (d, m) == (30, 9):
                quarters_set.add(3)

    is_ending: bool | None = None
    has_open_cue = bool(_OPENING_CUE_RE.search(norm))
    has_close_cue = bool(_CLOSING_CUE_RE.search(norm))
    has_jan1 = any((d, m) == (1, 1) for d, m, _ in dates)
    has_non_jan1_cutoff = any((d, m) in {(31, 12), (31, 3), (30, 6), (30, 9)} for d, m, _ in dates)

    if (has_open_cue or has_jan1) and not (has_close_cue or has_non_jan1_cutoff):
        is_ending = False
    elif (has_close_cue or has_non_jan1_cutoff) and not (has_open_cue or has_jan1):
        is_ending = True

    return PeriodSpec(
        years=years,
        quarters=frozenset(quarters_set),
        dates=dates,
        is_cumulative=is_cum,
        cum_months=cum_months,
        is_ending=is_ending,
    )


def col_matches_period_spec(
    col_spec: PeriodSpec,
    target_spec: PeriodSpec,
    *,
    allow_prior_year: bool = False,
) -> bool:
    """Return True if a table column's ``PeriodSpec`` is compatible with ``target_spec``."""
    if col_spec.is_empty or target_spec.is_empty:
        return True

    # 1. Exact calendar dates (catches 31/12/2024 vs 01/01/2024 within the SAME year 2024!)
    if col_spec.dates and target_spec.dates:
        if allow_prior_year:
            expanded_dates = set(target_spec.dates)
            for d, m, y in target_spec.dates:
                expanded_dates.add((d, m, y - 1))
                expanded_dates.add((1, 1, y))
            if not (col_spec.dates & expanded_dates):
                return False
        else:
            if not (col_spec.dates & target_spec.dates):
                return False

    # 2. Opening vs closing balance (e.g. "01/01/2024" / "Số đầu năm" vs "31/12/2024" / "Số cuối kỳ")
    if not allow_prior_year and col_spec.is_ending is not None and target_spec.is_ending is not None:
        if col_spec.is_ending != target_spec.is_ending:
            return False
    elif not allow_prior_year and col_spec.is_ending is False and target_spec.is_ending is None:
        # Opening column ("01/01/2024" or "Số đầu năm") rejected when target asks for a year/period
        # without any opening cue
        if target_spec.years or target_spec.quarters:
            return False

    # 3. Years (e.g. Năm 2024 vs Năm 2023)
    if col_spec.years and target_spec.years:
        allowed_years = set(target_spec.years)
        if allow_prior_year:
            allowed_years.update(y - 1 for y in target_spec.years)
        if not (col_spec.years & allowed_years):
            return False

    # 4. Cumulative vs single quarter (e.g. Quý 2/2024 vs Lũy kế 6 tháng đầu năm 2024)
    if col_spec.is_cumulative is not None and target_spec.is_cumulative is not None:
        if col_spec.is_cumulative != target_spec.is_cumulative:
            return False
    elif (
        col_spec.is_cumulative is True
        and target_spec.quarters
        and target_spec.is_cumulative is not True
        and not allow_prior_year
    ):
        return False

    if (
        col_spec.cum_months is not None
        and target_spec.cum_months is not None
        and col_spec.cum_months != target_spec.cum_months
    ):
        return False

    # 5. Quarters
    if (
        col_spec.quarters
        and target_spec.quarters
        and col_spec.is_cumulative is not True
        and target_spec.is_cumulative is not True
    ):
        if not (col_spec.quarters & target_spec.quarters):
            return False

    return True


# ---------------------------------------------------------------------------
# Report consolidation (consolidated vs separate) & standard (VAS vs IFRS)
# ---------------------------------------------------------------------------

_CONSOLIDATED_RE = re.compile(r"(?i)\b(?:hợp\s*nhất|hop\s*nhat|hopnhat|consolidated)\b")
_SEPARATE_RE = re.compile(
    r"(?i)(?:"
    r"\briêng\s+lẻ\b|\brieng\s+le\b"
    r"|\bbáo\s+cáo\s+(?:tài\s+chính|kết\s+quả\s+hoạt\s+động\s+kinh\s+doanh|lưu\s+chuyển\s+tiền\s+tệ)\s+riêng\b"
    r"|\bbảng\s+cân\s+đối\s+kế\s+toán\s+riêng\b"
    r"|\bbctc\s+riêng\b|\bbáo\s+cáo\s+riêng\b|\bsố\s+liệu\s+riêng\b"
    r"|\bbao\s+cao\s+(?:tai\s+chinh\s+)?rieng\b|\bbctc\s+rieng\b"
    r"|\bseparate\s+financial\s+statements?\b|\bstandalone\b"
    r"|(?:^|[_\-\s])rieng(?:le)?(?:$|[_\-\s.])"
    r")"
)
_IFRS_RE = re.compile(
    r"(?i)\b(?:ifrs|chuẩn\s+mực\s+báo\s+cáo\s+tài\s+chính\s+quốc\s+tế|"
    r"international\s+financial\s+reporting\s+standards)\b"
)
_VAS_RE = re.compile(
    r"(?i)(?:\bvas\b|"
    r"chuẩn\s+mực\s+kế\s+toán(?:\s*,\s*chế\s+độ\s+kế\s+toán(?:\s+doanh\s+nghiệp)?)?\s+việt\s+nam|"
    r"chế\s+độ\s+kế\s+toán\s+doanh\s+nghiệp\s+việt\s+nam|"
    r"thông\s+tư\s*(?:200|202)/2014|"
    r"mẫu\s+số\s*b\s*0[1-9][a-z]?\s*[-–]\s*dn)"
)


def detect_consolidation_modes(texts: Sequence[str]) -> frozenset[str]:
    """Detect ``consolidated`` and/or ``separate`` markers across text snippets or filenames."""
    modes: set[str] = set()
    for text in texts:
        norm = unicodedata.normalize("NFC", text or "")
        if _CONSOLIDATED_RE.search(norm):
            modes.add("consolidated")
        if _SEPARATE_RE.search(norm):
            modes.add("separate")
    return frozenset(modes)


def detect_accounting_standards(texts: Sequence[str]) -> frozenset[str]:
    """Detect ``VAS`` and/or ``IFRS`` markers across text snippets or filenames."""
    standards: set[str] = set()
    for text in texts:
        norm = unicodedata.normalize("NFC", text or "")
        if _IFRS_RE.search(norm):
            standards.add("IFRS")
        if _VAS_RE.search(norm):
            standards.add("VAS")
    return frozenset(standards)


def check_report_scope_consistency(
    *,
    query: str | None,
    answer: str,
    cited_chunk_texts: Sequence[str],
    cited_source_files: Sequence[str] = (),
) -> list[str]:
    """Check consolidated-vs-separate and VAS-vs-IFRS agreement between request/answer and sources.

    Fails closed when the query or answer asserts a report type (e.g. ``riêng lẻ``) or
    accounting standard (e.g. ``IFRS`` / ``VAS``) that conflicts with or lacks backing
    evidence in the cited sources.
    """
    issues: list[str] = []
    source_blobs = [*cited_chunk_texts, *cited_source_files]
    source_consol = detect_consolidation_modes(source_blobs)
    source_standards = detect_accounting_standards(source_blobs)

    claim_texts = [t for t in (query, answer) if t]
    claim_consol = detect_consolidation_modes(claim_texts)
    claim_standards = detect_accounting_standards(claim_texts)

    # 1. Consolidated vs Separate check
    if "separate" in claim_consol and "consolidated" not in claim_consol:
        if "separate" not in source_consol:
            src_desc = ", ".join(sorted(source_consol)) or "không nêu báo cáo riêng lẻ"
            issues.append(
                f"lệch phạm vi báo cáo: yêu cầu/trả lời BCTC riêng lẻ nhưng nguồn trích là ({src_desc})"
            )
    elif "consolidated" in claim_consol and "separate" not in claim_consol:
        if "separate" in source_consol and "consolidated" not in source_consol:
            issues.append(
                "lệch phạm vi báo cáo: yêu cầu/trả lời BCTC hợp nhất nhưng nguồn trích là báo cáo riêng lẻ"
            )

    # 2. VAS vs IFRS check
    if "IFRS" in claim_standards and "VAS" not in claim_standards:
        if "IFRS" not in source_standards:
            src_desc = ", ".join(sorted(source_standards)) or "không nêu chuẩn mực IFRS"
            issues.append(
                f"lệch chuẩn mực kế toán: yêu cầu/trả lời theo IFRS nhưng nguồn trích là ({src_desc})"
            )
    elif "VAS" in claim_standards and "IFRS" not in claim_standards:
        if "IFRS" in source_standards and "VAS" not in source_standards:
            issues.append(
                "lệch chuẩn mực kế toán: yêu cầu/trả lời theo VAS nhưng nguồn trích là IFRS"
            )

    return issues
