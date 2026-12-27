"""Structured financial query parser for Fact Store routing (Phase B2).

Strictly REUSES ``src.retrieval.scope_parser`` and ``src.retrieval.entity_registry``
via read-only imports without modifying them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from src.facts.statement_classifier import strip_diacritics
from src.factstore.synonyms import (
    DEFAULT_METRIC_SYNONYMS_PATH,
    MetricSpec,
    MetricSynonymCatalog,
    NonBctcMetricRule,
    load_metric_synonyms,
)
from src.retrieval.entity_registry import EntityRegistry, get_default_registry
from src.retrieval.scope_parser import detect_query_scope

_QUARTER_END_MD: dict[int, str] = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
_DATE_DMY_RE = re.compile(r"\b(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(20\d{2})\b")
_DATE_VN_RE = re.compile(r"\bngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(20\d{2})\b")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_QUARTER_RE = re.compile(r"\b(?:quy|q)\s*([1-4]|iv|iii|ii|i)\b")
_ROMAN_Q = {"i": 1, "ii": 2, "iii": 3, "iv": 4}

_VAS_EXPLICIT_RE = re.compile(
    r"\b(?:vas|chuan\s+muc\s+ke\s+toan\s+viet\s+nam)\b"
)
_IFRS_EXPLICIT_RE = re.compile(
    r"\b(?:ifrs|chuan\s+muc\s+bao\s+cao\s+tai\s+chinh\s+quoc\s+te)\b"
)
_SEPARATE_STMT_RE = re.compile(
    r"\b(?:rieng\s+le|bao\s+cao\s+tai\s+chinh\s+rieng|bctc\s+rieng)\b"
)
_QUALITATIVE_RE = re.compile(
    r"\b(?:phuong\s+phap|chinh\s+sach|thuyet\s+minh|ten\s+truoc\s+day|"
    r"dang\s+ky\s+doanh\s+nghiep|so\s+dang\s+ky|chuan\s+muc\s+nao|"
    r"ap\s+dung\s+cho\s+ky|kiem\s+toan\s+vien|tru\s+so|nganh\s+nghe)\b"
)
_DIFF_CUE_RE = re.compile(
    r"\b(?:tang\s+bao\s+nhieu|giam\s+bao\s+nhieu|tang\s+hay\s+giam|"
    r"thay\s+doi\s+the\s+nao|thay\s+doi\s+bao\s+nhieu|chenh\s+lech|"
    r"so\s+voi|cung\s+ky|tang\s+truong|bien\s+dong|giua\s+.*va\s+)\b"
)
_PCT_CUE_RE = re.compile(r"(?:%|\bphan\s+tram\b|\bty\s+le\s+(?:tang|giam|thay\s+doi)\b|\btang\s+truong\b)")
_OPENING_CUE_RE = re.compile(r"\b(?:dau\s+nam|so\s+dau\s+nam)\b")
_CUMULATIVE_CUE_RE = re.compile(r"\b(?:luy\s+ke|chin\s+thang|9\s+thang|sau\s+thang|6\s+thang|ca\s+nam)\b")
_FPT_CORP_TRAP_RE = re.compile(r"\b(?:tap\s+doan\s+fpt|fpt\s+corp)\b")


@dataclass(frozen=True, slots=True)
class ParsedFactQuery:
    """Structured representation of a user question for deterministic Fact Store routing."""

    raw_query: str
    company_tags: tuple[str, ...]
    explicit_standard: Literal["VAS", "IFRS"] | None
    asks_separate_statement: bool
    asks_qualitative: bool
    has_fpt_corp_trap: bool
    operation: Literal["lookup", "diff", "pct_change", "compare_companies"]
    wants_pct: bool
    period_type: str  # annual | quarter | cumulative | unknown
    period_year: int | None
    prior_year: int | None
    period_quarter: int | None
    period_end: str | None
    prior_period_end: str | None
    wants_cumulative: bool
    wants_quarter_only: bool
    compare_vs_opening: bool
    metrics: tuple[MetricSpec, ...]
    non_bctc_hit: NonBctcMetricRule | None


def _extract_iso_dates(norm_q: str) -> list[str]:
    dates: list[str] = []
    for m in _DATE_DMY_RE.finditer(norm_q):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            iso = f"{y:04d}-{mo:02d}-{d:02d}"
            if iso not in dates:
                dates.append(iso)
    for m in _DATE_VN_RE.finditer(norm_q):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            iso = f"{y:04d}-{mo:02d}-{d:02d}"
            if iso not in dates:
                dates.append(iso)
    return sorted(dates)


def parse_fact_query(
    query: str,
    *,
    registry: EntityRegistry | None = None,
    synonyms: MetricSynonymCatalog | None = None,
) -> ParsedFactQuery:
    """Parse a Vietnamese financial query into structured company, period, metric & operation fields."""
    reg = registry or get_default_registry()
    syn_cat = synonyms or load_metric_synonyms(DEFAULT_METRIC_SYNONYMS_PATH)

    scope = detect_query_scope(query, registry=reg)
    norm = strip_diacritics(unicodedata.normalize("NFC", query))

    standard_tags = reg.standard_tags()
    company_tags = tuple(t for t in scope.entity_tags if t not in standard_tags)

    explicit_std: Literal["VAS", "IFRS"] | None = None
    if _IFRS_EXPLICIT_RE.search(norm) or "ifrs" in scope.entity_tags:
        explicit_std = "IFRS"
    elif _VAS_EXPLICIT_RE.search(norm):
        explicit_std = "VAS"

    asks_separate = bool(_SEPARATE_STMT_RE.search(norm))
    asks_qual = bool(_QUALITATIVE_RE.search(norm))
    has_fpt_corp_trap = bool(_FPT_CORP_TRAP_RE.search(norm)) and "fpt is" not in norm

    non_bctc = syn_cat.detect_non_bctc(query) if not asks_qual else None
    matched_metrics = tuple(syn_cat.match_metrics(query))

    # Extract explicit dates, years, quarter, and cumulative/quarter column cues
    iso_dates = _extract_iso_dates(norm)
    years = sorted({int(y) for y in _YEAR_RE.findall(norm)})

    q_match = _QUARTER_RE.search(norm)
    quarter: int | None = scope.period.quarter
    if quarter is None and q_match:
        tok = q_match.group(1).lower()
        quarter = int(tok) if tok.isdigit() else _ROMAN_Q.get(tok)

    wants_cum = bool(_CUMULATIVE_CUE_RE.search(norm))
    # "quý 4 năm 2024" without "lũy kế" / "cả năm" -> wants_quarter_only
    wants_q_only = (quarter is not None) and (not wants_cum) and not any(
        d.endswith("-12-31") and not q_match for d in iso_dates
    )
    if re.search(r"\b(?:chin|9)\s+thang\b", norm) and quarter is None:
        quarter = 3
        wants_cum = True
        wants_q_only = False
    elif re.search(r"\b(?:sau|6)\s+thang\b", norm) and quarter is None:
        quarter = 2
        wants_cum = True
        wants_q_only = False

    compare_vs_opening = bool(_OPENING_CUE_RE.search(norm))
    has_diff_cue = bool(_DIFF_CUE_RE.search(norm))
    wants_pct = bool(_PCT_CUE_RE.search(norm))

    period_year = years[-1] if years else scope.period.year
    prior_year: int | None = years[0] if len(years) >= 2 else None

    period_end: str | None = None
    prior_period_end: str | None = None
    if len(iso_dates) >= 2:
        prior_period_end = iso_dates[0]
        period_end = iso_dates[-1]
    elif len(iso_dates) == 1:
        period_end = iso_dates[0]
    elif quarter is not None and period_year is not None:
        period_end = f"{period_year:04d}-{_QUARTER_END_MD[quarter]}"
        if prior_year is not None and prior_year != period_year:
            prior_period_end = f"{prior_year:04d}-{_QUARTER_END_MD[quarter]}"
    elif period_year is not None:
        period_end = f"{period_year:04d}-12-31"
        if prior_year is not None and prior_year != period_year:
            prior_period_end = f"{prior_year:04d}-12-31"

    # Infer period_type cleanly
    if wants_cum:
        ptype = "cumulative"
    elif wants_q_only:
        ptype = "quarter"
    elif period_end is not None:
        mm_dd = period_end[5:]
        ptype = "annual" if mm_dd == "12-31" else "quarter"
    else:
        ptype = scope.period.period_type

    # Determine operation
    if len(company_tags) >= 2 and (scope.is_comparison or has_diff_cue or "so sanh" in norm):
        operation: Literal["lookup", "diff", "pct_change", "compare_companies"] = "compare_companies"
    elif has_diff_cue or len(iso_dates) >= 2 or (prior_year is not None and prior_year != period_year):
        operation = "pct_change" if wants_pct else "diff"
    else:
        operation = "lookup"

    # If comparison asks "... tăng bao nhiêu trong năm 2024" or "... so với đầu năm" with 1 year
    if operation in {"diff", "pct_change"} and prior_period_end is None and period_end is not None:
        cur_y = int(period_end[:4])
        if compare_vs_opening:
            prior_period_end = f"{cur_y - 1:04d}-12-31"
            prior_year = cur_y - 1
        else:
            prior_period_end = f"{cur_y - 1:04d}-{period_end[5:]}"
            prior_year = cur_y - 1

    return ParsedFactQuery(
        raw_query=query,
        company_tags=company_tags,
        explicit_standard=explicit_std,
        asks_separate_statement=asks_separate,
        asks_qualitative=asks_qual,
        has_fpt_corp_trap=has_fpt_corp_trap,
        operation=operation,
        wants_pct=wants_pct,
        period_type=ptype,
        period_year=period_year,
        prior_year=prior_year,
        period_quarter=quarter,
        period_end=period_end,
        prior_period_end=prior_period_end,
        wants_cumulative=wants_cum,
        wants_quarter_only=wants_q_only,
        compare_vs_opening=compare_vs_opening,
        metrics=matched_metrics,
        non_bctc_hit=non_bctc,
    )
