"""Financial query scope, reporting period, entity & primary-statement classification.

Provides pure, stateless helpers used by ``src.retrieval.hybrid_search``:
- Vietnamese + financial number tokenization (``tokenize_vi``)
- Reporting period detection for queries and PDF covers (``detect_query_period``,
  ``detect_document_period``)
- Dynamic entity/standard scope inference via ``EntityRegistry`` (``detect_entity_tags``,
  ``detect_query_scope``)
- Primary financial statement intent & page classification (`B01`/`B02`/`B03` & IFRS)
- Entity/period matching predicates and Q4 year-end fallback cue detection.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from src.retrieval.entity_registry import EntityRegistry, get_default_registry

PeriodType = Literal["annual", "quarter", "unknown"]
StatementIntent = Literal["income_statement", "balance_sheet", "cash_flow"]

_TOKEN_RE = re.compile(r"[0-9a-zà-ỹ]+(?:[.,/%-][0-9a-zà-ỹ]+)*")
_FORMATTED_NUM_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")

_QUARTER_NUM_RE = re.compile(r"(?:^|[\s_\-/(\[])(?:quý|quy|q)\s*([1-4])(?:$|[\s_\-/)\],.;:])")
_INTERIM_RE = re.compile(
    r"\b(?:giữa niên độ|bán niên|kỳ kế toán\s+(?:ba|3|sáu|6|chín|9)\s+tháng|"
    r"ba tháng kết thúc|sáu tháng kết thúc|chín tháng kết thúc|"
    r"lũy kế 6 tháng|lũy kế 9 tháng|"
    r"kết thúc ngày\s+(?:31/0?3|31 tháng 3|30/0?6|30 tháng 6|30/0?9|30 tháng 9)|"
    r"(?:tại ngày\s+)?(?:31/0?3(?:/20\d{2})?|30/0?6(?:/20\d{2})?|30/0?9(?:/20\d{2})?))\b"
)
_ANNUAL_STRONG_RE = re.compile(
    r"\b(?:cả năm|báo cáo năm|năm tài chính kết thúc|cho năm kết thúc|"
    r"tại ngày 31 tháng 12|31/12(?:/20\d{2})?|31 tháng 12)\b"
)
_Q4_ANNUAL_END_RE = re.compile(
    r"\b(?:31/12(?:/20\d{2})?|31 tháng 12(?:\s+năm\s+20\d{2})?|"
    r"cuối năm(?:\s+20\d{2})?|lũy kế(?:\s+cả)?\s+năm(?:\s+20\d{2})?)\b"
)
_YEAR_EXPLICIT_RE = re.compile(r"\bnăm\s*(20\d{2})\b")
_YEAR_ANY_RE = re.compile(r"\b(20[1-3]\d)\b")
_COMPARISON_RE = re.compile(
    r"\b(?:so sánh|đối chiếu|giữa các công ty|các doanh nghiệp|tất cả công ty|compare|versus|vs\.?)\b"
)

_QUALITATIVE_INTENT_RE = re.compile(
    r"\b(?:phương pháp|chính sách|thuyết minh|tên trước đây|đăng ký doanh nghiệp|"
    r"chuẩn mực nào|áp dụng cho kỳ)\b"
)
_INCOME_STATEMENT_INTENT_RE = re.compile(
    r"\b(?:doanh thu thuần|doanh thu bán hàng|giá vốn|lợi nhuận gộp|"
    r"lợi nhuận sau thuế|lợi nhuận trước thuế|lãi lỗ|kết quả hoạt động kinh doanh|"
    r"chi phí bán hàng|chi phí quản lý doanh nghiệp)\b"
)
_BALANCE_SHEET_INTENT_RE = re.compile(
    r"\b(?:tổng(?:\s+cộng)?\s+tài sản|tổng(?:\s+cộng)?\s+nguồn vốn|"
    r"tài sản ngắn hạn|tài sản dài hạn|nợ phải trả|"
    r"nợ ngắn hạn|nợ dài hạn|vốn chủ sở hữu|hàng tồn kho|"
    r"phải thu ngắn hạn|phải thu dài hạn|phải thu khách hàng|"
    r"cân đối kế toán|tình hình tài chính)\b"
)
_CASH_FLOW_INTENT_RE = re.compile(
    r"\b(?:lưu chuyển tiền|dòng tiền|tiền và các khoản tương đương tiền)\b"
)
_CUMULATIVE_INTENT_RE = re.compile(r"\blũy kế\b")
_TOTAL_ROW_QUERY_RE = re.compile(r"\b(?:tổng cộng|tổng tài sản|tổng nguồn vốn)\b")
_TOTAL_ROW_TEXT_RE = re.compile(r"\b(?:tổng cộng|tổng tài sản|tổng nguồn vốn)\b")
_COMPARE_GROWTH_CUE_RE = re.compile(
    r"\b(?:tăng bao nhiêu|giảm bao nhiêu|cùng kỳ|thay đổi thế nào|so với)\b"
)


class ChunkPayload(TypedDict):
    """Chunk record loaded from ``chunks.json`` and stored as Qdrant payload."""

    chunk_id: str
    source_file: str
    page: int
    char_count: int
    text: str
    company: str
    period: str
    standard: str
    unit: str
    report_period_type: PeriodType
    report_quarter: int | None
    report_year: int | None
    covered_years: list[int]
    doc_tags: list[str]


class SearchResult(TypedDict):
    """Public return schema for ``search()``."""

    chunk_id: str
    source_file: str
    page: int
    score: float
    rrf_score: float
    rerank_score: float | None
    report_period_type: PeriodType
    report_quarter: int | None
    report_year: int | None
    doc_tags: list[str]
    merged_chunk_ids: list[str]
    scope_mismatch: bool
    scope_mismatch_reason: str | None
    rerank_skipped: NotRequired[bool]
    rerank_degraded: NotRequired[bool]
    text: str


@dataclass(frozen=True, slots=True)
class ReportPeriod:
    """Detected reporting period for a query or financial document."""

    period_type: PeriodType = "unknown"
    quarter: int | None = None
    year: int | None = None
    covered_years: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class QueryScope:
    """Structured scope inferred from a user query to prevent source/period mixing."""

    period: ReportPeriod
    entity_tags: tuple[str, ...] = ()
    is_comparison: bool = False


def tokenize_vi(text: str) -> list[str]:
    """Tokenize Vietnamese financial text preserving diacritics and numeric values."""
    normalized = unicodedata.normalize("NFC", text).lower()
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for token in raw_tokens:
        tokens.append(token)
        if _FORMATTED_NUM_RE.match(token):
            digits_only = token.replace(".", "").replace(",", "")
            if digits_only != token:
                tokens.append(digits_only)
    return tokens


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().replace("_", " ").replace("-", " ")


def _infer_quarter_from_date(normalized: str) -> int | None:
    if re.search(r"\b(?:31/0?3|31 tháng 3|ba tháng|3 tháng)\b", normalized):
        return 1
    if re.search(r"\b(?:30/0?6|30 tháng 6|sáu tháng|6 tháng|bán niên)\b", normalized):
        return 2
    if re.search(r"\b(?:30/0?9|30 tháng 9|chín tháng|9 tháng)\b", normalized):
        return 3
    return None


def detect_entity_tags(
    text: str,
    registry: EntityRegistry | None = None,
) -> tuple[str, ...]:
    """Detect canonical company/standard tags mentioned in a query or document header."""
    reg = registry or get_default_registry()
    return reg.detect_entity_tags(text)


def detect_query_period(query: str) -> ReportPeriod:
    """Detect whether a user query targets an annual or quarterly reporting period."""
    normalized = _normalize_text(query)
    years = sorted({int(y) for y in _YEAR_ANY_RE.findall(normalized)})
    year = years[-1] if years else None

    q_match = _QUARTER_NUM_RE.search(normalized)
    if q_match:
        return ReportPeriod(
            period_type="quarter",
            quarter=int(q_match.group(1)),
            year=year,
            covered_years=tuple(years),
        )

    if _INTERIM_RE.search(normalized):
        return ReportPeriod(
            period_type="quarter",
            quarter=_infer_quarter_from_date(normalized),
            year=year,
            covered_years=tuple(years),
        )

    if _ANNUAL_STRONG_RE.search(normalized) or _YEAR_EXPLICIT_RE.search(normalized):
        return ReportPeriod(
            period_type="annual",
            quarter=None,
            year=year,
            covered_years=tuple(years),
        )

    return ReportPeriod(period_type="unknown", quarter=None, year=year, covered_years=tuple(years))


def detect_query_scope(
    query: str,
    registry: EntityRegistry | None = None,
) -> QueryScope:
    """Detect target period, entity/standard tags, and multi-entity comparison intent."""
    reg = registry or get_default_registry()
    normalized = _normalize_text(query)
    period = detect_query_period(query)
    entity_tags = detect_entity_tags(query, registry=reg)
    standard_tags = reg.standard_tags()
    company_tags = [t for t in entity_tags if t not in standard_tags]
    is_comparison = (
        bool(_COMPARISON_RE.search(normalized)) and len(company_tags) >= 2
    ) or (len(company_tags) >= 2 and "và" in normalized)
    return QueryScope(period=period, entity_tags=entity_tags, is_comparison=is_comparison)


def detect_document_period(source_file: str, header_text: str) -> ReportPeriod:
    """Infer reporting period (annual vs quarter) and covered comparative years for a PDF."""
    norm_name = _normalize_text(Path(source_file).stem)
    norm_cover = _normalize_text(header_text[:2500])

    name_q = _QUARTER_NUM_RE.search(norm_name)
    name_years = [int(y) for y in _YEAR_ANY_RE.findall(norm_name)]
    cover_years = [int(y) for y in _YEAR_ANY_RE.findall(norm_cover)]
    primary_year = max(name_years) if name_years else (max(cover_years) if cover_years else None)

    covered: set[int] = set()
    if primary_year is not None:
        covered.add(primary_year)
        if str(primary_year - 1) in header_text[:6000]:
            covered.add(primary_year - 1)
    covered_tuple = tuple(sorted(covered))

    if name_q:
        return ReportPeriod(
            period_type="quarter",
            quarter=int(name_q.group(1)),
            year=primary_year,
            covered_years=covered_tuple,
        )

    if _INTERIM_RE.search(norm_cover):
        cover_q = _QUARTER_NUM_RE.search(norm_cover)
        quarter = int(cover_q.group(1)) if cover_q else _infer_quarter_from_date(norm_cover)
        return ReportPeriod(
            period_type="quarter",
            quarter=quarter,
            year=primary_year,
            covered_years=covered_tuple,
        )

    cover_q = _QUARTER_NUM_RE.search(norm_cover)
    if cover_q and not _ANNUAL_STRONG_RE.search(norm_cover):
        return ReportPeriod(
            period_type="quarter",
            quarter=int(cover_q.group(1)),
            year=primary_year,
            covered_years=covered_tuple,
        )

    if _ANNUAL_STRONG_RE.search(norm_cover) or _YEAR_EXPLICIT_RE.search(norm_cover) or name_years:
        return ReportPeriod(
            period_type="annual",
            quarter=None,
            year=primary_year,
            covered_years=covered_tuple,
        )

    return ReportPeriod(
        period_type="unknown",
        quarter=None,
        year=primary_year,
        covered_years=covered_tuple,
    )


def _detect_statement_intent(query: str) -> StatementIntent | None:
    """Detect whether a financial query targets a primary statement table."""
    normalized = _normalize_text(query)
    if _QUALITATIVE_INTENT_RE.search(normalized):
        return None
    if _INCOME_STATEMENT_INTENT_RE.search(normalized):
        return "income_statement"
    if _BALANCE_SHEET_INTENT_RE.search(normalized):
        return "balance_sheet"
    if _CASH_FLOW_INTENT_RE.search(normalized):
        return "cash_flow"
    if _CUMULATIVE_INTENT_RE.search(normalized):
        return "income_statement"
    if _COMPARE_GROWTH_CUE_RE.search(normalized) and (
        "doanh thu" in normalized or "lợi nhuận" in normalized
    ):
        return "income_statement"
    return None


def _classify_page_statement_type(page_text: str) -> StatementIntent | None:
    """Classify whether a page is a primary financial statement (VAS B01/B02/B03 or IFRS)."""
    head = _normalize_text(page_text[:1000])
    head = re.sub(r"\bbằng\s+cân\s+đối\b|\bbảng\s+cân\s+đổi\b", "bảng cân đối", head)
    if (
        "thuyết minh báo cáo" in head
        or "mẫu số b 09" in head
        or "mục lục" in head
        or (("nội dung" in head or "ni dung" in head) and "trang" in head)
    ):
        return None
    if (
        "báo cáo kết quả hoạt động kinh doanh" in head
        or "báo cáo lãi lỗ" in head
        or "mẫu số b 02" in head
    ):
        return "income_statement"
    if (
        "bảng cân đối kế toán" in head
        or "báo cáo tình hình tài chính" in head
        or "mẫu số b 01" in head
    ):
        return "balance_sheet"
    if "báo cáo lưu chuyển tiền tệ" in head or "mẫu số b 03" in head:
        return "cash_flow"
    return None


def _matches_entities(chunk: ChunkPayload, entity_tags: tuple[str, ...]) -> bool:
    if not entity_tags:
        return True
    chunk_tags = set(chunk["doc_tags"])
    return all(tag in chunk_tags for tag in entity_tags)


def _is_q4_annual_end_query(query: str) -> bool:
    """Return True when query asks for year-end balance or full-year cumulative figures (31/12, cuối năm, lũy kế cả năm)."""
    return bool(_Q4_ANNUAL_END_RE.search(_normalize_text(query)))


def _matches_period(chunk: ChunkPayload, query_period: ReportPeriod) -> bool:
    if query_period.period_type != "unknown":
        if chunk["report_period_type"] != query_period.period_type:
            return False
        if (
            query_period.period_type == "quarter"
            and query_period.quarter is not None
            and chunk["report_quarter"] is not None
            and chunk["report_quarter"] != query_period.quarter
        ):
            return False

    if query_period.year is not None:
        valid_years = set(chunk["covered_years"])
        if chunk["report_year"] is not None:
            valid_years.add(chunk["report_year"])
        if valid_years and query_period.year not in valid_years:
            return False

    return True


def _describe_available_docs(chunks: list[ChunkPayload], entity_tags: tuple[str, ...]) -> str:
    seen: dict[str, tuple[PeriodType, int | None, int | None, list[int]]] = {}
    for chunk in chunks:
        if entity_tags and not _matches_entities(chunk, entity_tags):
            continue
        seen[chunk["source_file"]] = (
            chunk["report_period_type"],
            chunk["report_quarter"],
            chunk["report_year"],
            chunk["covered_years"],
        )
    if not seen:
        return "không có tài liệu nào khớp thực thể được hỏi"

    parts: list[str] = []
    for fname, (ptype, quarter, year, years) in sorted(seen.items()):
        if ptype == "quarter":
            q_label = f"Q{quarter}" if quarter else "quý"
            parts.append(f"{fname} (báo cáo {q_label}/{year})")
        elif ptype == "annual":
            yr_str = "/".join(str(y) for y in years) if years else str(year)
            parts.append(f"{fname} (báo cáo năm {yr_str})")
        else:
            parts.append(fname)
    return ", ".join(parts)
