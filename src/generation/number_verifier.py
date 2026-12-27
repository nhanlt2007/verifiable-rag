"""Guardrail Layer 5: Deterministic numeric existence, derived math, sign, unit, period & metric verification."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from src.generation.citation_verifier import extract_citation_pairs, strip_citations
from src.generation.schemas import NumberMatchDetail, NumberVerificationResult
from src.generation.verification_rules import (
    UNIT_SCALE_VND,
    PeriodSpec,
    check_report_scope_consistency,
    col_matches_period_spec,
    detect_chunk_unit_scale,
    detect_unit_scale_in_text,
    extract_answer_unit_after,
    extract_period_spec,
    is_explicit_positive_token,
    is_negative_token,
    rounding_tolerance,
    sign_matches_occurrence,
    unit_scale_label,
)
from src.retrieval.entity_registry import EntityRegistry, get_default_registry

_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+[\.\)]\s+")
_COLUMN_NOTE_RE = re.compile(r"\(Cột:[^)]*\)")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")
_FINANCIAL_NUM_RE = re.compile(r"\b\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?\b|\b\d+(?:[.,]\d+)?%")
_WORD_RE = re.compile(r"[0-9a-zà-ỹ]+(?:[./-][0-9a-zà-ỹ]+)*")

_DATE_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_DATE_VI_RE = re.compile(r"(?i)\bngày\s*(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})\b")
_MONTH_YEAR_VI_RE = re.compile(r"(?i)\btháng\s*(\d{1,2})\s*năm\s*(\d{4})\b")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])"
    r"(?:\(\s*\d[\d.,]*\s*\)|[-+]?\d[\d.,]*%?)"
    r"(?![A-Za-zÀ-ỹ0-9_])"
)
_QUARTER_LABEL_RE = re.compile(r"(?i)\b(?:quý|quy|q)\s*([1-4])\b")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

_VI_STOPWORDS = frozenset(
    {
        "là",
        "của",
        "và",
        "có",
        "bao",
        "nhiêu",
        "cho",
        "biết",
        "tại",
        "ngày",
        "tháng",
        "năm",
        "quý",
        "kỳ",
        "đầu",
        "cuối",
        "thời",
        "điểm",
        "thời điểm",
        "theo",
        "báo",
        "cáo",
        "trong",
        "các",
        "những",
        "một",
        "về",
        "được",
        "với",
        "này",
        "đó",
        "như",
        "thế",
        "nào",
        "từ",
        "đến",
        "hay",
        "hoặc",
        "ở",
        "đâu",
        "khi",
        "gì",
        "không",
        "trên",
        "dưới",
        "cả",
        "tổng",
        "công",
        "ty",
        "tnhh",
        "cổ",
        "phần",
        "đạt",
        "bằng",
        "còn",
        "mức",
        "giá",
        "trị",
        "khoảng",
        "tương",
        "ứng",
        "kết",
        "thúc",
        "hợp",
        "nhất",
        "riêng",
        "lẻ",
        "giữa",
        "niên",
        "độ",
        "số",
        "liệu",
        "cột",
        "mã",
        "thuyết",
        "minh",
        "lên",
        "xuống",
        "thành",
        "tức",
        "gấp",
        "lần",
        "hơn",
        "kém",
        "so",
        "tới",
        "vào",
        "tăng",
        "giảm",
        "chênh",
        "lệch",
        "thêm",
        "bớt",
        "trừ",
        "đi",
        "tính",
        "the",
        "of",
        "and",
        "in",
        "for",
        "to",
        "is",
        "are",
        "what",
        "how",
        "much",
        "many",
    }
)

_UNIT_TOKENS = frozenset(
    {
        "vnd",
        "vnđ",
        "đồng",
        "triệu",
        "tỷ",
        "nghìn",
        "ngàn",
        "usd",
        "đô",
        "triệu đồng",
        "tỷ đồng",
        "%",
    }
)

_FOOTNOTE_CODE_RE = re.compile(
    r"^(?:\d{1,3}(?:\.\d+)?(?:\([a-z0-9]+\))?(?:\s*,\s*\d{1,3})*|[ivx]+)$",
    re.IGNORECASE,
)

# Financial antonym pairs used to catch subtle metric misattributions
_FINANCIAL_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("dài", "ngắn"),
    ("trước", "sau"),
    ("gộp", "thuần"),
)

# Mutually exclusive primary financial account families
_EXCLUSIVE_METRIC_SIGNATURES: tuple[frozenset[str], ...] = (
    frozenset({"doanh", "thu"}),
    frozenset({"vốn"}),
    frozenset({"lợi", "nhuận"}),
    frozenset({"chi", "phí"}),
)

_PERIOD_PHRASE_RE = re.compile(
    r"(?i)\b(?:"
    r"cho kỳ kế toán\s+(?:ba|3|sáu|6|chín|9)\s+tháng\s+kết thúc(?:\s+cùng ngày)?|"
    r"kỳ kế toán\s+(?:ba|3|sáu|6|chín|9)\s+tháng(?:\s+kết thúc)?|"
    r"(?:ba|3|sáu|6|chín|9)\s+tháng\s+kết thúc(?:\s+cùng ngày)?|"
    r"cho năm tài chính\s+kết thúc(?:\s+ngày)?|"
    r"cho năm\s+kết thúc(?:\s+ngày)?|"
    r"năm tài chính\s+kết thúc(?:\s+ngày)?|"
    r"cùng kỳ năm trước|cùng kỳ năm ngoái|so với cùng kỳ|cùng kỳ|"
    r"năm trước|năm ngoái|kỳ trước|kỳ này|trong kỳ|"
    r"kết thúc cùng ngày|kết thúc ngày|giữa niên độ|bán niên|"
    r"tại thời điểm|thời điểm|tại ngày|vào ngày|cuối năm|đầu năm|cuối kỳ|đầu kỳ|cả năm|"
    r"quý\s*[1-4](?:\s+năm\s+\d{4})?|q[1-4](?:/\d{4})?"
    r")\b"
)

_QUERY_BOILERPLATE_RE = re.compile(
    r"(?i)\b(?:"
    r"báo cáo tài chính(?:\s+(?:hợp nhất|riêng lẻ|riêng))?|"
    r"báo cáo kết quả hoạt động kinh doanh(?:\s+(?:hợp nhất|riêng lẻ|riêng))?|"
    r"bảng cân đối kế toán(?:\s+(?:hợp nhất|riêng lẻ|riêng))?|"
    r"báo cáo lưu chuyển tiền tệ(?:\s+(?:hợp nhất|riêng lẻ|riêng))?|"
    r"chuẩn mực kế toán việt nam|"
    r"chuẩn mực báo cáo tài chính quốc tế|"
    r"theo chuẩn mực|chuẩn mực|"
    r"so sánh|thay đổi thế nào|tăng bao nhiêu|giảm bao nhiêu|"
    r"lũy kế\s+(?:9|chín|6|sáu)\s+tháng(?:\s+đầu năm)?|"
    r"lũy kế\s+cả năm|lũy kế|riêng lẻ|bctc\s+riêng"
    r")\b"
)

_COMPARISON_OR_DELTA_RE = re.compile(
    r"(?i)\b(?:"
    r"tăng bao nhiêu|tang bao nhieu|giảm bao nhiêu|giam bao nhieu|"
    r"thay đổi|thay doi|so với|so voi|giữa|giua|chênh lệch|chenh lech|"
    r"so sánh|so sanh|đầu năm|dau nam|đầu kỳ|dau ky|cùng kỳ|cung ky|"
    r"năm trước|nam truoc|kỳ trước|ky truoc|trừ đi|tru di|tăng từ|tang tu|giảm từ|giam tu"
    r")\b"
)
_CUMULATIVE_QUERY_RE = re.compile(
    r"(?i)\b(?:lũy kế|luy ke|9\s*tháng|9\s*thang|chín\s*tháng|chin\s*thang|"
    r"6\s*tháng|6\s*thang|sáu\s*tháng|sau\s*thang|bán niên|ban nien|cả năm|ca nam)\b"
)
_COL_YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")
_COL_QUARTER_NUM_RE = re.compile(r"(?i)\b(?:quý|quy|q)\s*([1-4])\b")
_COL_QUARTER_ROMAN_RE = re.compile(r"(?i)\b(?:quý|quy)\s*(iv|iii|ii|i)\b")
_COL_OPENING_RE = re.compile(r"(?i)\b(?:đầu năm|dau nam|đầu kỳ|dau ky|kỳ trước|ky truoc|năm trước|nam truoc)\b")
_COL_CLOSING_RE = re.compile(r"(?i)\b(?:cuối kỳ|cuoi ky|cuối năm|cuoi nam|kỳ này|ky nay|năm nay|nam nay)\b")
_COL_CUMULATIVE_RE = re.compile(
    r"(?i)\b(?:lũy kế|luy ke|9\s*tháng|chín\s*tháng|6\s*tháng|sáu\s*tháng|bán niên|cả năm|cho năm)\b"
)
_COL_SINGLE_Q_RE = re.compile(
    r"(?i)\b(?:quý\s*(?:[1-4]|iv|iii|ii|i)|q[1-4]|ba\s+tháng|3\s+tháng)\b"
)
_ROMAN_TO_QUARTER = {"i": 1, "ii": 2, "iii": 3, "iv": 4}

# Tokens carrying high financial distinction (exact ASCII only, no edit-distance-1 fuzzing)
_EXACT_ONLY_ASCII_TOKENS = frozenset(
    {
        "ngan",
        "dai",
        "truoc",
        "sau",
        "gop",
        "thuan",
        "chinh",
        "ban",
        "quan",
        "ly",
        "no",
        "von",
        "chu",
        "thu",
        "tra",
        "ton",
        "kho",
        "gia",
        "chi",
        "phi",
        "loi",
        "tai",
        "san",
        "me",
        "tien",
        "co",
        "dinh",
        "vo",
        "huu",
        "hinh",
        "khac",
        "tong",
        "cong",
    }
)

_REQUIRED_QUERY_QUALIFIERS = frozenset(
    {
        "ngan",
        "dai",
        "truoc",
        "sau",
        "gop",
        "thuan",
        "no",
        "von",
        "chu",
        "ton",
        "kho",
        "phai",
        "thu",
        "tra",
        "gia",
        "chi",
        "phi",
        "loi",
        "nhuan",
        "doanh",
        "tien",
        "me",
        "khong",
        "kiem",
        "soat",
        "chinh",
        "co",
        "dinh",
        "vo",
        "hinh",
        "huu",
        "luu",
        "chuyen",
        "khac",
    }
)

_ASCII_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("dai", "ngan"),
    ("truoc", "sau"),
    ("gop", "thuan"),
)

_ASCII_EXCLUSIVE_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"doanh", "thu"}),
    frozenset({"gia", "von"}),
    frozenset({"loi", "nhuan"}),
    frozenset({"chi", "phi"}),
    frozenset({"von", "chu"}),
    frozenset({"no"}),
    frozenset({"ton", "kho"}),
    frozenset({"phai", "thu"}),
    frozenset({"tai", "san"}),
)
_ASSET_FAMILY = frozenset({"tai", "san"})
_ASSET_CHILD_FAMILIES = (
    frozenset({"phai", "thu"}),
    frozenset({"ton", "kho"}),
    frozenset({"tien"}),
)

_OCR_ACCOUNTING_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bvón\b"), "vốn"),
    (re.compile(r"(?i)\bnguòn\b|\bnguôn\b"), "nguồn"),
    (re.compile(r"(?i)\bbằng\s+cân\s+đối\b|\bbảng\s+cân\s+đổi\b"), "bảng cân đối"),
    (re.compile(r"(?i)\bkể\s+toán\b"), "kế toán"),
    (re.compile(r"(?i)\bphân\s+phồi\b"), "phân phối"),
    (re.compile(r"(?i)\btòn\s+kho\b|\btôn\s+kho\b"), "tồn kho"),
    (re.compile(r"(?i)\bcố\s+phần\b"), "cổ phần"),
    (re.compile(r"(?i)\bdoanh\s+thu\s+thuàn\b"), "doanh thu thuần"),
    (re.compile(r"(?i)\blợi\s+nhuân\b"), "lợi nhuận"),
)


@dataclass(frozen=True, slots=True)
class _TableCellOccurrence:
    """Structured table-row, column-period, sign & unit location of a number in cited chunks."""

    canonical: str
    is_negative: bool
    is_pct: bool
    unit_scale: int | None
    row_label: str
    row_tokens: frozenset[str]
    row_tokens_ascii: frozenset[str]
    col_header: str
    col_period: PeriodSpec
    col_years: frozenset[int]
    col_quarters: frozenset[int]
    col_is_cumulative: bool | None
    col_is_ending: bool | None


@dataclass(frozen=True, slots=True)
class _ProseOccurrence:
    """Non-table prose occurrence of a canonical number with sign, unit, and context tokens."""

    canonical: str
    is_negative: bool
    is_pct: bool
    unit_scale: int | None
    context_tokens: frozenset[str]


@dataclass(frozen=True, slots=True)
class _AnswerNumberBinding:
    """Rich binding of a financial figure in the answer to its metric, sign, unit & clause period."""

    raw_token: str
    canonical: str
    claim_concepts: frozenset[str]
    token_is_negative: bool
    token_is_explicit_pos: bool
    left_context: str
    unit_kind: str | None
    unit_scale: int | None
    clause_period: PeriodSpec
    clause_period_is_explicit: bool
    clause_is_comparison: bool


def _canonicalize_decimal_str(raw_num: str) -> str | None:
    """Normalize a Vietnamese or international numeric string to canonical unsigned decimal form."""
    s = raw_num.strip()
    if not s:
        return None
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    s = s.rstrip("%").strip()
    if s.startswith(("+", "-")):
        s = s[1:].strip()
    if not s or not any(ch.isdigit() for ch in s):
        return None

    dot_count = s.count(".")
    comma_count = s.count(",")

    if dot_count > 0 and comma_count > 0:
        if s.rfind(",") > s.rfind("."):
            cleaned = s.replace(".", "").replace(",", ".")
        else:
            cleaned = s.replace(",", "")
    elif dot_count > 1:
        cleaned = s.replace(".", "")
    elif comma_count > 1:
        cleaned = s.replace(",", "")
    elif dot_count == 1:
        left, right = s.split(".")
        if len(right) == 3 and left.isdigit() and left != "0":
            cleaned = left + right
        else:
            cleaned = s
    elif comma_count == 1:
        left, right = s.split(",")
        if len(right) == 3 and left.isdigit() and left != "0":
            cleaned = left + right
        else:
            cleaned = f"{left}.{right}"
    else:
        cleaned = s

    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None

    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def _normalize_accounting_ocr(text: str) -> str:
    """Fix common Vietnamese OCR typos on scanned financial statement tables."""
    normalized = unicodedata.normalize("NFC", text)
    for pattern, repl in _OCR_ACCOUNTING_FIXES:
        normalized = pattern.sub(repl, normalized)
    return normalized


def _concept_tokens(text: str, registry: EntityRegistry | None = None) -> set[str]:
    """Extract financial metric tokens after normalizing OCR and removing company/period phrases."""
    reg = registry or get_default_registry()
    cleaned = _normalize_accounting_ocr(text)
    cleaned = reg.strip_company_phrases(cleaned)
    cleaned = _PERIOD_PHRASE_RE.sub(" ", cleaned)
    entity_noise = reg.entity_noise_tokens()
    normalized = cleaned.lower()
    tokens: set[str] = set()
    for tok in _WORD_RE.findall(normalized):
        if len(tok) <= 1:
            continue
        if tok in _VI_STOPWORDS or tok in _UNIT_TOKENS or tok in entity_noise:
            continue
        if any(ch.isdigit() for ch in tok):
            continue
        tokens.add(tok)
    return tokens


def _extract_markdown_row_label(line: str) -> str:
    """Extract the metric label cell(s) from a Markdown table row ``| code | metric | val1 | val2 |``."""
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    label_parts: list[str] = []
    for cell in cells:
        if not cell:
            continue
        if _FINANCIAL_NUM_RE.search(cell) and not any(ch.isalpha() for ch in cell):
            continue
        if _FOOTNOTE_CODE_RE.match(cell):
            continue
        alpha_only = re.sub(r"[^A-Za-zÀ-ỹ\s]", " ", cell).strip()
        if len(alpha_only) >= 2:
            label_parts.append(cell)
    return " ".join(label_parts).strip()


def _extract_canonical_number_set(text: str) -> set[str]:
    """Extract all canonical numeric representations (including date components) from text."""
    result: set[str] = set()

    for d, m, y in _DATE_SLASH_RE.findall(text):
        result.add(f"{int(d)}/{int(m)}/{y}")
        result.update({str(int(d)), str(int(m)), y})
    for d, m, y in _DATE_VI_RE.findall(text):
        result.add(f"{int(d)}/{int(m)}/{y}")
        result.update({str(int(d)), str(int(m)), y})
    for m, y in _MONTH_YEAR_VI_RE.findall(text):
        result.update({str(int(m)), y})

    for match in _NUMBER_TOKEN_RE.finditer(text):
        raw = match.group(0)
        canonical = _canonicalize_decimal_str(raw)
        if canonical is not None:
            result.add(canonical)
            stripped = raw.strip("()%+- ")
            if stripped.count(".") == 1 and len(stripped.split(".")[1]) == 3:
                try:
                    alt = format(Decimal(stripped).normalize(), "f").rstrip("0").rstrip(".")
                    if alt:
                        result.add(alt)
                except InvalidOperation:
                    pass
    return result


def _extract_source_pct_numbers(cited_chunk_texts: Sequence[str]) -> set[str]:
    """Extract canonical numbers that explicitly appeared as percentages (``%``) in cited chunks."""
    pcts: set[str] = set()
    for text in cited_chunk_texts:
        for match in _NUMBER_TOKEN_RE.finditer(text):
            raw = match.group(0)
            after = text[match.end() : match.end() + 12].lstrip()
            if "%" in raw or after.startswith("%"):
                canon = _canonicalize_decimal_str(raw)
                if canon is not None:
                    pcts.add(canon)
    return pcts


def _is_financial_figure(raw_token: str, canonical: str) -> bool:
    """Return True if a numeric token is a substantive financial figure (not a year/code)."""
    if _YEAR_RE.match(canonical):
        return False
    stripped = raw_token.strip("()%+- ")
    if "%" in raw_token or "." in stripped or "," in stripped:
        return True
    return canonical.isdigit() and len(canonical) >= 4


def _build_source_number_contexts(
    cited_chunk_texts: Sequence[str],
) -> tuple[dict[str, list[set[str]]], list[tuple[Decimal, Decimal]]]:
    """Map canonical numbers to Markdown table row labels (or prose sentences) & collect co-occurring pairs."""
    contexts: dict[str, list[set[str]]] = defaultdict(list)
    cooccurring_pairs: list[tuple[Decimal, Decimal]] = []

    def _record_row_pairs(nums: list[Decimal]) -> None:
        unique_nums = list(dict.fromkeys(nums))
        if len(unique_nums) < 2:
            return
        limited = unique_nums[:8]
        for i in range(len(limited)):
            for j in range(i + 1, len(limited)):
                cooccurring_pairs.append((limited[i], limited[j]))

    for chunk_text in cited_chunk_texts:
        lines = chunk_text.splitlines()
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped or _TABLE_SEP_RE.match(stripped):
                continue

            is_table = stripped.startswith("|") and stripped.count("|") >= 2
            if is_table:
                row_label = _extract_markdown_row_label(stripped)
                row_tokens = _concept_tokens(row_label) if row_label else set()
                row_decimals: list[Decimal] = []
                for match in _NUMBER_TOKEN_RE.finditer(stripped):
                    raw_tok = match.group(0)
                    canon = _canonicalize_decimal_str(raw_tok)
                    if canon is not None:
                        contexts[canon].append(row_tokens)
                        if _is_financial_figure(raw_tok, canon):
                            try:
                                val = Decimal(canon)
                                if val > 0:
                                    row_decimals.append(val)
                            except InvalidOperation:
                                pass
                _record_row_pairs(row_decimals)
            else:
                sentences = [
                    s.strip()
                    for s in re.split(r"(?<!\d)\.(?:\s+|$)|;\s*", stripped)
                    if s.strip()
                ]
                prev_non_table = (
                    lines[idx - 1].strip()
                    if idx > 0 and not (lines[idx - 1].strip().startswith("|"))
                    else ""
                )
                for sent in sentences:
                    sent_tokens = _concept_tokens(sent)
                    if len(sent_tokens) < 3 and prev_non_table:
                        sent_tokens |= _concept_tokens(prev_non_table)
                    sent_decimals: list[Decimal] = []
                    for match in _NUMBER_TOKEN_RE.finditer(sent):
                        raw_tok = match.group(0)
                        canon = _canonicalize_decimal_str(raw_tok)
                        if canon is not None:
                            contexts[canon].append(sent_tokens)
                            if _is_financial_figure(raw_tok, canon):
                                try:
                                    val = Decimal(canon)
                                    if val > 0:
                                        sent_decimals.append(val)
                                except InvalidOperation:
                                    pass
                    _record_row_pairs(sent_decimals)

    return contexts, cooccurring_pairs


def _build_source_prose_occurrences(
    cited_chunk_texts: Sequence[str],
) -> dict[str, list[_ProseOccurrence]]:
    """Index non-table prose financial occurrences with sign, unit scale, and context tokens."""
    occurrences: dict[str, list[_ProseOccurrence]] = defaultdict(list)
    for chunk_text in cited_chunk_texts:
        chunk_unit = detect_chunk_unit_scale(chunk_text)
        lines = chunk_text.splitlines()
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped or _TABLE_SEP_RE.match(stripped):
                continue
            if stripped.startswith("|") and stripped.count("|") >= 2:
                continue
            sentences = [
                s.strip()
                for s in re.split(r"(?<!\d)\.(?:\s+|$)|;\s*", stripped)
                if s.strip()
            ]
            prev_non_table = (
                lines[idx - 1].strip()
                if idx > 0 and not lines[idx - 1].strip().startswith("|")
                else ""
            )
            for sent in sentences:
                sent_tokens = _concept_tokens(sent)
                if len(sent_tokens) < 3 and prev_non_table:
                    sent_tokens |= _concept_tokens(prev_non_table)
                frozen_tokens = frozenset(sent_tokens)
                for match in _NUMBER_TOKEN_RE.finditer(sent):
                    raw_tok = match.group(0)
                    canon = _canonicalize_decimal_str(raw_tok)
                    if canon is None or not _is_financial_figure(raw_tok, canon):
                        continue
                    after = sent[match.end() :]
                    u_kind, u_scale = extract_answer_unit_after(raw_tok, after)
                    occurrences[canon].append(
                        _ProseOccurrence(
                            canonical=canon,
                            is_negative=is_negative_token(raw_tok),
                            is_pct=(u_kind == "pct" or "%" in raw_tok),
                            unit_scale=u_scale if u_scale is not None else chunk_unit,
                            context_tokens=frozen_tokens,
                        )
                    )
    return occurrences


def _check_derived_number(
    raw_token: str,
    target_val: Decimal,
    answer_exact_vals: list[Decimal],
    source_row_pairs: list[tuple[Decimal, Decimal]],
    has_unit_scale_cue: bool,
    *,
    canonical: str | None = None,
    target_is_negative: bool = False,
    ans_unit_kind: str | None = None,
    ans_unit_scale: int | None = None,
    source_value_entries: Sequence[tuple[str, Decimal, bool, int | None]] = (),
    source_row_pairs_with_scale: Sequence[tuple[Decimal, Decimal, int | None]] = (),
    answer_exact_scales: Sequence[int | None] = (),
) -> str | None:
    """Check if ``target_val`` can be tightly recomputed from verified numbers.

    Enforces:
    - Exact unit-conversion scale factors (``src_scale / ans_scale``) with display-precision
      rounding tolerances (rejects wrong unit factors like VND→triệu when value is in tỷ,
      and rejects sloppy rounding beyond displayed decimal places).
    - Sign preservation on direct unit scaling (e.g. ``-238,78 triệu`` matches ``(238.779.728)``,
      while ``-804,25 tỷ`` does NOT match positive ``804.254.065.280``).
    - Negative derived deltas (``a - b < 0``) and negative percentage changes (``-47,12%``).
    """
    if target_val <= 0:
        return None
    canon_str = canonical or format(target_val.normalize(), "f")
    is_pct = ("%" in raw_token) or (ans_unit_kind == "pct")

    # 1. Direct unit scaling / rounding against source figures (and exact figures in answer)
    if not is_pct and ans_unit_scale is not None:
        # Prefer explicit source entries that know their exact source unit scale & sign
        for src_canon, src_val, src_neg, src_scale in source_value_entries:
            if src_val <= 0 or src_scale is None or src_scale == ans_unit_scale:
                continue
            if target_is_negative and not src_neg:
                continue
            expected = (src_val * Decimal(src_scale)) / Decimal(ans_unit_scale)
            tol = rounding_tolerance(
                raw_token, canon_str, expected, is_unit_conversion=True
            )
            if abs(target_val - expected) <= tol:
                return f"= {src_canon} × {src_scale}/{ans_unit_scale} [src:{src_canon}]"

    # Legacy unit scaling when source unit is undeclared (e.g. cross-company unitless chunks)
    if has_unit_scale_cue and not is_pct and not source_value_entries:
        for val in answer_exact_vals:
            for factor, label in (
                (Decimal("1000000"), "× 10^6"),
                (Decimal("1000000000"), "× 10^9"),
            ):
                scaled_up = val * factor
                tol_up = rounding_tolerance(raw_token, canon_str, scaled_up, is_unit_conversion=True)
                if abs(target_val - scaled_up) <= max(tol_up, scaled_up * Decimal("0.0005")):
                    return f"= {val} {label}"
                scaled_down = val / factor
                tol_down = rounding_tolerance(
                    raw_token, canon_str, scaled_down, is_unit_conversion=True
                )
                if scaled_down > 0 and abs(target_val - scaled_down) <= tol_down:
                    return f"= {val} / {factor}"

    # Build verified operand pairs: pairwise exact numbers in answer + same-row source pairs
    operand_pairs: list[tuple[Decimal, Decimal, int | None]] = []
    uniq_ans: list[tuple[Decimal, int | None]] = []
    seen_ans_dec: set[Decimal] = set()
    for idx_v, val in enumerate(answer_exact_vals):
        if val not in seen_ans_dec:
            seen_ans_dec.add(val)
            sc = answer_exact_scales[idx_v] if idx_v < len(answer_exact_scales) else None
            uniq_ans.append((val, sc))

    for i in range(len(uniq_ans)):
        for j in range(i + 1, len(uniq_ans)):
            a, sa = uniq_ans[i]
            b, sb = uniq_ans[j]
            if sa is not None and sb is not None and sa != sb:
                # Align cross-unit operands (e.g. triệu VND vs VND in cross-company comparison)
                if sa > sb:
                    operand_pairs.append((a * Decimal(sa // sb), b, sb))
                else:
                    operand_pairs.append((a, b * Decimal(sb // sa), sa))
            else:
                operand_pairs.append((a, b, sa if sa == sb else None))
                if has_unit_scale_cue and sa is None and sb is None:
                    if a < b and b / a >= Decimal("10000"):
                        operand_pairs.append((a * Decimal("1000000"), b, UNIT_SCALE_VND))
                    elif b < a and a / b >= Decimal("10000"):
                        operand_pairs.append((a, b * Decimal("1000000"), UNIT_SCALE_VND))

    if source_row_pairs_with_scale:
        operand_pairs.extend(source_row_pairs_with_scale)
    else:
        for a, b in source_row_pairs:
            operand_pairs.append((a, b, None))

    for a, b, pair_scale in operand_pairs:
        if a <= 0 or b <= 0:
            continue

        if not is_pct:
            # 2. Difference |a - b| (same unit OR unit-converted with strict scale factor)
            diff = abs(a - b)
            if diff > 0:
                if (
                    pair_scale is not None
                    and ans_unit_scale is not None
                    and pair_scale != ans_unit_scale
                ):
                    scaled_diff = (diff * Decimal(pair_scale)) / Decimal(ans_unit_scale)
                    tol_sd = rounding_tolerance(
                        raw_token, canon_str, scaled_diff, is_unit_conversion=True
                    )
                    if abs(target_val - scaled_diff) <= tol_sd:
                        return f"= |{a} - {b}| × {pair_scale}/{ans_unit_scale}"
                elif pair_scale is None or ans_unit_scale is None or pair_scale == ans_unit_scale:
                    tol_diff = rounding_tolerance(raw_token, canon_str, diff)
                    if abs(target_val - diff) <= tol_diff:
                        return f"= |{a} - {b}|"

            # 3. Sum a + b (only for non-negative target unless negative delta across opposite signs)
            total = a + b
            if (
                pair_scale is not None
                and ans_unit_scale is not None
                and pair_scale != ans_unit_scale
            ):
                scaled_sum = (total * Decimal(pair_scale)) / Decimal(ans_unit_scale)
                tol_ss = rounding_tolerance(
                    raw_token, canon_str, scaled_sum, is_unit_conversion=True
                )
                if abs(target_val - scaled_sum) <= tol_ss:
                    return f"= ({a} + {b}) × {pair_scale}/{ans_unit_scale}"
            elif pair_scale is None or ans_unit_scale is None or pair_scale == ans_unit_scale:
                tol_sum = rounding_tolerance(raw_token, canon_str, total)
                if abs(target_val - total) <= tol_sum:
                    return f"= {a} + {b}"

            # 4. Ratio a / b or b / a (only when answer is NOT stamped with an incompatible currency unit)
            if not target_is_negative and ans_unit_kind != "currency":
                for num, den in ((a, b), (b, a)):
                    ratio = num / den
                    tol_ratio = rounding_tolerance(
                        raw_token, canon_str, ratio, is_pct_or_ratio=True
                    )
                    if abs(target_val - ratio) <= tol_ratio:
                        return f"= {num} / {den}"

        # 5. Percentage change |a - b| / den * 100 or percentage share num / den * 100
        if is_pct or ans_unit_kind is None:
            pct_candidates = (
                ((abs(a - b), b), (abs(a - b), a))
                if target_is_negative
                else ((abs(a - b), b), (abs(a - b), a), (a, b), (b, a))
            )
            for num, den in pct_candidates:
                if num == 0:
                    continue
                pct = (num / den) * Decimal("100")
                tol_pct = rounding_tolerance(raw_token, canon_str, pct, is_pct_or_ratio=True)
                if abs(target_val - pct) <= tol_pct:
                    return f"= {num} / {den} × 100%"

    return None


def _has_antonym_conflict(claim_tokens: set[str], source_tokens: set[str]) -> bool:
    """Detect financial antonym & mutually-exclusive account conflicts."""
    for word_a, word_b in _FINANCIAL_ANTONYM_PAIRS:
        if word_a in claim_tokens and word_a not in source_tokens and word_b in source_tokens:
            return True
        if word_b in claim_tokens and word_b not in source_tokens and word_a in source_tokens:
            return True

    claim_sigs = [sig for sig in _EXCLUSIVE_METRIC_SIGNATURES if sig.issubset(claim_tokens)]
    source_sigs = [sig for sig in _EXCLUSIVE_METRIC_SIGNATURES if sig.issubset(source_tokens)]
    if claim_sigs and source_sigs:
        if not any(sig in source_sigs for sig in claim_sigs):
            return True
    return False


def _matches_single_source_tokens(claim_tokens: set[str], src_tokens: set[str] | frozenset[str]) -> bool:
    """Check whether ``claim_tokens`` match a single source row/sentence token set."""
    if not claim_tokens:
        return True
    if not src_tokens:
        return False
    src_set = set(src_tokens)
    if _has_antonym_conflict(claim_tokens, src_set):
        return False
    claim_ascii = frozenset(_strip_diacritics(t) for t in claim_tokens)
    src_ascii = frozenset(_strip_diacritics(t) for t in src_set)
    if _has_extended_metric_conflict(claim_ascii, src_ascii, allow_asset_parent=False):
        return False
    overlap = len(claim_tokens & src_set)
    if len(claim_tokens) == 1 and overlap >= 1:
        return True
    if len(claim_tokens) >= 2 and (overlap >= 2 or overlap / len(claim_tokens) >= 0.5):
        return True
    return False


def _matches_any_source_context(claim_tokens: set[str], source_contexts: list[set[str]]) -> bool:
    """Check whether claim concept tokens match at least one Markdown row label or prose sentence."""
    if not claim_tokens or not source_contexts:
        return True
    non_empty_contexts = [ctx for ctx in source_contexts if ctx]
    if not non_empty_contexts:
        return False

    for src_tokens in non_empty_contexts:
        if _matches_single_source_tokens(claim_tokens, src_tokens):
            return True
    return False


def _extract_answer_number_bindings(cleaned_answer: str) -> list[tuple[str, str, set[str]]]:
    """Extract ``(raw_token, canonical, local_concept_tokens)`` for financial figures in answer."""
    return [
        (b.raw_token, b.canonical, set(b.claim_concepts))
        for b in _extract_rich_answer_bindings(cleaned_answer)
    ]


def _extract_rich_answer_bindings(cleaned_answer: str) -> list[_AnswerNumberBinding]:
    """Extract rich bindings (metric, sign, unit, local clause period) for every financial figure."""
    bindings: list[_AnswerNumberBinding] = []
    lines = cleaned_answer.splitlines()
    active_ans_headers: list[str] = []

    for line_idx, raw_line in enumerate(lines):
        line = _COLUMN_NOTE_RE.sub(" ", raw_line).strip()
        if not line:
            active_ans_headers = []
            continue

        # Case 1: Pipe-delimited table row
        if "|" in line:
            if _TABLE_SEP_RE.match(line):
                if line_idx > 0 and "|" in lines[line_idx - 1]:
                    active_ans_headers = [
                        c.strip() for c in lines[line_idx - 1].strip().strip("|").split("|")
                    ]
                continue
            if line_idx + 1 < len(lines) and _TABLE_SEP_RE.match(lines[line_idx + 1].strip()):
                continue

            line_no_dates = _QUARTER_LABEL_RE.sub(" ", _DATE_SLASH_RE.sub(" ", line))
            row_concepts = frozenset(_concept_tokens(line_no_dates))
            row_period = extract_period_spec(line)
            row_is_comp = bool(_COMPARISON_OR_DELTA_RE.search(line))
            cells = [c.strip() for c in line.strip("|").split("|")]
            aligned_hdrs = active_ans_headers if len(active_ans_headers) == len(cells) else []

            for c_idx, cell in enumerate(cells):
                col_hdr = aligned_hdrs[c_idx] if c_idx < len(aligned_hdrs) else ""
                hdr_period = extract_period_spec(col_hdr)
                hdr_unit_scale = detect_unit_scale_in_text(col_hdr)
                cell_period = hdr_period if not hdr_period.is_empty else row_period
                for match in _NUMBER_TOKEN_RE.finditer(cell):
                    raw_tok = match.group(0).strip()
                    canon = _canonicalize_decimal_str(raw_tok)
                    if canon is None or not _is_financial_figure(raw_tok, canon):
                        continue
                    left_ctx = f"{line[: line.find(cell)]} {cell[: match.start()]}"
                    after_ctx = cell[match.end() :]
                    u_kind, u_scale = extract_answer_unit_after(raw_tok, after_ctx)
                    if u_scale is None and hdr_unit_scale is not None and u_kind is None:
                        u_kind, u_scale = "currency", hdr_unit_scale
                    bindings.append(
                        _AnswerNumberBinding(
                            raw_token=raw_tok,
                            canonical=canon,
                            claim_concepts=row_concepts,
                            token_is_negative=is_negative_token(raw_tok),
                            token_is_explicit_pos=is_explicit_positive_token(raw_tok),
                            left_context=left_ctx,
                            unit_kind=u_kind,
                            unit_scale=u_scale,
                            clause_period=cell_period,
                            clause_period_is_explicit=not cell_period.is_empty,
                            clause_is_comparison=row_is_comp,
                        )
                    )
            continue

        active_ans_headers = []

        # Case 2: Prose sentence(s)
        sentences = [
            s.strip()
            for s in re.split(r"(?<!\d)\.(?:\s+|$)|;\s*", line)
            if s.strip()
        ]
        for sent in sentences:
            # Find date spans so we never treat DD/MM/YYYY components as financial figures
            date_spans = [m.span() for m in _DATE_SLASH_RE.finditer(sent)]
            matches = list(_NUMBER_TOKEN_RE.finditer(sent))
            if not matches:
                continue

            sent_is_comp = bool(_COMPARISON_OR_DELTA_RE.search(sent))
            last_non_empty_concepts: frozenset[str] = frozenset()
            last_clause_period = PeriodSpec()
            prev_fin_end = 0

            for match in matches:
                if any(ds <= match.start() and match.end() <= de for ds, de in date_spans):
                    continue
                raw_tok = match.group(0).strip()
                canon = _canonicalize_decimal_str(raw_tok)
                if canon is None or not _is_financial_figure(raw_tok, canon):
                    continue

                raw_left_span = sent[prev_fin_end : match.start()]
                prev_fin_end = match.end()

                # Strip dates/quarters only when computing metric concepts
                concepts_span = _QUARTER_LABEL_RE.sub(
                    " ", _DATE_SLASH_RE.sub(" ", raw_left_span)
                )
                local_concepts = frozenset(_concept_tokens(concepts_span))
                if local_concepts:
                    last_non_empty_concepts = local_concepts
                else:
                    local_concepts = last_non_empty_concepts

                # Extract clause-local period from the intact raw_left_span
                local_period = extract_period_spec(raw_left_span)
                if not local_period.is_empty:
                    last_clause_period = local_period
                    effective_period = local_period
                    is_explicit_period = True
                else:
                    effective_period = last_clause_period
                    is_explicit_period = False

                after_ctx = sent[match.end() :]
                u_kind, u_scale = extract_answer_unit_after(raw_tok, after_ctx)

                bindings.append(
                    _AnswerNumberBinding(
                        raw_token=raw_tok,
                        canonical=canon,
                        claim_concepts=local_concepts,
                        token_is_negative=is_negative_token(raw_tok),
                        token_is_explicit_pos=is_explicit_positive_token(raw_tok),
                        left_context=raw_left_span,
                        unit_kind=u_kind,
                        unit_scale=u_scale,
                        clause_period=effective_period,
                        clause_period_is_explicit=is_explicit_period,
                        clause_is_comparison=sent_is_comp,
                    )
                )

    return bindings


def _strip_diacritics(text: str) -> str:
    """Fold Vietnamese diacritics to ASCII lowercase for accent-insensitive matching."""
    decomposed = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _levenshtein_le_1(a: str, b: str) -> bool:
    """Return True if edit distance between ``a`` and ``b`` is at most 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for ca, cb in zip(a, b, strict=True) if ca != cb) <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _token_matches_ocr_tolerant(tok_ascii: str, candidate_tokens_ascii: frozenset[str]) -> bool:
    """Match ``tok_ascii`` exactly or within 1 OCR edit for longer non-critical tokens."""
    if tok_ascii in candidate_tokens_ascii:
        return True
    if len(tok_ascii) < 5 or tok_ascii in _EXACT_ONLY_ASCII_TOKENS:
        return False
    return any(
        len(cand) >= 5
        and cand not in _EXACT_ONLY_ASCII_TOKENS
        and _levenshtein_le_1(tok_ascii, cand)
        for cand in candidate_tokens_ascii
    )


def _extract_quarters_from_text(text: str) -> frozenset[int]:
    return extract_period_spec(text).quarters


def _parse_col_header_period(
    col_header: str,
) -> tuple[frozenset[int], frozenset[int], bool | None, bool | None]:
    spec = extract_period_spec(col_header)
    return spec.years, spec.quarters, spec.is_cumulative, spec.is_ending


def _build_source_table_occurrences(
    cited_chunk_texts: Sequence[str],
) -> tuple[
    dict[str, list[_TableCellOccurrence]],
    list[tuple[Decimal, Decimal, int | None, frozenset[str], frozenset[str]]],
]:
    """Index every numeric cell in Markdown tables with row label, column period, sign, and unit."""
    occurrences: dict[str, list[_TableCellOccurrence]] = defaultdict(list)
    row_pairs_with_scale: list[
        tuple[Decimal, Decimal, int | None, frozenset[str], frozenset[str]]
    ] = []

    for chunk_text in cited_chunk_texts:
        chunk_unit_scale = detect_chunk_unit_scale(chunk_text)
        lines = chunk_text.splitlines()
        active_headers: list[str] = []

        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped or not (stripped.startswith("|") and stripped.count("|") >= 2):
                active_headers = []
                continue

            if _TABLE_SEP_RE.match(stripped):
                if idx > 0 and lines[idx - 1].strip().startswith("|"):
                    hdr_cells = [c.strip() for c in lines[idx - 1].strip().strip("|").split("|")]
                    if (
                        idx > 1
                        and lines[idx - 2].strip().startswith("|")
                        and not _TABLE_SEP_RE.match(lines[idx - 2].strip())
                    ):
                        prev_cells = [
                            c.strip() for c in lines[idx - 2].strip().strip("|").split("|")
                        ]
                        if len(prev_cells) == len(hdr_cells) and not any(
                            _FINANCIAL_NUM_RE.search(c) for c in prev_cells
                        ):
                            hdr_cells = [
                                f"{p} {h}".strip()
                                for p, h in zip(prev_cells, hdr_cells, strict=True)
                            ]
                    active_headers = hdr_cells
                continue

            if idx + 1 < len(lines) and _TABLE_SEP_RE.match(lines[idx + 1].strip()):
                continue

            row_label = _extract_markdown_row_label(stripped)
            row_tokens = frozenset(_concept_tokens(row_label)) if row_label else frozenset()
            row_tokens_ascii = frozenset(_strip_diacritics(t) for t in row_tokens)

            cells = [c.strip() for c in stripped.strip("|").split("|")]
            aligned_headers = active_headers if len(active_headers) == len(cells) else []
            # Detect max year among columns in this table so a prior-year 31/12/(Y-1) column
            # is recognized as equivalent to opening balance ("đầu năm Y") while preserving
            # its exact date (31, 12, Y-1) & year Y-1 for strict date/year checks.
            table_header_specs = [extract_period_spec(h) for h in aligned_headers]
            table_max_year = max(
                (y for sp in table_header_specs for y in sp.years),
                default=None,
            )
            row_decimals: list[tuple[Decimal, int | None]] = []

            for cell_idx, cell in enumerate(cells):
                if not cell or (
                    not _FINANCIAL_NUM_RE.search(cell) and _FOOTNOTE_CODE_RE.match(cell)
                ):
                    continue
                col_header = aligned_headers[cell_idx] if cell_idx < len(aligned_headers) else ""
                col_period = (
                    table_header_specs[cell_idx]
                    if cell_idx < len(table_header_specs)
                    else extract_period_spec(col_header)
                )
                if (
                    table_max_year is not None
                    and col_period.is_ending is True
                    and col_period.years
                    and max(col_period.years) < table_max_year
                    and any((d, m) == (31, 12) for d, m, _ in col_period.dates)
                ):
                    col_period = PeriodSpec(
                        years=col_period.years,
                        quarters=col_period.quarters,
                        dates=col_period.dates,
                        is_cumulative=col_period.is_cumulative,
                        cum_months=col_period.cum_months,
                        is_ending=None,
                    )
                col_unit_scale = detect_unit_scale_in_text(col_header)
                cell_unit_scale = col_unit_scale if col_unit_scale is not None else chunk_unit_scale

                for match in _NUMBER_TOKEN_RE.finditer(cell):
                    raw_tok = match.group(0)
                    canon = _canonicalize_decimal_str(raw_tok)
                    if canon is None or not _is_financial_figure(raw_tok, canon):
                        continue
                    cell_is_pct = ("%" in raw_tok) or cell[match.end() :].lstrip().startswith("%")
                    occurrences[canon].append(
                        _TableCellOccurrence(
                            canonical=canon,
                            is_negative=is_negative_token(raw_tok),
                            is_pct=cell_is_pct,
                            unit_scale=cell_unit_scale,
                            row_label=row_label,
                            row_tokens=row_tokens,
                            row_tokens_ascii=row_tokens_ascii,
                            col_header=col_header,
                            col_period=col_period,
                            col_years=col_period.years,
                            col_quarters=col_period.quarters,
                            col_is_cumulative=col_period.is_cumulative,
                            col_is_ending=col_period.is_ending,
                        )
                    )
                    try:
                        val = Decimal(canon)
                        if val > 0:
                            row_decimals.append((val, cell_unit_scale))
                    except InvalidOperation:
                        pass

            # Record same-row numeric pairs with scale for scaled-delta verification
            uniq_row: list[tuple[Decimal, int | None]] = []
            seen_vals: set[Decimal] = set()
            for v, sc in row_decimals:
                if v not in seen_vals:
                    seen_vals.add(v)
                    uniq_row.append((v, sc))
            for i in range(min(len(uniq_row), 8)):
                for j in range(i + 1, min(len(uniq_row), 8)):
                    a, sa = uniq_row[i]
                    b, sb = uniq_row[j]
                    row_pairs_with_scale.append(
                        (a, b, sa if sa == sb else None, row_tokens, row_tokens_ascii)
                    )

    return occurrences, row_pairs_with_scale


def _has_extended_metric_conflict(
    tokens_a_ascii: frozenset[str],
    tokens_b_ascii: frozenset[str],
    *,
    allow_asset_parent: bool = False,
) -> bool:
    """Detect financial antonyms & mutually exclusive account families in ASCII-folded tokens."""
    for word_a, word_b in _ASCII_ANTONYM_PAIRS:
        if word_a in tokens_a_ascii and word_a not in tokens_b_ascii and word_b in tokens_b_ascii:
            return True
        if word_b in tokens_a_ascii and word_b not in tokens_b_ascii and word_a in tokens_b_ascii:
            return True

    if (
        {"phai", "thu"} <= tokens_a_ascii
        and {"phai", "tra"} <= tokens_b_ascii
        and not ({"phai", "thu"} <= tokens_b_ascii)
    ) or (
        {"phai", "tra"} <= tokens_a_ascii
        and {"phai", "thu"} <= tokens_b_ascii
        and not ({"phai", "tra"} <= tokens_b_ascii)
    ):
        return True

    if {"chi", "phi"} <= tokens_a_ascii or {"chi", "phi"} <= tokens_b_ascii:
        if "ban" in tokens_a_ascii and "quan" in tokens_b_ascii and "ban" not in tokens_b_ascii:
            return True
        if "quan" in tokens_a_ascii and "ban" in tokens_b_ascii and "quan" not in tokens_b_ascii:
            return True

    fams_a = [fam for fam in _ASCII_EXCLUSIVE_FAMILIES if fam.issubset(tokens_a_ascii)]
    fams_b = [fam for fam in _ASCII_EXCLUSIVE_FAMILIES if fam.issubset(tokens_b_ascii)]
    if fams_a and fams_b and not any(fam in fams_b for fam in fams_a):
        if allow_asset_parent:
            if fams_a == [_ASSET_FAMILY] and any(fam in _ASSET_CHILD_FAMILIES for fam in fams_b):
                return False
            if fams_b == [_ASSET_FAMILY] and any(fam in _ASSET_CHILD_FAMILIES for fam in fams_a):
                return False
        return True
    return False


def _query_metric_tokens_ascii(query: str, registry: EntityRegistry | None = None) -> frozenset[str]:
    """Extract ASCII-folded metric tokens from the user's question (excluding entity & boilerplate)."""
    reg = registry or get_default_registry()
    cleaned = _QUERY_BOILERPLATE_RE.sub(" ", unicodedata.normalize("NFC", query))
    tokens = _concept_tokens(cleaned, registry=reg)
    stopwords_ascii = {_strip_diacritics(w) for w in _VI_STOPWORDS}
    units_ascii = {_strip_diacritics(w) for w in _UNIT_TOKENS}
    entity_noise_ascii = {_strip_diacritics(w) for w in reg.entity_noise_tokens()}
    folded_tokens = set()
    for tok in tokens:
        folded = _strip_diacritics(tok)
        if not folded or len(folded) <= 1:
            continue
        if folded in stopwords_ascii or folded in units_ascii or folded in entity_noise_ascii:
            continue
        folded_tokens.add(folded)
    return frozenset(folded_tokens)


def _row_matches_query_metric(
    query_tokens_ascii: frozenset[str],
    row_tokens_ascii: frozenset[str],
) -> bool:
    """Strictly verify whether a Markdown table row label matches the metric asked in ``query``."""
    if not query_tokens_ascii or not row_tokens_ascii:
        return False

    if _has_extended_metric_conflict(query_tokens_ascii, row_tokens_ascii, allow_asset_parent=False):
        return False

    required_in_query = query_tokens_ascii & _REQUIRED_QUERY_QUALIFIERS
    if {"chi", "phi"} <= query_tokens_ascii:
        if "ban" in query_tokens_ascii:
            required_in_query |= {"ban"}
        if "quan" in query_tokens_ascii:
            required_in_query |= {"quan"}
        if "ly" in query_tokens_ascii:
            required_in_query |= {"ly"}

    for req_tok in required_in_query:
        if not _token_matches_ocr_tolerant(req_tok, row_tokens_ascii):
            return False

    for narrowing in ("ngan", "dai", "gop", "truoc", "sau", "me", "no", "khac"):
        if narrowing in row_tokens_ascii and narrowing not in query_tokens_ascii:
            return False

    for child_pair in (
        frozenset({"tai", "chinh"}),
        frozenset({"ton", "kho"}),
        frozenset({"phai", "thu"}),
        frozenset({"gia", "von"}),
        frozenset({"khong", "kiem", "soat"}),
    ):
        if child_pair.issubset(row_tokens_ascii) and not child_pair.issubset(query_tokens_ascii):
            return False

    if {"chi", "phi"} <= row_tokens_ascii:
        if "quan" in row_tokens_ascii and "quan" not in query_tokens_ascii:
            return False
        if "ban" in row_tokens_ascii and "ban" not in query_tokens_ascii:
            return False

    matched = sum(
        1 for qtok in query_tokens_ascii if _token_matches_ocr_tolerant(qtok, row_tokens_ascii)
    )
    if len(query_tokens_ascii) == 1:
        return matched >= 1
    return matched >= 2 and (matched / len(query_tokens_ascii)) >= 0.6


def _col_matches_query_period(occ: _TableCellOccurrence, query: str) -> bool:
    """Verify table cell period column agrees with the question when header period is determinable."""
    if not occ.col_header:
        return True
    norm_q = unicodedata.normalize("NFC", query)
    is_comparison = bool(_COMPARISON_OR_DELTA_RE.search(norm_q))
    q_spec = extract_period_spec(norm_q)
    return col_matches_period_spec(occ.col_period, q_spec, allow_prior_year=is_comparison)


def _evaluate_table_binding(
    *,
    binding: _AnswerNumberBinding,
    lookup_canonical: str,
    table_occurrences: dict[str, list[_TableCellOccurrence]],
    query: str | None,
    query_tokens_ascii: frozenset[str],
    query_period: PeriodSpec,
    query_is_comparison: bool,
    is_unit_converted: bool = False,
) -> tuple[bool, str | None, bool]:
    """Verify a figure jointly against table cells on ``(row, period, sign, unit)``.

    Returns ``(ok, failure_reason, matched_query_period)``.
    A figure passes ONLY if at least ONE single ``_TableCellOccurrence`` satisfies
    ALL four axes simultaneously (preventing cross-row/cross-column cherry-picking
    when the same number appears in multiple rows or periods).
    """
    candidates = table_occurrences.get(lookup_canonical)
    if not candidates:
        return True, None, False

    claim_set = set(binding.claim_concepts)
    claim_ascii = frozenset(_strip_diacritics(t) for t in claim_set)
    ans_is_pct = ("%" in binding.raw_token) or (binding.unit_kind == "pct")

    # Determine effective period constraint for this specific figure
    if binding.clause_period_is_explicit:
        target_period = binding.clause_period
        allow_prior = False
    elif not binding.clause_period.is_empty:
        target_period = binding.clause_period
        allow_prior = binding.clause_is_comparison or query_is_comparison
    elif not query_period.is_empty:
        target_period = query_period
        allow_prior = query_is_comparison or binding.clause_is_comparison
    else:
        target_period = PeriodSpec()
        allow_prior = False

    row_ok_any = False
    sign_ok_any = False
    unit_ok_any = False
    period_ok_any = False
    matched_query_period = False

    for occ in candidates:
        # 1. Row metric match
        if claim_set:
            direct_row_ok = _matches_single_source_tokens(claim_set, occ.row_tokens)
            fallback_row_ok = (
                not direct_row_ok
                and bool(query_tokens_ascii)
                and not _has_extended_metric_conflict(
                    claim_ascii, occ.row_tokens_ascii, allow_asset_parent=True
                )
                and _row_matches_query_metric(query_tokens_ascii, occ.row_tokens_ascii)
            )
            row_ok = direct_row_ok or fallback_row_ok
        elif query_tokens_ascii:
            # Fail closed when answer omits metric name ("Giá trị là X VND") but query asks one
            row_ok = _row_matches_query_metric(query_tokens_ascii, occ.row_tokens_ascii)
        else:
            row_ok = bool(occ.row_tokens_ascii)

        if not row_ok:
            continue
        row_ok_any = True

        # 2. Sign match on this SAME cell
        sign_ok = sign_matches_occurrence(
            source_is_negative=occ.is_negative,
            token_is_negative=binding.token_is_negative,
            token_is_explicit_pos=binding.token_is_explicit_pos,
            left_context=binding.left_context,
        )
        if not sign_ok:
            continue
        sign_ok_any = True

        # 3. Unit match on this SAME cell (skipped for already scale-verified unit conversions)
        if is_unit_converted:
            unit_ok = not ans_is_pct
        else:
            if ans_is_pct != occ.is_pct:
                unit_ok = False
            elif (
                binding.unit_kind == "currency"
                and binding.unit_scale is not None
                and occ.unit_scale is not None
            ):
                unit_ok = binding.unit_scale == occ.unit_scale
            else:
                unit_ok = True
        if not unit_ok:
            continue
        unit_ok_any = True

        # 4. Period column match on this SAME cell
        period_ok = col_matches_period_spec(
            occ.col_period, target_period, allow_prior_year=allow_prior
        )
        if not period_ok:
            continue
        period_ok_any = True

        if query_period.is_empty or col_matches_period_spec(
            occ.col_period, query_period, allow_prior_year=query_is_comparison
        ):
            matched_query_period = True
        return True, None, matched_query_period

    # Craft precise diagnostic reason explaining which axis failed
    if not row_ok_any:
        preview = ", ".join(sorted(claim_set or query_tokens_ascii)[:5]) or "không rõ"
        return False, f"{binding.raw_token} (lệch nhãn hàng chỉ tiêu: {preview})", False
    if not sign_ok_any:
        return False, f"{binding.raw_token} (lệch dấu âm/dương so với nguồn)", False
    if not unit_ok_any:
        ans_lbl = unit_scale_label(binding.unit_scale) if binding.unit_kind == "currency" else (
            binding.unit_kind or "không rõ"
        )
        return False, f"{binding.raw_token} (lệch đơn vị tính: câu trả lời ghi {ans_lbl})", False
    if not period_ok_any:
        return False, f"{binding.raw_token} (lệch cột kỳ báo cáo)", False
    return False, f"{binding.raw_token} (không khớp đồng thời dòng/kỳ/dấu/đơn vị)", False


def verify_numbers(
    answer: str,
    cited_chunk_texts: Sequence[str],
    *,
    query: str | None = None,
    cited_source_files: Sequence[str] | None = None,
) -> NumberVerificationResult:
    """Verify numeric existence, derived math, sign, unit/rounding, period, report scope & row binding.

    1. Strips bracketed citations and list numbering prefixes.
    2. Verifies report scope consistency (``hợp nhất`` vs ``riêng lẻ`` and ``VAS`` vs ``IFRS``).
    3. Classifies numbers matching cited chunks directly as ``"exact"`` (preventing ``%`` tokens
       from falsely matching non-percentage integers).
    4. Recomputes remaining numbers via ``_check_derived_number`` (strict display-precision
       rounding tolerance, exact currency unit-scale factors, negative deltas & percentages).
    5. Jointly verifies every exact (and unit-converted derived) figure against source table
       cells on ``(row_label, period_column, sign, unit)`` simultaneously so shared numbers
       across rows/periods, sign flips, unit errors, and wrong period columns are blocked.
    """
    if not answer.strip():
        return NumberVerificationResult(ok=True)

    # Extract filenames from bracket citations as supplemental scope evidence when not explicitly passed
    citation_files = [src for src, _cid, _raw in extract_citation_pairs(answer) if src]
    all_source_files = list(dict.fromkeys([*(cited_source_files or ()), *citation_files]))

    cleaned_answer = strip_citations(answer)
    cleaned_answer = _LIST_PREFIX_RE.sub("", cleaned_answer)
    cleaned_answer_no_q = _QUARTER_LABEL_RE.sub(" ", cleaned_answer)

    source_numbers: set[str] = set()
    for chunk_text in cited_chunk_texts:
        source_numbers.update(_extract_canonical_number_set(chunk_text))
    source_pct_numbers = _extract_source_pct_numbers(cited_chunk_texts)

    source_contexts, source_row_pairs = _build_source_number_contexts(cited_chunk_texts)
    table_occurrences, table_row_pairs_with_scale = _build_source_table_occurrences(
        cited_chunk_texts
    )
    prose_occurrences = _build_source_prose_occurrences(cited_chunk_texts)

    # Build source value entries (canonical, Decimal, is_negative, unit_scale) for unit conversions
    source_value_entries: list[tuple[str, Decimal, bool, int | None]] = []
    seen_src_entry: set[tuple[str, bool, int | None]] = set()
    for canon, occs in table_occurrences.items():
        for occ in occs:
            key = (canon, occ.is_negative, occ.unit_scale)
            if key not in seen_src_entry:
                seen_src_entry.add(key)
                try:
                    val = Decimal(canon)
                    if val > 0:
                        source_value_entries.append((canon, val, occ.is_negative, occ.unit_scale))
                except InvalidOperation:
                    pass
    for canon, poccs in prose_occurrences.items():
        for pocc in poccs:
            key = (canon, pocc.is_negative, pocc.unit_scale)
            if key not in seen_src_entry:
                seen_src_entry.add(key)
                try:
                    val = Decimal(canon)
                    if val > 0:
                        source_value_entries.append((canon, val, pocc.is_negative, pocc.unit_scale))
                except InvalidOperation:
                    pass

    has_unit_scale_cue = bool(
        re.search(
            r"(?i)\b(?:triệu|tỷ|nghìn|ngàn)\b",
            " ".join(cited_chunk_texts) + " " + cleaned_answer,
        )
    )

    rich_bindings = _extract_rich_answer_bindings(cleaned_answer)
    binding_by_raw: dict[str, _AnswerNumberBinding] = {}
    for b in rich_bindings:
        binding_by_raw.setdefault(b.raw_token, b)

    exact: list[str] = []
    exact_decimals: list[Decimal] = []
    exact_scales: list[int | None] = []
    pending_missing: list[tuple[str, str]] = []
    unverified: list[str] = []
    details: list[NumberMatchDetail] = []
    seen_raw: set[str] = set()

    def _check_date(match: re.Match[str]) -> str:
        raw_date = match.group(0)
        d, m, y = match.group(1), match.group(2), match.group(3)
        canon_date = f"{int(d)}/{int(m)}/{y}"
        if raw_date not in seen_raw:
            seen_raw.add(raw_date)
            if canon_date in source_numbers or (
                str(int(d)) in source_numbers
                and str(int(m)) in source_numbers
                and y in source_numbers
            ):
                exact.append(raw_date)
                details.append(NumberMatchDetail(value=raw_date, match_type="exact"))
            else:
                unverified.append(raw_date)
                details.append(NumberMatchDetail(value=raw_date, match_type="unverified"))
        return " "

    remainder = _DATE_SLASH_RE.sub(_check_date, cleaned_answer_no_q)

    for match in _NUMBER_TOKEN_RE.finditer(remainder):
        raw_token = match.group(0).strip()
        if not raw_token or raw_token in seen_raw:
            continue
        canonical = _canonicalize_decimal_str(raw_token)
        if canonical is None:
            continue
        seen_raw.add(raw_token)
        is_pct_tok = "%" in raw_token

        # A percentage token can only be "exact" if it appeared as a percentage in source
        matched_exact = (
            canonical in source_pct_numbers if is_pct_tok else canonical in source_numbers
        )
        if matched_exact:
            exact.append(raw_token)
            details.append(NumberMatchDetail(value=raw_token, match_type="exact"))
            if _is_financial_figure(raw_token, canonical):
                try:
                    val = Decimal(canonical)
                    if val > 0:
                        exact_decimals.append(val)
                        # Record source unit scale for this exact operand when known
                        t_occs = table_occurrences.get(canonical, [])
                        p_occs = prose_occurrences.get(canonical, [])
                        inferred_scale = (
                            t_occs[0].unit_scale
                            if t_occs
                            else (p_occs[0].unit_scale if p_occs else None)
                        )
                        exact_scales.append(inferred_scale)
                except InvalidOperation:
                    pass
        else:
            pending_missing.append((raw_token, canonical))

    # Second pass: verify derived calculations & unit conversions strictly
    derived: list[str] = []
    derived_raw_set: set[str] = set()
    unit_converted_source_canon: dict[str, str] = {}
    query_tokens_ascii_early = _query_metric_tokens_ascii(query) if query else frozenset()

    for raw_token, canonical in pending_missing:
        formula: str | None = None
        if not _YEAR_RE.match(canonical):
            binding = binding_by_raw.get(raw_token)
            # Restrict fallback same-row source pairs to rows matching the claim/query metric
            # so a fabricated percentage/number cannot accidentally match an unrelated row.
            if table_row_pairs_with_scale:
                claim_set_b = set(binding.claim_concepts) if binding else set()
                claim_ascii_b = frozenset(_strip_diacritics(t) for t in claim_set_b)
                scoped_table_pairs: list[tuple[Decimal, Decimal, int | None]] = []
                for a, b, sc, r_toks, r_ascii in table_row_pairs_with_scale:
                    if not claim_set_b and not query_tokens_ascii_early:
                        scoped_table_pairs.append((a, b, sc))
                        continue
                    row_ok = (
                        bool(claim_set_b) and _matches_single_source_tokens(claim_set_b, r_toks)
                    ) or (
                        bool(query_tokens_ascii_early)
                        and not _has_extended_metric_conflict(
                            claim_ascii_b, r_ascii, allow_asset_parent=True
                        )
                        and _row_matches_query_metric(query_tokens_ascii_early, r_ascii)
                    )
                    if row_ok:
                        scoped_table_pairs.append((a, b, sc))
                effective_row_pairs: list[tuple[Decimal, Decimal]] = []
            else:
                scoped_table_pairs = []
                effective_row_pairs = source_row_pairs
            try:
                target_dec = Decimal(canonical)
                formula = _check_derived_number(
                    raw_token=raw_token,
                    target_val=target_dec,
                    answer_exact_vals=exact_decimals,
                    source_row_pairs=effective_row_pairs,
                    has_unit_scale_cue=has_unit_scale_cue,
                    canonical=canonical,
                    target_is_negative=is_negative_token(raw_token),
                    ans_unit_kind=binding.unit_kind if binding else None,
                    ans_unit_scale=binding.unit_scale if binding else None,
                    source_value_entries=source_value_entries,
                    source_row_pairs_with_scale=scoped_table_pairs,
                    answer_exact_scales=exact_scales,
                )
            except InvalidOperation:
                formula = None

        if formula is not None:
            src_ref_match = re.search(r"\[src:([^\]]+)\]", formula)
            display_formula = re.sub(r"\s*\[src:[^\]]+\]", "", formula).strip()
            if src_ref_match:
                unit_converted_source_canon[raw_token] = src_ref_match.group(1)
            derived.append(f"{raw_token} ({display_formula})")
            derived_raw_set.add(raw_token)
            details.append(
                NumberMatchDetail(value=raw_token, match_type="derived", detail=display_formula)
            )
        else:
            unverified.append(raw_token)
            details.append(NumberMatchDetail(value=raw_token, match_type="unverified"))

    # Third pass: Report scope consistency + joint (row, period, sign, unit) verification
    misattributed: list[str] = []
    unverified_set = set(unverified)
    seen_misattr: set[str] = set()

    def _record_misattr(value_lbl: str, msg: str) -> None:
        if msg not in seen_misattr:
            seen_misattr.add(msg)
            misattributed.append(msg)
            details.append(
                NumberMatchDetail(value=value_lbl, match_type="misattributed", detail=msg)
            )

    # 3a. Consolidated vs Separate & VAS vs IFRS check
    scope_issues = check_report_scope_consistency(
        query=query,
        answer=cleaned_answer,
        cited_chunk_texts=cited_chunk_texts,
        cited_source_files=all_source_files,
    )
    for issue in scope_issues:
        _record_misattr("scope", issue)

    # 3b. Joint cell & prose verification for exact figures and unit-converted source figures
    query_tokens_ascii = _query_metric_tokens_ascii(query) if query else frozenset()
    query_period = extract_period_spec(query) if query else PeriodSpec()
    query_is_comparison = bool(query and _COMPARISON_OR_DELTA_RE.search(query))

    checked_table_figures = 0
    any_matched_query_period = False

    for binding in rich_bindings:
        raw_tok = binding.raw_token
        if raw_tok in unverified_set:
            continue

        is_converted = raw_tok in unit_converted_source_canon
        if raw_tok in derived_raw_set and not is_converted:
            # Pure arithmetic derived value (delta/sum/ratio/%) already verified above
            continue

        lookup_canon = unit_converted_source_canon[raw_tok] if is_converted else binding.canonical

        if lookup_canon in table_occurrences:
            checked_table_figures += 1
            ok_cell, err_msg, matched_q_period = _evaluate_table_binding(
                binding=binding,
                lookup_canonical=lookup_canon,
                table_occurrences=table_occurrences,
                query=query,
                query_tokens_ascii=query_tokens_ascii,
                query_period=query_period,
                query_is_comparison=query_is_comparison,
                is_unit_converted=is_converted,
            )
            if matched_q_period:
                any_matched_query_period = True
            if not ok_cell and err_msg:
                _record_misattr(raw_tok, err_msg)
            continue

        # Non-table prose occurrence checks (sign, unit, metric context)
        p_occs = prose_occurrences.get(lookup_canon, [])
        if p_occs:
            ans_is_pct = ("%" in raw_tok) or (binding.unit_kind == "pct")
            prose_sign_ok = any(
                sign_matches_occurrence(
                    source_is_negative=po.is_negative,
                    token_is_negative=binding.token_is_negative,
                    token_is_explicit_pos=binding.token_is_explicit_pos,
                    left_context=binding.left_context,
                )
                for po in p_occs
            )
            if not prose_sign_ok:
                _record_misattr(raw_tok, f"{raw_tok} (lệch dấu âm/dương so với nguồn)")
                continue

            if not is_converted:
                prose_unit_ok = any(
                    (ans_is_pct == po.is_pct)
                    and (
                        binding.unit_kind != "currency"
                        or binding.unit_scale is None
                        or po.unit_scale is None
                        or binding.unit_scale == po.unit_scale
                    )
                    for po in p_occs
                )
                if not prose_unit_ok:
                    _record_misattr(
                        raw_tok,
                        f"{raw_tok} (lệch đơn vị tính: câu trả lời ghi "
                        f"{unit_scale_label(binding.unit_scale)})",
                    )
                    continue

        # Fallback metric context binding for prose figures
        claim_set = set(binding.claim_concepts)
        ctx_list = source_contexts.get(lookup_canon, [])
        if claim_set and ctx_list and not _matches_any_source_context(claim_set, ctx_list):
            terms_preview = ", ".join(sorted(claim_set)[:5])
            _record_misattr(raw_tok, f"{raw_tok} (lệch nhãn hàng chỉ tiêu: {terms_preview})")
        elif not claim_set and query_tokens_ascii and ctx_list:
            q_concepts = _concept_tokens(_QUERY_BOILERPLATE_RE.sub(" ", query or ""))
            if q_concepts and not _matches_any_source_context(q_concepts, ctx_list):
                terms_preview = ", ".join(sorted(q_concepts)[:5])
                _record_misattr(raw_tok, f"{raw_tok} (lệch nhãn hàng chỉ tiêu: {terms_preview})")

    # 3c. Ensure non-comparison single-period queries are actually answered for the requested period
    if (
        checked_table_figures > 0
        and not query_period.is_empty
        and not query_is_comparison
        and not any_matched_query_period
        and not misattributed
    ):
        _record_misattr(
            "period",
            "lệch cột kỳ báo cáo: không có số liệu nào trong câu trả lời khớp kỳ được hỏi",
        )

    verified_all = [*exact, *derived_raw_set]
    return NumberVerificationResult(
        ok=(len(unverified) == 0 and len(misattributed) == 0),
        verified_numbers=verified_all,
        exact_numbers=exact,
        derived_numbers=derived,
        unverified_numbers=unverified,
        misattributed_numbers=misattributed,
        details=details,
    )
