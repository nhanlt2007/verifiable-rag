"""Deterministic numeric provenance verifier for Fact Store answers (Phase B4).

Guarantees that EVERY financial figure emitted in a Fact Store answer comes strictly from:
1. A retrieved ``FactRecord`` in ``used_facts`` (in native reporting unit or VND), OR
2. An explicit deterministic calculation result in ``calculations`` (with formula).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from src.facts.schema import FactRecord
from src.factstore.calculator import CalculationProvenance, native_value_from_fact

# Strip citations ([file | p.10 | mã 100 | chunk_id]), ISO/DMY dates, line codes, and page numbers
_CITATION_BRACKET_RE = re.compile(r"\[[^\]]+\]")
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b")
_CODE_PAGE_YEAR_RE = re.compile(
    r"\b(?:mã\s+(?:số\s+)?[A-Za-z0-9_]+|trang\s+\d+|p\.\d+|năm\s+20\d{2}|quý\s+[1-4]|"
    r"\d+\s+tháng|kỳ\s+\d{4}-\d{2}-\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:[.,]\d+)*%?(?![A-Za-z0-9_])")


@dataclass(frozen=True, slots=True)
class FactProvenanceCheck:
    """Result of verifying every number in a Fact Store answer against SQLite provenance."""

    ok: bool
    verified_numbers: tuple[str, ...]
    unverified_numbers: tuple[str, ...]


def _canon_decimal(token: str) -> str | None:
    s = token.strip().lstrip("+").rstrip("%")
    if not s:
        return None
    neg = s.startswith("-")
    core = s[1:] if neg else s
    dots = core.count(".")
    commas = core.count(",")
    if dots > 0 and commas > 0:
        if core.rfind(",") > core.rfind("."):
            cleaned = core.replace(".", "").replace(",", ".")
        else:
            cleaned = core.replace(",", "")
    elif dots > 1:
        cleaned = core.replace(".", "")
    elif commas > 1:
        cleaned = core.replace(",", "")
    elif dots == 1:
        left, right = core.split(".")
        cleaned = f"{left}{right}" if len(right) == 3 and left != "0" else core
    elif commas == 1:
        left, right = core.split(",")
        cleaned = f"{left}{right}" if len(right) == 3 and left != "0" else f"{left}.{right}"
    else:
        cleaned = core
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    if neg:
        dec = -dec
    out = format(dec.normalize(), "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return out or "0"


def _add_decimal_variants(allowed: set[str], val: Decimal | int) -> None:
    d = Decimal(val)
    for v in (d, abs(d)):
        s = format(v.normalize(), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        allowed.add(s or "0")


def verify_fact_answer_provenance(
    answer_text: str,
    used_facts: Sequence[FactRecord],
    calculations: Sequence[CalculationProvenance] = (),
) -> FactProvenanceCheck:
    """Verify every numeric figure in ``answer_text`` is backed by ``used_facts`` or ``calculations``."""
    allowed_canon: set[str] = set()
    allowed_pct: set[str] = set()

    for rec in used_facts:
        if rec.value_vnd is None:
            continue
        _add_decimal_variants(allowed_canon, rec.value_vnd)
        nat, _ = native_value_from_fact(rec)
        _add_decimal_variants(allowed_canon, nat)

    for calc in calculations:
        _add_decimal_variants(allowed_canon, calc.result_vnd)
        c_res = _canon_decimal(calc.result_native)
        if c_res is not None:
            allowed_canon.add(c_res)
            allowed_canon.add(c_res.lstrip("-"))
        for op in calc.operands_native:
            c_op = _canon_decimal(op)
            if c_op is not None:
                allowed_canon.add(c_op)
                allowed_canon.add(c_op.lstrip("-"))
        if calc.pct_change_str:
            c_pct = _canon_decimal(calc.pct_change_str)
            if c_pct is not None:
                allowed_pct.add(c_pct)
                allowed_pct.add(c_pct.lstrip("-"))

    # Strip non-metric metadata tokens (citations, dates, line codes, page numbers, years)
    cleaned = _CITATION_BRACKET_RE.sub(" ", answer_text)
    cleaned = _DATE_RE.sub(" ", cleaned)
    cleaned = _CODE_PAGE_YEAR_RE.sub(" ", cleaned)

    verified: list[str] = []
    unverified: list[str] = []
    for m in _NUMBER_RE.finditer(cleaned):
        raw = m.group(0)
        is_pct = raw.endswith("%")
        canon = _canon_decimal(raw)
        if canon is None:
            continue
        if is_pct:
            if canon in allowed_pct or canon.lstrip("-") in allowed_pct:
                verified.append(raw)
            else:
                unverified.append(raw)
        else:
            if canon in allowed_canon or canon.lstrip("-") in allowed_canon:
                verified.append(raw)
            else:
                unverified.append(raw)

    return FactProvenanceCheck(
        ok=len(unverified) == 0,
        verified_numbers=tuple(verified),
        unverified_numbers=tuple(unverified),
    )
