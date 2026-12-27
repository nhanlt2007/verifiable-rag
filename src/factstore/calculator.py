"""Deterministic financial unit formatting and exact arithmetic calculator (Phase B2/B4).

All differences, sums, and percentage changes are computed directly from integer
``value_vnd`` fields in ``data/facts.db`` — NEVER delegated to an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from src.facts.extractor import UNIT_MULTIPLIERS
from src.facts.schema import FactRecord


@dataclass(frozen=True, slots=True)
class CalculationProvenance:
    """Exact deterministic arithmetic trace attached to ``fact_provenance``."""

    operation: str  # diff | pct_change | compare_companies
    formula: str
    unit_raw: str
    operands_native: tuple[str, ...]
    result_native: str
    result_vnd: int
    pct_change_str: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "formula": self.formula,
            "unit_raw": self.unit_raw,
            "operands_native": list(self.operands_native),
            "result_native": self.result_native,
            "result_vnd": self.result_vnd,
            "pct_change_str": self.pct_change_str,
        }


def format_vn_number(value: int | Decimal) -> str:
    """Format an integer or exact Decimal with Vietnamese dot thousands separators."""
    if isinstance(value, int):
        sign = "-" if value < 0 else ""
        return f"{sign}{abs(value):,}".replace(",", ".")
    neg = value < 0
    abs_val = abs(value)
    if abs_val == abs_val.to_integral_value():
        return f"{'-' if neg else ''}{int(abs_val):,}".replace(",", ".")
    norm = format(abs_val.normalize(), "f")
    int_part, frac_part = norm.split(".")
    grouped_int = f"{int(int_part):,}".replace(",", ".")
    return f"{'-' if neg else ''}{grouped_int},{frac_part}"


def unit_label_vi(unit_raw: str | None) -> str:
    u = (unit_raw or "VND").strip()
    if u == "Triệu VND":
        return "triệu VND"
    if u == "Nghìn VND":
        return "nghìn VND"
    if u == "Tỷ VND":
        return "tỷ VND"
    return "VND"


def native_value_from_fact(rec: FactRecord) -> tuple[Decimal, str]:
    """Convert ``rec.value_vnd`` back to the statement's exact native reporting unit."""
    assert rec.value_vnd is not None
    unit_raw = rec.unit_raw or "VND"
    if "eps_unit_override_vnd" in rec.flags or rec.line_code in {"70", "71", "IFRS_IS_70", "IFRS_IS_71"}:
        return Decimal(rec.value_vnd), "VND"
    mult = UNIT_MULTIPLIERS.get(unit_raw, 1)
    return Decimal(rec.value_vnd) / Decimal(mult), unit_raw


def format_fact_value(rec: FactRecord) -> str:
    """Format a fact's numeric value in its native unit, clearly noting accounting parentheses when negative."""
    native, unit_raw = native_value_from_fact(rec)
    u_lbl = unit_label_vi(unit_raw)
    formatted = format_vn_number(native)
    if native < 0:
        abs_fmt = format_vn_number(abs(native))
        return f"{formatted} {u_lbl} (ghi trên bảng là ({abs_fmt}) {u_lbl})"
    return f"{formatted} {u_lbl}"


def compute_period_diff(
    current_fact: FactRecord,
    prior_fact: FactRecord,
    *,
    include_pct: bool = True,
) -> CalculationProvenance:
    """Deterministically compute ``current - prior`` (and ``%`` change) with explicit formula."""
    assert current_fact.value_vnd is not None and prior_fact.value_vnd is not None

    # Use shared native unit when both facts have identical unit_raw; otherwise compute in VND
    if (current_fact.unit_raw or "VND") == (prior_fact.unit_raw or "VND"):
        cur_nat, unit_raw = native_value_from_fact(current_fact)
        pri_nat, _ = native_value_from_fact(prior_fact)
    else:
        cur_nat = Decimal(current_fact.value_vnd)
        pri_nat = Decimal(prior_fact.value_vnd)
        unit_raw = "VND"

    diff_nat = cur_nat - pri_nat
    diff_vnd = current_fact.value_vnd - prior_fact.value_vnd
    u_lbl = unit_label_vi(unit_raw)

    cur_s = format_vn_number(cur_nat)
    pri_s = format_vn_number(pri_nat)
    diff_s = format_vn_number(diff_nat)
    pri_expr = f"({pri_s})" if pri_nat < 0 else pri_s
    formula = f"{cur_s} - {pri_expr} = {diff_s} {u_lbl}"

    pct_str: str | None = None
    if include_pct and prior_fact.value_vnd != 0:
        pct = (Decimal(diff_vnd) / Decimal(abs(prior_fact.value_vnd))) * Decimal(100)
        pct_q = pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        pct_str = f"{'+' if pct_q > 0 else ''}{format(pct_q, 'f').replace('.', ',')}%"
        formula = f"{formula} ({pct_str})"

    return CalculationProvenance(
        operation="pct_change" if (include_pct and pct_str is not None) else "diff",
        formula=formula,
        unit_raw=unit_raw,
        operands_native=(cur_s, pri_s),
        result_native=diff_s,
        result_vnd=diff_vnd,
        pct_change_str=pct_str,
    )


def compute_company_comparison(
    fact_a: FactRecord,
    fact_b: FactRecord,
) -> CalculationProvenance:
    """Deterministically compare two companies' figures in a common unit (VND when units differ)."""
    assert fact_a.value_vnd is not None and fact_b.value_vnd is not None
    if (fact_a.unit_raw or "VND") == (fact_b.unit_raw or "VND"):
        val_a, unit_raw = native_value_from_fact(fact_a)
        val_b, _ = native_value_from_fact(fact_b)
    else:
        val_a = Decimal(fact_a.value_vnd)
        val_b = Decimal(fact_b.value_vnd)
        unit_raw = "VND"

    diff_nat = val_a - val_b
    diff_vnd = fact_a.value_vnd - fact_b.value_vnd
    u_lbl = unit_label_vi(unit_raw)
    sa = format_vn_number(val_a)
    sb = format_vn_number(val_b)
    sd = format_vn_number(diff_nat)
    sb_expr = f"({sb})" if val_b < 0 else sb
    formula = f"{sa} - {sb_expr} = {sd} {u_lbl}"
    return CalculationProvenance(
        operation="compare_companies",
        formula=formula,
        unit_raw=unit_raw,
        operands_native=(sa, sb),
        result_native=sd,
        result_vnd=diff_vnd,
    )
