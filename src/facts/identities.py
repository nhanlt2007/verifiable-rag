"""Accounting identity checks for VAS (B01/B02) and IFRS (BS/IS/CF) structured facts.

Evaluates identities per ``(source_file, statement, period_end, column_role)``:
- VAS B01: ``270 = 100 + 200``, ``270 = 440``, ``440 = 300 + 400``, ``300 = 310 + 330``,
  ``400 = 410 + 430`` (when 410 present; missing 430 treated as 0).
- VAS B02: ``20 = 10 - 11`` (or ``10 + 11`` when template prints code 11 as negative),
  ``50 = 30 + 40`` (+ ``45`` if present), ``60 = 50 - 51 - 52`` (or ``50 + 51 + 52`` when
  template prints code 51 as negative), ``60 = 61 + 62``.
- IFRS BS/IS/CF: corresponding totals and parent/NCI allocations.

Tolerance policy (Phase A, Item 5):
- Exact ``0 VND`` tolerance for ``VND`` statements.
- Explicit rounding tolerance (``±1.000.000 VND`` for ``Triệu VND``, ``±1.000 VND`` for
  ``Nghìn VND``) documented on every check record.
- Violating facts are FLAGGED (``identity_violation:<rule>``), NEVER deleted or mutated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from src.facts.schema import FactRecord, IdentityCheckRecord

TOLERANCE_BY_UNIT: dict[str, int] = {
    "VND": 0,
    "Nghìn VND": 1_000,
    "Triệu VND": 1_000_000,
    "Tỷ VND": 1_000_000_000,
}


def tolerance_for_unit(unit_raw: str | None) -> int:
    return TOLERANCE_BY_UNIT.get(unit_raw or "VND", 0)


def _select_fact(by_code: dict[str, list[FactRecord]], code: str) -> FactRecord | None:
    """Return the first fact for ``code`` that has a non-null integer ``value_vnd``."""
    candidates = by_code.get(code, [])
    for rec in candidates:
        if rec.value_vnd is not None:
            return rec
    return None


def _make_check(
    *,
    anchor: FactRecord,
    rule_name: str,
    formula: str,
    expected_vnd: int,
    actual_vnd: int,
    involved: Sequence[FactRecord],
    extra_detail: str = "",
) -> IdentityCheckRecord:
    tol = tolerance_for_unit(anchor.unit_raw)
    diff = actual_vnd - expected_vnd
    passed = abs(diff) <= tol
    tol_note = (
        "dung sai 0 VND"
        if tol == 0
        else f"dung sai làm tròn ±{tol:,} VND ({anchor.unit_raw})"
    )
    detail = f"{tol_note}" + (f"; {extra_detail}" if extra_detail else "")
    involved_ids = [rec.fact_id for rec in involved if rec.fact_id is not None]
    if not passed:
        flag = f"identity_violation:{rule_name}"
        for rec in involved:
            if flag not in rec.flags:
                rec.flags.append(flag)

    return IdentityCheckRecord(
        source_file=anchor.source_file,
        company=anchor.company,
        statement=anchor.statement,
        period_type=anchor.period_type,
        period_end=anchor.period_end,
        column_role=anchor.column_role,
        rule_name=rule_name,
        formula=formula,
        expected_vnd=expected_vnd,
        actual_vnd=actual_vnd,
        diff_vnd=diff,
        tolerance_vnd=tol,
        unit_raw=anchor.unit_raw,
        passed=passed,
        involved_fact_ids=involved_ids,
        detail=detail,
    )


def evaluate_identities(facts: Sequence[FactRecord]) -> list[IdentityCheckRecord]:
    """Evaluate all applicable VAS & IFRS accounting identities per ``(file, statement, period, col)``.

    Mutates ``flags`` in place on violating ``FactRecord`` instances (appending
    ``identity_violation:<rule_name>``) while NEVER deleting records or altering ``value_vnd``.
    """
    grouped: dict[tuple[str, str, str | None, str], dict[str, list[FactRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in facts:
        if rec.line_code is None:
            continue
        key = (rec.source_file, rec.statement, rec.period_end, rec.column_role)
        grouped[key][rec.line_code].append(rec)

    checks: list[IdentityCheckRecord] = []

    for (_sf, stmt, _pend, _role), by_code in sorted(
        grouped.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2] or ""), x[0][3])
    ):
        if stmt == "B01":
            checks.extend(_check_vas_b01(by_code))
        elif stmt == "B02":
            checks.extend(_check_vas_b02(by_code))
        elif stmt == "IFRS_BS":
            checks.extend(_check_ifrs_bs(by_code))
        elif stmt == "IFRS_IS":
            checks.extend(_check_ifrs_is(by_code))
        elif stmt == "IFRS_CF":
            checks.extend(_check_ifrs_cf(by_code))

    return checks


def _check_vas_b01(by_code: dict[str, list[FactRecord]]) -> list[IdentityCheckRecord]:
    out: list[IdentityCheckRecord] = []
    f100 = _select_fact(by_code, "100")
    f200 = _select_fact(by_code, "200")
    f270 = _select_fact(by_code, "270")
    f300 = _select_fact(by_code, "300")
    f310 = _select_fact(by_code, "310")
    f330 = _select_fact(by_code, "330")
    f400 = _select_fact(by_code, "400")
    f410 = _select_fact(by_code, "410")
    f430 = _select_fact(by_code, "430")
    f440 = _select_fact(by_code, "440")

    if f270 and f100 and f200:
        assert f270.value_vnd is not None and f100.value_vnd is not None and f200.value_vnd is not None
        out.append(
            _make_check(
                anchor=f270,
                rule_name="b01_270_eq_100_plus_200",
                formula="270 = 100 + 200",
                expected_vnd=f100.value_vnd + f200.value_vnd,
                actual_vnd=f270.value_vnd,
                involved=[f270, f100, f200],
            )
        )

    if f270 and f440:
        assert f270.value_vnd is not None and f440.value_vnd is not None
        out.append(
            _make_check(
                anchor=f270,
                rule_name="b01_270_eq_440",
                formula="270 = 440",
                expected_vnd=f440.value_vnd,
                actual_vnd=f270.value_vnd,
                involved=[f270, f440],
            )
        )

    if f440 and f300 and f400:
        assert f440.value_vnd is not None and f300.value_vnd is not None and f400.value_vnd is not None
        out.append(
            _make_check(
                anchor=f440,
                rule_name="b01_440_eq_300_plus_400",
                formula="440 = 300 + 400",
                expected_vnd=f300.value_vnd + f400.value_vnd,
                actual_vnd=f440.value_vnd,
                involved=[f440, f300, f400],
            )
        )

    if f300 and f310 and f330:
        assert f300.value_vnd is not None and f310.value_vnd is not None and f330.value_vnd is not None
        out.append(
            _make_check(
                anchor=f300,
                rule_name="b01_300_eq_310_plus_330",
                formula="300 = 310 + 330",
                expected_vnd=f310.value_vnd + f330.value_vnd,
                actual_vnd=f300.value_vnd,
                involved=[f300, f310, f330],
            )
        )

    if f400 and f410:
        assert f400.value_vnd is not None and f410.value_vnd is not None
        v430 = f430.value_vnd if (f430 and f430.value_vnd is not None) else 0
        involved = [f400, f410, *([f430] if f430 else [])]
        out.append(
            _make_check(
                anchor=f400,
                rule_name="b01_400_eq_410_plus_430",
                formula="400 = 410 + 430" if f430 else "400 = 410 (+ 430=0)",
                expected_vnd=f410.value_vnd + v430,
                actual_vnd=f400.value_vnd,
                involved=involved,
            )
        )
    return out


def _check_vas_b02(by_code: dict[str, list[FactRecord]]) -> list[IdentityCheckRecord]:
    out: list[IdentityCheckRecord] = []
    f10 = _select_fact(by_code, "10")
    f11 = _select_fact(by_code, "11")
    f20 = _select_fact(by_code, "20")
    f30 = _select_fact(by_code, "30")
    f40 = _select_fact(by_code, "40")
    f45 = _select_fact(by_code, "45")
    f50 = _select_fact(by_code, "50")
    f51 = _select_fact(by_code, "51")
    f52 = _select_fact(by_code, "52")
    f60 = _select_fact(by_code, "60")
    f61 = _select_fact(by_code, "61")
    f62 = _select_fact(by_code, "62")

    if f20 and f10 and f11:
        assert f20.value_vnd is not None and f10.value_vnd is not None and f11.value_vnd is not None
        # Some VAS templates (e.g. MWG) print COGS (11) in parentheses as negative -> 20 = 10 + 11;
        # standard templates print COGS positive -> 20 = 10 - 11.
        if f11.value_vnd < 0:
            exp_20 = f10.value_vnd + f11.value_vnd
            formula_20 = "20 = 10 + 11 (mẫu ghi âm giá vốn)"
        else:
            exp_20 = f10.value_vnd - f11.value_vnd
            formula_20 = "20 = 10 - 11"
        out.append(
            _make_check(
                anchor=f20,
                rule_name="b02_20_eq_10_minus_11",
                formula=formula_20,
                expected_vnd=exp_20,
                actual_vnd=f20.value_vnd,
                involved=[f20, f10, f11],
            )
        )

    if f50 and f30 and f40:
        assert f50.value_vnd is not None and f30.value_vnd is not None and f40.value_vnd is not None
        v45 = f45.value_vnd if (f45 and f45.value_vnd is not None) else 0
        involved = [f50, f30, f40, *([f45] if f45 else [])]
        out.append(
            _make_check(
                anchor=f50,
                rule_name="b02_50_eq_30_plus_40",
                formula="50 = 30 + 40 + 45" if f45 else "50 = 30 + 40",
                expected_vnd=f30.value_vnd + f40.value_vnd + v45,
                actual_vnd=f50.value_vnd,
                involved=involved,
            )
        )

    if f60 and f50 and (f51 is not None or f52 is not None):
        assert f60.value_vnd is not None and f50.value_vnd is not None
        v51 = f51.value_vnd if (f51 and f51.value_vnd is not None) else 0
        v52 = f52.value_vnd if (f52 and f52.value_vnd is not None) else 0
        involved = [f60, f50, *([f51] if f51 else []), *([f52] if f52 else [])]
        # Detect template sign convention from current tax line 51 (and COGS 11):
        # When 51 is printed in parentheses (negative expense, e.g. MWG), net profit is 50 + 51 + 52.
        # When 51 is printed positive (standard VAS B02), net profit is 50 - 51 - 52.
        expenses_negative_template = (f11 is not None and f11.value_vnd is not None and f11.value_vnd < 0) or (
            f51 is not None and f51.value_vnd is not None and f51.value_vnd < 0 and f50.value_vnd > 0
        )
        if expenses_negative_template:
            exp_60 = f50.value_vnd + v51 + v52
            formula_60 = "60 = 50 + 51 + 52 (mẫu ghi âm chi phí thuế)"
        else:
            exp_60 = f50.value_vnd - v51 - v52
            formula_60 = "60 = 50 - 51 - 52"
        out.append(
            _make_check(
                anchor=f60,
                rule_name="b02_60_eq_50_minus_51_minus_52",
                formula=formula_60,
                expected_vnd=exp_60,
                actual_vnd=f60.value_vnd,
                involved=involved,
            )
        )

    if f60 and f61 and f62:
        assert f60.value_vnd is not None and f61.value_vnd is not None and f62.value_vnd is not None
        out.append(
            _make_check(
                anchor=f60,
                rule_name="b02_60_eq_61_plus_62",
                formula="60 = 61 + 62",
                expected_vnd=f61.value_vnd + f62.value_vnd,
                actual_vnd=f60.value_vnd,
                involved=[f60, f61, f62],
            )
        )
    return out


def _check_ifrs_bs(by_code: dict[str, list[FactRecord]]) -> list[IdentityCheckRecord]:
    out: list[IdentityCheckRecord] = []
    f100 = _select_fact(by_code, "IFRS_BS_100")
    f200 = _select_fact(by_code, "IFRS_BS_200")
    f270 = _select_fact(by_code, "IFRS_BS_270")
    f300 = _select_fact(by_code, "IFRS_BS_300")
    f310 = _select_fact(by_code, "IFRS_BS_310")
    f330 = _select_fact(by_code, "IFRS_BS_330")
    f400 = _select_fact(by_code, "IFRS_BS_400")
    f400_own = _select_fact(by_code, "IFRS_BS_400_OWNERS")
    f429 = _select_fact(by_code, "IFRS_BS_429")
    f440 = _select_fact(by_code, "IFRS_BS_440")

    if f270 and f100 and f200:
        assert f270.value_vnd is not None and f100.value_vnd is not None and f200.value_vnd is not None
        out.append(
            _make_check(
                anchor=f270,
                rule_name="ifrs_bs_assets_sum",
                formula="Tổng tài sản = Tài sản ngắn hạn + Tài sản dài hạn",
                expected_vnd=f100.value_vnd + f200.value_vnd,
                actual_vnd=f270.value_vnd,
                involved=[f270, f100, f200],
            )
        )
    if f270 and f440:
        assert f270.value_vnd is not None and f440.value_vnd is not None
        out.append(
            _make_check(
                anchor=f270,
                rule_name="ifrs_bs_balance_eq",
                formula="Tổng tài sản = Tổng nợ phải trả và vốn chủ sở hữu",
                expected_vnd=f440.value_vnd,
                actual_vnd=f270.value_vnd,
                involved=[f270, f440],
            )
        )
    if f440 and f300 and f400:
        assert f440.value_vnd is not None and f300.value_vnd is not None and f400.value_vnd is not None
        out.append(
            _make_check(
                anchor=f440,
                rule_name="ifrs_bs_sources_sum",
                formula="Tổng nợ phải trả & VCSH = Nợ phải trả + Vốn chủ sở hữu",
                expected_vnd=f300.value_vnd + f400.value_vnd,
                actual_vnd=f440.value_vnd,
                involved=[f440, f300, f400],
            )
        )
    if f300 and f310 and f330:
        assert f300.value_vnd is not None and f310.value_vnd is not None and f330.value_vnd is not None
        out.append(
            _make_check(
                anchor=f300,
                rule_name="ifrs_bs_liabilities_sum",
                formula="Nợ phải trả = Nợ ngắn hạn + Nợ dài hạn",
                expected_vnd=f310.value_vnd + f330.value_vnd,
                actual_vnd=f300.value_vnd,
                involved=[f300, f310, f330],
            )
        )
    if f400 and f400_own and f429:
        assert f400.value_vnd is not None and f400_own.value_vnd is not None and f429.value_vnd is not None
        out.append(
            _make_check(
                anchor=f400,
                rule_name="ifrs_bs_equity_split",
                formula="Vốn chủ sở hữu = VCSH cổ đông Công ty + Lợi ích CĐKKS",
                expected_vnd=f400_own.value_vnd + f429.value_vnd,
                actual_vnd=f400.value_vnd,
                involved=[f400, f400_own, f429],
            )
        )
    return out


def _check_ifrs_is(by_code: dict[str, list[FactRecord]]) -> list[IdentityCheckRecord]:
    out: list[IdentityCheckRecord] = []
    f10 = _select_fact(by_code, "IFRS_IS_10")
    f11 = _select_fact(by_code, "IFRS_IS_11")
    f20 = _select_fact(by_code, "IFRS_IS_20")
    f50 = _select_fact(by_code, "IFRS_IS_50")
    ftax = _select_fact(by_code, "IFRS_IS_TAX")
    f60 = _select_fact(by_code, "IFRS_IS_60")
    f61 = _select_fact(by_code, "IFRS_IS_61")
    f62 = _select_fact(by_code, "IFRS_IS_62")

    if f20 and f10 and f11:
        assert f20.value_vnd is not None and f10.value_vnd is not None and f11.value_vnd is not None
        exp_20 = f10.value_vnd + f11.value_vnd if f11.value_vnd < 0 else f10.value_vnd - f11.value_vnd
        out.append(
            _make_check(
                anchor=f20,
                rule_name="ifrs_is_gross_profit",
                formula="Lợi nhuận gộp = Doanh thu + Giá vốn (âm)",
                expected_vnd=exp_20,
                actual_vnd=f20.value_vnd,
                involved=[f20, f10, f11],
            )
        )
    if f60 and f50 and ftax:
        assert f60.value_vnd is not None and f50.value_vnd is not None and ftax.value_vnd is not None
        exp_60 = f50.value_vnd + ftax.value_vnd if ftax.value_vnd < 0 else f50.value_vnd - ftax.value_vnd
        out.append(
            _make_check(
                anchor=f60,
                rule_name="ifrs_is_pat",
                formula="Lợi nhuận thuần = Lợi nhuận trước thuế + Thuế TNDN (âm)",
                expected_vnd=exp_60,
                actual_vnd=f60.value_vnd,
                involved=[f60, f50, ftax],
            )
        )
    if f60 and f61 and f62:
        assert f60.value_vnd is not None and f61.value_vnd is not None and f62.value_vnd is not None
        out.append(
            _make_check(
                anchor=f60,
                rule_name="ifrs_is_pat_alloc",
                formula="Lợi nhuận thuần = Cổ đông Công ty + Cổ đông không kiểm soát",
                expected_vnd=f61.value_vnd + f62.value_vnd,
                actual_vnd=f60.value_vnd,
                involved=[f60, f61, f62],
            )
        )
    return out


def _check_ifrs_cf(by_code: dict[str, list[FactRecord]]) -> list[IdentityCheckRecord]:
    out: list[IdentityCheckRecord] = []
    f20 = _select_fact(by_code, "IFRS_CF_20")
    f30 = _select_fact(by_code, "IFRS_CF_30")
    f40 = _select_fact(by_code, "IFRS_CF_40")
    f50 = _select_fact(by_code, "IFRS_CF_50")

    if f50 and f20 and f30 and f40:
        assert (
            f50.value_vnd is not None
            and f20.value_vnd is not None
            and f30.value_vnd is not None
            and f40.value_vnd is not None
        )
        out.append(
            _make_check(
                anchor=f50,
                rule_name="ifrs_cf_net_change",
                formula="LCT thuần trong năm = HĐKD + HĐĐT + HĐTC",
                expected_vnd=f20.value_vnd + f30.value_vnd + f40.value_vnd,
                actual_vnd=f50.value_vnd,
                involved=[f50, f20, f30, f40],
            )
        )
    return out
