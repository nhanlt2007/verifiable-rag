"""Offline unit tests for Phase D statistical helpers (exact McNemar & Wilson 95% CI)."""

from __future__ import annotations

from src.evaluation.run_ablation import mcnemar_exact_pvalue, wilson_ci_95


def test_mcnemar_exact_binomial_pvalue() -> None:
    # No discordant pairs -> p = 1.0
    assert mcnemar_exact_pvalue(0, 0) == 1.0
    # Equal discordant pairs -> p = 1.0
    assert mcnemar_exact_pvalue(3, 3) == 1.0
    # b=2, c=12 (n=14): 2 * (C(14,0)+C(14,1)+C(14,2)) / 2^14 = 2 * (1+14+91) / 16384 = 212 / 16384 = 0.012939
    assert abs(mcnemar_exact_pvalue(2, 12) - 0.012939) < 1e-6
    # b=0, c=5: 2 / 32 = 0.0625 (NOT significant at 0.05)
    assert mcnemar_exact_pvalue(0, 5) == 0.0625
    # b=0, c=6: 2 / 64 = 0.03125 (significant at 0.05)
    assert mcnemar_exact_pvalue(0, 6) == 0.03125


def test_wilson_ci_95_ablation() -> None:
    lo, hi = wilson_ci_95(65, 67)
    assert 89.0 < lo < 90.5 and 99.0 < hi < 99.5
    assert wilson_ci_95(0, 0) == (0.0, 0.0)
