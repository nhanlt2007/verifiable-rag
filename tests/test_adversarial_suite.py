"""Independent adversarial verification test suite (offline, zero LLM/Qdrant mutations).

Executes all 52 versioned attack & hard-control cases in ``data/eval_adversarial.json``
and asserts ``False Accept == 0`` and ``False Refusal == 0``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.eval_adversarial import DEFAULT_ADVERSARIAL_PATH, run_adversarial_suite
from src.generation.number_verifier import verify_numbers

_SUITE_DATA = json.loads(DEFAULT_ADVERSARIAL_PATH.read_text(encoding="utf-8"))
_FIXTURES: dict[str, str] = _SUITE_DATA["fixtures"]
_CASES: list[dict[str, object]] = _SUITE_DATA["cases"]


@pytest.mark.parametrize(
    "case",
    _CASES,
    ids=[f"{c['id']}_{c['category']}" for c in _CASES],
)
def test_adversarial_case(case: dict[str, object]) -> None:
    chunks = [_FIXTURES[str(name)] for name in case["fixtures"]]  # type: ignore[union-attr]
    expected_ok = bool(case["expected_ok"])
    res = verify_numbers(
        answer=str(case["answer"]),
        cited_chunk_texts=chunks,
        query=str(case["query"]) if case.get("query") else None,
    )
    assert res.ok is expected_ok, (
        f"[{case['id']} | {case['category']}] expected_ok={expected_ok}, got ok={res.ok} | "
        f"rationale={case.get('rationale')} | unverified={res.unverified_numbers} | "
        f"misattributed={res.misattributed_numbers} | derived={res.derived_numbers}"
    )


def test_adversarial_suite_aggregate_zero_false_accept_and_zero_false_refusal() -> None:
    assert Path(DEFAULT_ADVERSARIAL_PATH).exists()
    summary = run_adversarial_suite(DEFAULT_ADVERSARIAL_PATH)
    assert summary.suite_version == "adversarial-v1.0"
    assert summary.attack_cases >= 40
    assert summary.control_cases >= 8
    assert summary.false_accept == 0, f"False Accept > 0: {summary.failures}"
    assert summary.false_refusal == 0, f"False Refusal > 0: {summary.failures}"
    assert summary.passed is True
