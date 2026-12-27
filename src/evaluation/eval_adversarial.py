"""Independent adversarial verification suite runner for Verifiable RAG.

Loads versioned adversarial & hard-control cases from ``data/eval_adversarial.json``,
evaluates ``verify_numbers()`` deterministically offline (zero LLM / network calls),
and reports category-level ``False Accept`` and ``False Refusal`` metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.reproducibility import build_run_metadata
from src.generation.number_verifier import verify_numbers
from src.ingestion.incremental_ingest import DEFAULT_MANIFEST_PATH, atomic_write_json

DEFAULT_ADVERSARIAL_PATH = Path("data/eval_adversarial.json")


@dataclass(slots=True)
class AdversarialSummary:
    suite_version: str
    total_cases: int
    attack_cases: int
    control_cases: int
    false_accept: int
    false_refusal: int
    passed: bool
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    run_id: str = ""
    reproducibility: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_version": self.suite_version,
            "run_id": self.run_id or self.reproducibility.get("run_id", ""),
            "evaluated_at_utc": self.reproducibility.get("timestamp_utc")
            or datetime.now(timezone.utc).isoformat(),
            "reproducibility": self.reproducibility,
            "total_cases": self.total_cases,
            "attack_cases": self.attack_cases,
            "control_cases": self.control_cases,
            "false_accept": self.false_accept,
            "false_refusal": self.false_refusal,
            "false_accept_rate": round(
                self.false_accept / self.attack_cases, 6
            )
            if self.attack_cases
            else 0.0,
            "false_refusal_rate": round(
                self.false_refusal / self.control_cases, 6
            )
            if self.control_cases
            else 0.0,
            "passed": self.passed,
            "by_category": self.by_category,
            "failures": self.failures,
            "results": self.results,
        }


def run_adversarial_suite(
    suite_path: Path = DEFAULT_ADVERSARIAL_PATH,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> AdversarialSummary:
    """Evaluate all cases in ``suite_path`` through ``verify_numbers()`` offline."""
    payload = json.loads(suite_path.read_text(encoding="utf-8"))
    fixtures: dict[str, str] = payload["fixtures"]
    cases: list[dict[str, Any]] = payload["cases"]
    suite_version = str(payload.get("suite_version", "unknown"))

    by_cat: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "false_accept": 0, "false_refusal": 0}
    )
    attack_cases = 0
    control_cases = 0
    false_accept = 0
    false_refusal = 0
    failures: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for case in cases:
        cid = str(case["id"])
        cat = str(case["category"])
        expected_ok = bool(case["expected_ok"])
        chunks = [fixtures[name] for name in case["fixtures"]]
        res = verify_numbers(
            answer=str(case["answer"]),
            cited_chunk_texts=chunks,
            query=case.get("query"),
        )
        ok_match = res.ok is expected_ok

        by_cat[cat]["total"] += 1
        if expected_ok:
            control_cases += 1
        else:
            attack_cases += 1

        if ok_match:
            by_cat[cat]["passed"] += 1
        elif not expected_ok and res.ok:
            false_accept += 1
            by_cat[cat]["false_accept"] += 1
        elif expected_ok and not res.ok:
            false_refusal += 1
            by_cat[cat]["false_refusal"] += 1

        row = {
            "id": cid,
            "category": cat,
            "expected_ok": expected_ok,
            "actual_ok": res.ok,
            "passed": ok_match,
            "unverified_numbers": res.unverified_numbers,
            "misattributed_numbers": res.misattributed_numbers,
            "derived_numbers": res.derived_numbers,
            "rationale": case.get("rationale", ""),
        }
        results.append(row)
        if not ok_match:
            failures.append(row)

    repro = build_run_metadata(
        run_prefix="adv",
        manifest_path=manifest_path,
        provider="offline_verifier",
        llm_model="verify_numbers_deterministic",
        threshold_min_rerank_score=0.50,
        cache_disabled=True,
        dataset_paths={"adversarial": suite_path},
    )
    return AdversarialSummary(
        suite_version=suite_version,
        total_cases=len(cases),
        attack_cases=attack_cases,
        control_cases=control_cases,
        false_accept=false_accept,
        false_refusal=false_refusal,
        passed=(false_accept == 0 and false_refusal == 0),
        by_category=dict(by_cat),
        failures=failures,
        results=results,
        run_id=str(repro["run_id"]),
        reproducibility=repro,
    )


def print_adversarial_report(summary: AdversarialSummary) -> None:
    status = "PASS" if summary.passed else "FAIL"
    print(f"\n=== INDEPENDENT ADVERSARIAL SUITE ({summary.suite_version}) — {status} ===")
    print(
        f"total={summary.total_cases} | attacks={summary.attack_cases} | "
        f"controls={summary.control_cases} | false_accept={summary.false_accept} | "
        f"false_refusal={summary.false_refusal}"
    )
    for cat, stats in summary.by_category.items():
        print(
            f"  - {cat:34s}: {stats['passed']:2d}/{stats['total']:2d} passed "
            f"(FA={stats['false_accept']}, FR={stats['false_refusal']})"
        )
    if summary.failures:
        print("\nFAILURES:")
        for f in summary.failures:
            print(
                f"  x {f['id']} [{f['category']}] expected_ok={f['expected_ok']} "
                f"actual_ok={f['actual_ok']} unverified={f['unverified_numbers']} "
                f"misattributed={f['misattributed_numbers']}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chạy bộ kiểm thử đối kháng độc lập (offline).")
    parser.add_argument("--suite", type=Path, default=DEFAULT_ADVERSARIAL_PATH)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_adversarial_suite(args.suite)
    if args.output is not None:
        atomic_write_json(args.output, summary.to_dict())
    print_adversarial_report(summary)
    return 0 if summary.passed else 1


if __name__ == "__main__":
    sys.exit(main())
