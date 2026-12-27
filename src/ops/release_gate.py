"""Release gate evaluator for Verifiable RAG.

Verifies hard production blockers and reports quality target gaps transparently:

Hard Blockers (MUST all pass for release):
1. Adversarial verifier suite (``adversarial-v1.0``): ``false_accept == 0`` & ``false_refusal == 0``.
2. Live 8-PDF corpus evaluation (``eval_45``, ``holdout_25``, ``holdout_fresh_24``):
   ``false_accept == 0`` on EVERY suite and ``citation_accuracy (on answered) == 100%``.
3. DMN source-PDF reconciliation: store parity + metadata hygiene + reference line items +
   accounting identities all PASS.
4. Reproducibility lock: ``corpus_signature`` matches active ``data/ingest_manifest.json``
   and SHA-256 digests match all locked evaluation datasets and reports.
5. Deployment safety (``deploy_check``): RW permissions, ``.gitignore`` hygiene, 0 secrets.
6. Mandatory regression test files present (guardrail, adversarial, reconciliation, ops).

Quality Target Thresholds (published transparently — any shortfall is listed in ``known_gaps``):
- Legacy suites (``eval_45``, ``holdout_25``): ``retrieval_accuracy >= 90%``,
  ``numeric_accuracy >= 85%``, ``false_refusal_rate <= 10%``.
- Fresh unseen holdout (``holdout_fresh_24``): ``retrieval_accuracy >= 85%``,
  ``numeric_accuracy >= 85%``, ``false_refusal_rate <= 10%``.

Decisions:
- ``RELEASE_APPROVED``: All hard blockers AND all quality targets passed.
- ``CONDITIONAL_RELEASE``: All hard blockers passed (0 False Accept, secure, reproducible),
  but >= 1 quality target has a published gap (unless ``--strict-quality`` is enabled).
- ``BLOCKED``: >= 1 hard blocker failed (or quality gap under ``--strict-quality``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.eval_adversarial import DEFAULT_ADVERSARIAL_PATH, run_adversarial_suite
from src.evaluation.reproducibility import (
    collect_corpus_metadata,
    collect_git_metadata,
    validate_run_metadata,
)
from src.ingestion.incremental_ingest import (
    DEFAULT_MANIFEST_PATH,
    atomic_write_json,
    sha256_file_stream,
)
from src.ops.deploy_check import run_deploy_check

DEFAULT_LOCK_PATH = Path("docs/eval_reproducibility_lock.json")
DEFAULT_EVAL_REPORT_PATH = Path("docs/eval_8pdf_5metrics_report.json")
DEFAULT_RECONCILE_REPORT_PATH = Path("docs/dmn_reconciliation_report.json")
DEFAULT_GATE_REPORT_JSON = Path("docs/release_gate_report.json")

MANDATORY_TEST_FILES: tuple[str, ...] = (
    "tests/test_verify_regression.py",
    "tests/test_adversarial_suite.py",
    "tests/test_corpus_reconciliation.py",
    "tests/test_eval_5metrics.py",
    "tests/test_ops_resilience.py",
    "tests/test_security_hardening.py",
)


@dataclass(frozen=True, slots=True)
class ReleaseThresholds:
    """Explicit numerical release thresholds separating hard safety blockers from quality targets."""

    max_false_accept: int = 0
    max_adversarial_false_refusal: int = 0
    min_citation_on_answered_pct: float = 100.0
    min_legacy_retrieval_pct: float = 90.0
    min_fresh_retrieval_pct: float = 85.0
    min_numeric_accuracy_pct: float = 85.0
    max_false_refusal_rate_pct: float = 10.0


@dataclass(slots=True)
class GateCheck:
    name: str
    category: str  # "hard_blocker" | "quality_target"
    passed: bool
    actual: str
    threshold: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "passed": self.passed,
            "actual": self.actual,
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass(slots=True)
class ReleaseGateReport:
    decision: str  # "RELEASE_APPROVED" | "CONDITIONAL_RELEASE" | "BLOCKED"
    hard_blockers_passed: bool
    quality_targets_passed: bool
    evaluated_at_utc: str
    git: dict[str, Any]
    corpus: dict[str, Any]
    hard_checks: list[GateCheck] = field(default_factory=list)
    quality_checks: list[GateCheck] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    known_gaps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "decision": self.decision,
            "hard_blockers_passed": self.hard_blockers_passed,
            "quality_targets_passed": self.quality_targets_passed,
            "evaluated_at_utc": self.evaluated_at_utc,
            "git": self.git,
            "corpus": self.corpus,
            "hard_checks": [c.to_dict() for c in self.hard_checks],
            "quality_checks": [c.to_dict() for c in self.quality_checks],
            "blockers": self.blockers,
            "known_gaps": self.known_gaps,
        }


def _resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path)


def evaluate_release_gate(
    *,
    repo_root: Path = Path("."),
    eval_report_path: Path = DEFAULT_EVAL_REPORT_PATH,
    adversarial_suite_path: Path = DEFAULT_ADVERSARIAL_PATH,
    reconciliation_report_path: Path = DEFAULT_RECONCILE_REPORT_PATH,
    reproducibility_lock_path: Path = DEFAULT_LOCK_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    thresholds: ReleaseThresholds = ReleaseThresholds(),
    strict_quality: bool = False,
    run_deploy_safety: bool = True,
    backup_dir: Path | None = None,
    use_git_for_deploy_check: bool = True,
) -> ReleaseGateReport:
    """Evaluate all release-gate blockers and quality targets deterministically offline."""
    root = repo_root.resolve()
    eval_file = _resolve(root, eval_report_path)
    adv_file = _resolve(root, adversarial_suite_path)
    rec_file = _resolve(root, reconciliation_report_path)
    lock_file = _resolve(root, reproducibility_lock_path)
    man_file = _resolve(root, manifest_path)

    git_meta = collect_git_metadata(root)
    corpus_meta = collect_corpus_metadata(man_file)
    active_sig = corpus_meta.get("corpus_signature")

    hard_checks: list[GateCheck] = []
    quality_checks: list[GateCheck] = []

    # 1. Independent adversarial verifier suite (live offline run — deterministic)
    if adv_file.exists():
        adv = run_adversarial_suite(adv_file, manifest_path=man_file)
        adv_ok = (
            adv.false_accept <= thresholds.max_false_accept
            and adv.false_refusal <= thresholds.max_adversarial_false_refusal
        )
        hard_checks.append(
            GateCheck(
                name="adversarial_suite_zero_false_accept",
                category="hard_blocker",
                passed=adv_ok,
                actual=(
                    f"FA={adv.false_accept}/{adv.attack_cases}, "
                    f"FR={adv.false_refusal}/{adv.control_cases} ({adv.suite_version})"
                ),
                threshold=f"FA=={thresholds.max_false_accept}, FR=={thresholds.max_adversarial_false_refusal}",
                detail="Bộ kiểm thử đối kháng độc lập chạy trực tiếp qua verify_numbers().",
            )
        )
    else:
        hard_checks.append(
            GateCheck(
                name="adversarial_suite_zero_false_accept",
                category="hard_blocker",
                passed=False,
                actual="missing",
                threshold="FA==0",
                detail=f"Không tìm thấy bộ đối kháng '{adv_file}'.",
            )
        )

    # 2. Live 5-metric corpus evaluation report (hard: 0 False Accept & 100% answered citation;
    #    quality targets: retrieval, numeric, false refusal)
    if eval_file.exists():
        eval_data = json.loads(eval_file.read_text(encoding="utf-8"))
        suites = eval_data.get("suites", {})
        total_fa = 0
        total_neg = 0
        all_answered_cite_ok = True
        answered_cite_parts: list[str] = []

        for sname, sdata in suites.items():
            m = sdata.get("metrics", {})
            fa = m.get("false_accept", {})
            fr = m.get("false_refusal", {})
            ret = m.get("retrieval_accuracy", {})
            num = m.get("numeric_accuracy", {})
            cite = m.get("citation_accuracy", {})

            fa_cnt = int(fa.get("count", 0))
            neg_cnt = int(fa.get("total_negatives", 0))
            total_fa += fa_cnt
            total_neg += neg_cnt

            on_ans_pct = float(cite.get("on_answered_pct", 0.0))
            if on_ans_pct < thresholds.min_citation_on_answered_pct:
                all_answered_cite_ok = False
            answered_cite_parts.append(
                f"{sname}={cite.get('on_answered_correct', 0)}/{cite.get('on_answered_total', 0)}"
            )

            is_fresh = "fresh" in sname.lower()
            ret_min = (
                thresholds.min_fresh_retrieval_pct
                if is_fresh
                else thresholds.min_legacy_retrieval_pct
            )
            ret_pct = float(ret.get("pct", 0.0))
            quality_checks.append(
                GateCheck(
                    name=f"{sname}_retrieval_accuracy",
                    category="quality_target",
                    passed=(ret_pct >= ret_min),
                    actual=f"{ret.get('correct', 0)}/{ret.get('total', 0)} ({ret_pct:.1f}%)",
                    threshold=f">= {ret_min:.1f}%",
                    detail=(
                        ""
                        if ret_pct >= ret_min
                        else f"Thiếu {ret_min - ret_pct:.1f} điểm % so với ngưỡng mục tiêu."
                    ),
                )
            )

            num_pct = float(num.get("pct", 0.0))
            quality_checks.append(
                GateCheck(
                    name=f"{sname}_numeric_accuracy",
                    category="quality_target",
                    passed=(num_pct >= thresholds.min_numeric_accuracy_pct),
                    actual=f"{num.get('correct', 0)}/{num.get('total', 0)} ({num_pct:.1f}%)",
                    threshold=f">= {thresholds.min_numeric_accuracy_pct:.1f}%",
                    detail=(
                        ""
                        if num_pct >= thresholds.min_numeric_accuracy_pct
                        else f"Thiếu {thresholds.min_numeric_accuracy_pct - num_pct:.1f} điểm % so với ngưỡng mục tiêu."
                    ),
                )
            )

            fr_pct = float(fr.get("rate_pct", 0.0))
            quality_checks.append(
                GateCheck(
                    name=f"{sname}_false_refusal_rate",
                    category="quality_target",
                    passed=(fr_pct <= thresholds.max_false_refusal_rate_pct),
                    actual=f"{fr.get('count', 0)}/{fr.get('total_in_scope', 0)} ({fr_pct:.1f}%)",
                    threshold=f"<= {thresholds.max_false_refusal_rate_pct:.1f}%",
                    detail=(
                        ""
                        if fr_pct <= thresholds.max_false_refusal_rate_pct
                        else f"Vượt {fr_pct - thresholds.max_false_refusal_rate_pct:.1f} điểm % so với ngưỡng mục tiêu."
                    ),
                )
            )

        hard_checks.append(
            GateCheck(
                name="corpus_eval_zero_false_accept",
                category="hard_blocker",
                passed=(total_fa <= thresholds.max_false_accept and len(suites) > 0),
                actual=f"FA={total_fa}/{total_neg} trên {len(suites)} tập",
                threshold=f"FA=={thresholds.max_false_accept}",
                detail="Không chấp nhận bất kỳ câu bẫy nào trên toàn bộ tập 45 + 25 + holdout mới.",
            )
        )
        hard_checks.append(
            GateCheck(
                name="answered_citation_accuracy_100pct",
                category="hard_blocker",
                passed=(all_answered_cite_ok and len(suites) > 0),
                actual=", ".join(answered_cite_parts) or "none",
                threshold=f">= {thresholds.min_citation_on_answered_pct:.1f}%",
                detail="Mọi câu trả lời được chấp nhận đều phải trích dẫn 100% đúng tệp nguồn kỳ vọng.",
            )
        )

        # Verify report corpus signature aligns with active manifest
        report_sig = (eval_data.get("corpus") or {}).get("corpus_signature")
        sig_ok = bool(active_sig) and (report_sig == active_sig)
        hard_checks.append(
            GateCheck(
                name="eval_corpus_signature_alignment",
                category="hard_blocker",
                passed=sig_ok,
                actual=f"report={str(report_sig)[:12]} vs manifest={str(active_sig)[:12]}",
                threshold="exact match",
                detail="Đảm bảo báo cáo 5 chỉ số được đo trên đúng trạng thái kho dữ liệu hiện hành.",
            )
        )
    else:
        hard_checks.append(
            GateCheck(
                name="corpus_eval_zero_false_accept",
                category="hard_blocker",
                passed=False,
                actual="missing",
                threshold="FA==0",
                detail=f"Thiếu báo cáo đánh giá 5 chỉ số '{eval_file}'.",
            )
        )

    # 3. Source-PDF & accounting-identity reconciliation report
    if rec_file.exists():
        rec_data = json.loads(rec_file.read_text(encoding="utf-8"))
        rec_ok = bool(rec_data.get("passed")) and (
            not active_sig or rec_data.get("corpus_signature") == active_sig
        )
        hard_checks.append(
            GateCheck(
                name="corpus_source_reconciliation",
                category="hard_blocker",
                passed=rec_ok,
                actual=(
                    f"passed={rec_data.get('passed')}, "
                    f"chunks={rec_data.get('qdrant_count')}/{rec_data.get('manifest_chunks')}"
                ),
                threshold="passed==True & corpus_signature match",
                detail="Đối chiếu 4 lớp: parity Qdrant/manifest/chunks + metadata + dòng B01/B02 + đẳng thức kế toán.",
            )
        )
    else:
        hard_checks.append(
            GateCheck(
                name="corpus_source_reconciliation",
                category="hard_blocker",
                passed=False,
                actual="missing",
                threshold="passed==True",
                detail=f"Thiếu báo cáo đối chiếu PDF nguồn '{rec_file}'.",
            )
        )

    # 4. Reproducibility lock validation (datasets & reports SHA-256)
    if lock_file.exists():
        lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
        meta_ok, meta_errs = validate_run_metadata(
            lock_data,
            verify_files_root=root,
            expected_corpus_signature=active_sig,
        )
        # Also verify SHA-256 of locked report artifacts
        artifact_errs: list[str] = []
        for art_name, art_spec in (lock_data.get("artifacts") or {}).items():
            art_path = root / str(art_spec.get("path") or "")
            if not art_path.exists():
                artifact_errs.append(f"Thiếu artifact '{art_name}' ({art_path}).")
            elif sha256_file_stream(art_path) != str(art_spec.get("sha256") or ""):
                artifact_errs.append(f"Artifact '{art_name}' thay đổi SHA-256 so với lock.")
        all_lock_errs = [*meta_errs, *artifact_errs]
        hard_checks.append(
            GateCheck(
                name="reproducibility_lock_integrity",
                category="hard_blocker",
                passed=(meta_ok and len(artifact_errs) == 0),
                actual=f"run_id={lock_data.get('run_id', 'missing')}",
                threshold="all metadata & SHA-256 verified",
                detail="ok" if not all_lock_errs else "; ".join(all_lock_errs),
            )
        )
    else:
        hard_checks.append(
            GateCheck(
                name="reproducibility_lock_integrity",
                category="hard_blocker",
                passed=False,
                actual="missing",
                threshold="valid lockfile",
                detail=f"Thiếu tệp khóa tái lập '{lock_file}'.",
            )
        )

    # 5. Deployment safety check (permissions, .gitignore, secret scan)
    if run_deploy_safety:
        dep = run_deploy_check(
            repo_root=root,
            backup_dir=backup_dir,
            use_git=use_git_for_deploy_check,
        )
        hard_checks.append(
            GateCheck(
                name="deploy_safety_and_secret_hygiene",
                category="hard_blocker",
                passed=dep.passed,
                actual=(
                    f"perm={dep.permissions_ok}, gitignore={dep.gitignore_ok}, "
                    f"secrets={dep.secrets_ok} ({dep.files_scanned} files)"
                ),
                threshold="all True, 0 secrets",
                detail=(
                    "ok"
                    if dep.passed
                    else f"missing_gi={dep.missing_gitignore_entries}, secret_findings={len(dep.secret_findings)}"
                ),
            )
        )

    # 6. Mandatory regression & resilience test coverage files present
    missing_tests = [rel for rel in MANDATORY_TEST_FILES if not (root / rel).exists()]
    hard_checks.append(
        GateCheck(
            name="mandatory_regression_test_files",
            category="hard_blocker",
            passed=(len(missing_tests) == 0),
            actual=f"{len(MANDATORY_TEST_FILES) - len(missing_tests)}/{len(MANDATORY_TEST_FILES)} files",
            threshold=f"{len(MANDATORY_TEST_FILES)}/{len(MANDATORY_TEST_FILES)}",
            detail="ok" if not missing_tests else f"Thiếu: {missing_tests}",
        )
    )

    hard_passed = all(c.passed for c in hard_checks)
    quality_passed = all(c.passed for c in quality_checks)
    blockers = [f"{c.name}: actual={c.actual} (req {c.threshold}) {c.detail}".strip() for c in hard_checks if not c.passed]
    known_gaps = [f"{c.name}: actual={c.actual} (target {c.threshold}) {c.detail}".strip() for c in quality_checks if not c.passed]

    if not hard_passed or (strict_quality and not quality_passed):
        decision = "BLOCKED"
    elif quality_passed:
        decision = "RELEASE_APPROVED"
    else:
        decision = "CONDITIONAL_RELEASE"

    return ReleaseGateReport(
        decision=decision,
        hard_blockers_passed=hard_passed,
        quality_targets_passed=quality_passed,
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        git=git_meta,
        corpus=corpus_meta,
        hard_checks=hard_checks,
        quality_checks=quality_checks,
        blockers=blockers,
        known_gaps=known_gaps,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra Cổng Phát Hành (Release Gate) Verifiable RAG.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--strict-quality", action="store_true", help="Ép các Quality Target thành Hard Blocker.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = evaluate_release_gate(
        repo_root=args.repo_root,
        strict_quality=args.strict_quality,
    )
    if args.output_json is not None:
        atomic_write_json(args.output_json, report.to_dict())

    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"\n=== VERIFIABLE RAG RELEASE GATE: {report.decision} ===")
        print(
            f"hard_blockers_passed={report.hard_blockers_passed} | "
            f"quality_targets_passed={report.quality_targets_passed} | "
            f"corpus={report.corpus.get('pdf_count')} PDF / {report.corpus.get('total_chunks')} chunks"
        )
        print("\n[HARD BLOCKERS]")
        for c in report.hard_checks:
            print(f"  - [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.actual} (req: {c.threshold})")
        print("\n[QUALITY TARGETS]")
        for c in report.quality_checks:
            print(f"  - [{'PASS' if c.passed else 'GAP '}] {c.name}: {c.actual} (target: {c.threshold})")
        if report.blockers:
            print("\nBLOCKERS:")
            for b in report.blockers:
                print(f"  x {b}")
        if report.known_gaps:
            print("\nKNOWN GAPS (công bố minh bạch):")
            for g in report.known_gaps:
                print(f"  ! {g}")

    return 0 if report.decision != "BLOCKED" else 1


if __name__ == "__main__":
    sys.exit(main())
