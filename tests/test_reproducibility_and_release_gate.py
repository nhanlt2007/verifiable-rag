"""Offline unit tests for evaluation reproducibility metadata lock and release gate.

Strictly obeys B2, B3 & B5:
- Zero network/LLM calls.
- All mutation/tampering scenarios run exclusively under ``tmp_path``.
- Never mutates ``data/qdrant_db/``, ``data/ingest_manifest.json``, or evaluation datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import src.evaluation.eval_corpus_5metrics as eval5_module
from src.evaluation.eval_adversarial import run_adversarial_suite
from src.evaluation.reproducibility import (
    build_run_metadata,
    create_reproducibility_lock,
    generate_run_id,
    validate_run_metadata,
)
from src.generation.schemas import (
    Citation,
    GeneratedAnswer,
    NumberVerificationResult,
    RetrievedChunk,
)
from src.ops.release_gate import MANDATORY_TEST_FILES, evaluate_release_gate


def _write_temp_manifest(manifest_path: Path, corpus_sig: str = "sig_test_1234567890abcdef") -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "corpus_signature": corpus_sig,
        "embed_model": "intfloat/multilingual-e5-base",
        "entities_hash": "ent_hash_001",
        "parser_version": "1.0+test",
        "total_chunks": 1357,
        "files": {
            f"doc_{i}.pdf": {"status": "indexed", "chunk_ids": [f"c_{i}"]} for i in range(8)
        },
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_temp_suite(path: Path, version: str = "unit-v1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite_version": version,
        "cases": [
            {
                "case_id": "T01",
                "category": "direct_lookup",
                "query": "Doanh thu thuần năm 2024 là bao nhiêu?",
                "expected_sufficient": True,
                "expected_sources": ["doc_0.pdf"],
                "gold_values": ["804.254.065.280"],
            }
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_temp_adversarial(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite_version": "adversarial-unit-v1",
        "fixtures": {
            "b01": (
                "| Chỉ tiêu | Mã số | 31/12/2024 | 01/01/2024 |\n"
                "| --- | --- | --- | --- |\n"
                "| Nợ ngắn hạn | 310 | 450.000.000 | 400.000.000 |\n"
                "| Nợ dài hạn | 330 | 170.000.000 | 150.000.000 |"
            )
        },
        "cases": [
            {
                "id": "ATK1",
                "category": "right_number_wrong_metric",
                "query": "Nợ dài hạn tại ngày 31/12/2024 là bao nhiêu?",
                "answer": "Nợ dài hạn tại ngày 31/12/2024 là 450.000.000 VND [doc.pdf | c1].",
                "fixtures": ["b01"],
                "expected_ok": False,
            },
            {
                "id": "CTL1",
                "category": "valid_hard_controls",
                "query": "Nợ dài hạn tại ngày 31/12/2024 là bao nhiêu?",
                "answer": "Nợ dài hạn tại ngày 31/12/2024 là 170.000.000 VND [doc.pdf | c1].",
                "fixtures": ["b01"],
                "expected_ok": True,
            },
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_temp_gate_workspace(
    tmp_path: Path,
    *,
    fresh_ret_pct: float = 94.44,
    fresh_num_pct: float = 94.44,
    fresh_fr_pct: float = 5.56,
    legacy_num_pct: float = 90.0,
    eval_false_accept: int = 0,
) -> Path:
    """Create a self-contained synthetic workspace for deterministic release-gate tests."""
    corpus_sig = "aaaa1111bbbb2222cccc3333dddd4444"
    _write_temp_manifest(tmp_path / "data/ingest_manifest.json", corpus_sig=corpus_sig)
    _write_temp_suite(tmp_path / "data/eval_questions.json", version="legacy-v2")
    _write_temp_suite(tmp_path / "data/eval_holdout_25.json", version="legacy-v2")
    _write_temp_suite(tmp_path / "data/eval_holdout_fresh.json", version="holdout-fresh-v1.0")
    _write_temp_adversarial(tmp_path / "data/eval_adversarial.json")

    for rel_test in MANDATORY_TEST_FILES:
        tf = tmp_path / rel_test
        tf.parent.mkdir(parents=True, exist_ok=True)
        tf.write_text("# placeholder regression test\n", encoding="utf-8")

    def _suite_block(
        name: str,
        ret_pct: float,
        num_pct: float,
        fr_pct: float,
        fa_cnt: int,
    ) -> dict[str, Any]:
        return {
            "suite_name": name,
            "metrics": {
                "retrieval_accuracy": {"correct": 18, "total": 20, "pct": ret_pct},
                "numeric_accuracy": {"correct": 18, "total": 20, "pct": num_pct},
                "citation_accuracy": {
                    "correct": 18,
                    "total": 20,
                    "pct": 90.0,
                    "on_answered_correct": 18,
                    "on_answered_total": 18,
                    "on_answered_pct": 100.0,
                },
                "false_refusal": {"count": 1, "total_in_scope": 20, "rate_pct": fr_pct},
                "false_accept": {"count": fa_cnt, "total_negatives": 6, "rate_pct": 0.0 if fa_cnt == 0 else 16.67},
            },
        }

    eval_report = {
        "schema_version": 1,
        "generated_at_utc": "2026-12-16T16:44:19+00:00",
        "git": {"commit": "1234567890abcdef", "short_commit": "1234567", "branch": "main"},
        "corpus": {
            "manifest_present": True,
            "corpus_signature": corpus_sig,
            "pdf_count": 8,
            "total_chunks": 1357,
        },
        "config": {
            "provider": "gemini",
            "llm_model": "gemini-2.5-flash",
            "embedding_model": "intfloat/multilingual-e5-base",
            "reranker_model": "BAAI/bge-reranker-v2-m3",
            "threshold_min_rerank_score": 0.50,
            "cache_disabled": True,
        },
        "suites": {
            "eval_45": _suite_block("eval_45", 100.0, legacy_num_pct, 5.0, eval_false_accept),
            "holdout_25": _suite_block("holdout_25", 100.0, 90.0, 0.0, 0),
            "holdout_fresh_24": _suite_block(
                "holdout_fresh_24", fresh_ret_pct, fresh_num_pct, fresh_fr_pct, 0
            ),
        },
    }
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "eval_8pdf_5metrics_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )

    adv_summary = run_adversarial_suite(
        tmp_path / "data/eval_adversarial.json",
        manifest_path=tmp_path / "data/ingest_manifest.json",
    )
    (docs_dir / "adversarial_eval_report.json").write_text(
        json.dumps(adv_summary.to_dict(), indent=2), encoding="utf-8"
    )
    (docs_dir / "dmn_reconciliation_report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "corpus_signature": corpus_sig,
                "manifest_chunks": 1357,
                "qdrant_count": 1357,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    create_reproducibility_lock(
        repo_root=tmp_path,
        output_path=docs_dir / "eval_reproducibility_lock.json",
    )
    return tmp_path


# ---------------------------------------------------------------------------
# 1. Evaluation reproducibility metadata & tamper detection
# ---------------------------------------------------------------------------


def test_build_and_validate_run_metadata_records_full_provenance_and_detects_tampering(
    tmp_path: Path,
) -> None:
    """build_run_metadata captures run_id/git/models/threshold/corpus/datasets and detects tampering."""
    sig = "deadbeef0123456789abcdef"
    manifest_path = tmp_path / "data/ingest_manifest.json"
    suite_path = tmp_path / "data/eval_holdout_fresh.json"
    _write_temp_manifest(manifest_path, corpus_sig=sig)
    _write_temp_suite(suite_path, version="holdout-fresh-v1.0")

    meta = build_run_metadata(
        run_prefix="eval8pdf",
        timestamp_utc="2026-12-16T16:44:19+00:00",
        git_meta={"commit": "abcdef123456", "short_commit": "abcdef1", "branch": "main", "tag": "v2.0"},
        manifest_path=manifest_path,
        provider="gemini",
        llm_model="gemini-2.5-flash",
        threshold_min_rerank_score=0.50,
        dataset_paths={"holdout_fresh_24": suite_path},
        repo_root=tmp_path,
    )
    assert meta["run_id"].startswith("eval8pdf_20261216T164419Z_abcdef1_")
    assert meta["models"]["llm_model"] == "gemini-2.5-flash"
    assert meta["models"]["embedding_model"] == "intfloat/multilingual-e5-base"
    assert meta["models"]["reranker_model"] == "BAAI/bge-reranker-v2-m3"
    assert meta["threshold_min_rerank_score"] == 0.5
    assert meta["corpus"]["pdf_count"] == 8
    assert meta["corpus"]["total_chunks"] == 1357
    assert meta["corpus"]["corpus_signature"] == sig
    assert meta["datasets"]["holdout_fresh_24"]["version"] == "holdout-fresh-v1.0"
    assert len(meta["datasets"]["holdout_fresh_24"]["sha256"]) == 64

    ok, errs = validate_run_metadata(meta, verify_files_root=tmp_path, expected_corpus_signature=sig)
    assert ok is True, errs

    # Tamper 1 byte in dataset file -> SHA-256 verification must fail
    suite_path.write_text(suite_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    ok_tamper, errs_tamper = validate_run_metadata(meta, verify_files_root=tmp_path, expected_corpus_signature=sig)
    assert ok_tamper is False
    assert any("SHA-256" in e for e in errs_tamper)

    # Corpus signature drift -> must fail
    ok_sig, errs_sig = validate_run_metadata(meta, expected_corpus_signature="other_corpus_sig")
    assert ok_sig is False
    assert any("corpus_signature" in e for e in errs_sig)


def test_run_id_changes_deterministically_when_threshold_model_or_dataset_changes() -> None:
    """run_id is deterministic for identical inputs and sensitive to model/threshold/dataset changes."""
    base_kwargs: dict[str, Any] = {
        "prefix": "eval8pdf",
        "timestamp_utc": "2026-12-16T16:44:19+00:00",
        "short_commit": "65bae62",
        "corpus_signature": "sig_abc",
        "models": {"provider": "gemini", "llm_model": "gemini-2.5-flash"},
        "threshold": 0.50,
        "dataset_hashes": {"eval_45": "hash_a"},
    }
    id_1 = generate_run_id(**base_kwargs)
    id_2 = generate_run_id(**base_kwargs)
    assert id_1 == id_2

    assert generate_run_id(**{**base_kwargs, "threshold": 0.60}) != id_1
    assert generate_run_id(**{**base_kwargs, "dataset_hashes": {"eval_45": "hash_b"}}) != id_1
    assert generate_run_id(**{**base_kwargs, "corpus_signature": "sig_xyz"}) != id_1


def test_run_corpus_5metrics_eval_persists_run_id_and_reproducibility_lock_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_corpus_5metrics_eval records run_id and validated reproducibility block offline in tmp_path."""
    manifest_path = tmp_path / "ingest_manifest.json"
    s1 = tmp_path / "s1.json"
    s2 = tmp_path / "s2.json"
    s3 = tmp_path / "s3.json"
    _write_temp_manifest(manifest_path)
    _write_temp_suite(s1, "legacy-v2")
    _write_temp_suite(s2, "legacy-v2")
    _write_temp_suite(s3, "holdout-fresh-v1.0")

    class _DummyGenerator:
        def __init__(self, **_kw: Any) -> None:
            self.llm_model = "mock-offline-model"

        def generate(self, query: str) -> GeneratedAnswer:
            return GeneratedAnswer(
                query=query,
                answer="Doanh thu thuần năm 2024 là 804.254.065.280 VND [doc_0.pdf | c_0].",
                has_sufficient_context=True,
                citations=[Citation(source_file="doc_0.pdf", page=1, chunk_id="c_0", rerank_score=0.95)],
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk_id="c_0",
                        source_file="doc_0.pdf",
                        page=1,
                        rrf_score=0.03,
                        rerank_score=0.95,
                        text="| Doanh thu thuần | 10 | 804.254.065.280 |",
                    )
                ],
                number_verification=NumberVerificationResult(ok=True, exact_numbers=["804.254.065.280"]),
                latency_ms=12.0,
            )

    monkeypatch.setattr(eval5_module, "RAGAnswerGenerator", _DummyGenerator)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    report = eval5_module.run_corpus_5metrics_eval(
        db_path=str(tmp_path / "unused_db"),
        eval_45_file=s1,
        holdout_25_file=s2,
        holdout_fresh_file=s3,
        manifest_path=manifest_path,
        threshold=0.50,
        provider="mock",
        llm_model="mock-offline-model",
        output_json=out_json,
        output_md=out_md,
        inter_call_delay_sec=0.0,
    )
    assert report["run_id"]
    ok, errs = validate_run_metadata(report["reproducibility"])
    assert ok is True, errs
    assert set(report["reproducibility"]["datasets"].keys()) == {"eval_45", "holdout_25", "holdout_fresh_24"}
    assert f"**Run ID**: `{report['run_id']}`" in out_md.read_text(encoding="utf-8")


def test_adversarial_runner_emits_run_id_and_reproducibility_metadata(tmp_path: Path) -> None:
    """run_adversarial_suite emits validated reproducibility provenance with suite SHA-256."""
    manifest_path = tmp_path / "ingest_manifest.json"
    adv_path = tmp_path / "adv.json"
    _write_temp_manifest(manifest_path)
    _write_temp_adversarial(adv_path)

    summary = run_adversarial_suite(adv_path, manifest_path=manifest_path)
    assert summary.passed is True
    assert summary.false_accept == 0
    assert summary.run_id.startswith("adv_")
    payload = summary.to_dict()
    ok, errs = validate_run_metadata(payload["reproducibility"])
    assert ok is True, errs


# ---------------------------------------------------------------------------
# 2. Release gate evaluator (approved, conditional, blocked, and live repo check)
# ---------------------------------------------------------------------------


def test_release_gate_approves_when_hard_blockers_and_quality_targets_all_pass(tmp_path: Path) -> None:
    """When all hard blockers and quality targets meet thresholds, decision is RELEASE_APPROVED."""
    ws = _build_temp_gate_workspace(tmp_path)
    report = evaluate_release_gate(repo_root=ws, run_deploy_safety=False)
    assert report.decision == "RELEASE_APPROVED"
    assert report.hard_blockers_passed is True
    assert report.quality_targets_passed is True
    assert report.blockers == []
    assert report.known_gaps == []


def test_release_gate_returns_conditional_release_with_explicit_gaps_and_blocks_in_strict_mode(
    tmp_path: Path,
) -> None:
    """Shortfalls in quality targets yield CONDITIONAL_RELEASE with explicit gaps, or BLOCKED in strict mode."""
    ws = _build_temp_gate_workspace(
        tmp_path,
        fresh_ret_pct=83.33,
        fresh_num_pct=83.33,
        fresh_fr_pct=16.67,
        legacy_num_pct=80.0,
    )
    report = evaluate_release_gate(repo_root=ws, run_deploy_safety=False, strict_quality=False)
    assert report.decision == "CONDITIONAL_RELEASE"
    assert report.hard_blockers_passed is True
    assert report.quality_targets_passed is False
    assert len(report.known_gaps) == 4
    assert any("holdout_fresh_24_retrieval_accuracy" in g for g in report.known_gaps)
    assert any("eval_45_numeric_accuracy" in g for g in report.known_gaps)

    strict_report = evaluate_release_gate(repo_root=ws, run_deploy_safety=False, strict_quality=True)
    assert strict_report.decision == "BLOCKED"


def test_release_gate_blocks_on_false_accept_or_dataset_tampering(tmp_path: Path) -> None:
    """Any False Accept > 0 or dataset SHA-256 tamper immediately triggers BLOCKED."""
    ws_fa = _build_temp_gate_workspace(tmp_path / "fa", eval_false_accept=1)
    rep_fa = evaluate_release_gate(repo_root=ws_fa, run_deploy_safety=False)
    assert rep_fa.decision == "BLOCKED"
    assert rep_fa.hard_blockers_passed is False
    assert any("corpus_eval_zero_false_accept" in b for b in rep_fa.blockers)

    ws_tamper = _build_temp_gate_workspace(tmp_path / "tamper")
    fresh_file = ws_tamper / "data/eval_holdout_fresh.json"
    fresh_file.write_text(fresh_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    rep_tamper = evaluate_release_gate(repo_root=ws_tamper, run_deploy_safety=False)
    assert rep_tamper.decision == "BLOCKED"
    assert rep_tamper.hard_blockers_passed is False
    assert any("reproducibility_lock_integrity" in b for b in rep_tamper.blockers)


def test_actual_workspace_release_gate_hard_blockers_pass_and_gaps_published(tmp_path: Path) -> None:
    """Real repo passes all 8 hard release blockers and transparently publishes known quality gaps."""
    repo_root = Path(__file__).resolve().parent.parent
    report = evaluate_release_gate(
        repo_root=repo_root,
        backup_dir=tmp_path / "backups",
        use_git_for_deploy_check=True,
    )
    assert report.hard_blockers_passed is True, f"Hard blockers failed: {report.blockers}"
    assert report.blockers == []
    assert report.decision in {"RELEASE_APPROVED", "CONDITIONAL_RELEASE"}
    assert report.corpus["pdf_count"] == 8
    assert report.corpus["total_chunks"] == 1357
