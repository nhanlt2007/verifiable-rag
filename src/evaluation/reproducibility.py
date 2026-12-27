"""Evaluation reproducibility metadata & dataset/corpus version locking.

Standardizes run provenance for every evaluation report and release-gate audit:
- ``run_id``: deterministic-format identifier (UTC timestamp + short git commit + config/data digest)
- ``timestamp_utc``: ISO-8601 UTC execution timestamp
- ``git``: commit SHA, short commit, branch, exact tag (if any), describe label, dirty flag
- ``models``: provider, LLM model, embedding model, reranker model
- ``threshold_min_rerank_score`` & cache mode
- ``corpus``: indexed PDF count, total chunks, ``corpus_signature``, parser/entities hashes
- ``datasets``: per-suite path, version, case count, and streamed SHA-256 fingerprint

Obeys B2/B3/B5: purely read-only on corpus/eval files and never stores secrets or API keys.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ingestion.incremental_ingest import (
    DEFAULT_MANIFEST_PATH,
    atomic_write_json,
    load_manifest,
    sha256_file_stream,
)
from src.retrieval.hybrid_search import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
)

REPRODUCIBILITY_SCHEMA_VERSION = 1


def _run_git(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(cwd) if cwd is not None else None,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return None


def collect_git_metadata(repo_root: Path | None = None) -> dict[str, Any]:
    """Collect current git commit, branch, exact tag, describe label, and dirty status."""
    commit = _run_git(["rev-parse", "HEAD"], cwd=repo_root) or "unknown"
    short_commit = _run_git(["rev-parse", "--short", "HEAD"], cwd=repo_root) or "unknown"
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root) or "unknown"
    exact_tag = _run_git(["describe", "--tags", "--exact-match"], cwd=repo_root) or None
    describe = _run_git(["describe", "--tags", "--always"], cwd=repo_root) or short_commit
    porcelain = _run_git(["status", "--porcelain"], cwd=repo_root)
    dirty = bool(porcelain) if porcelain is not None else False
    return {
        "commit": commit,
        "short_commit": short_commit,
        "branch": branch,
        "tag": exact_tag,
        "describe": describe,
        "dirty": dirty,
    }


def collect_corpus_metadata(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Read corpus statistics & cryptographic signature from ``data/ingest_manifest.json``."""
    if not manifest_path.exists():
        return {
            "manifest_present": False,
            "corpus_signature": None,
            "pdf_count": 0,
            "total_chunks": 0,
            "embed_model": None,
            "entities_hash": None,
            "parser_version": None,
            "indexed_files": [],
        }

    manifest = load_manifest(manifest_path)
    files = manifest.get("files", {})
    indexed = sorted(
        fname
        for fname, entry in files.items()
        if isinstance(entry, dict) and entry.get("status") == "indexed"
    )
    return {
        "manifest_present": True,
        "corpus_signature": manifest.get("corpus_signature"),
        "pdf_count": len(indexed),
        "total_chunks": int(manifest.get("total_chunks") or 0),
        "embed_model": manifest.get("embed_model"),
        "entities_hash": manifest.get("entities_hash"),
        "parser_version": manifest.get("parser_version"),
        "indexed_files": indexed,
    }


def fingerprint_dataset(
    suite_path: Path,
    *,
    suite_name: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute immutable SHA-256, version, and case count for an evaluation dataset file."""
    resolved = suite_path.resolve()
    if base_dir is not None:
        try:
            display_path = resolved.relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            display_path = str(suite_path)
    else:
        display_path = str(suite_path)

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        version = str(raw.get("suite_version") or "unversioned")
        cases = raw.get("cases", [])
        case_count = len(cases) if isinstance(cases, list) else 0
    elif isinstance(raw, list):
        version = "legacy-v2"
        case_count = len(raw)
    else:
        raise ValueError(f"Định dạng file dữ liệu đánh giá không hợp lệ: '{suite_path}'")

    return {
        "suite_name": suite_name or suite_path.stem,
        "path": display_path,
        "version": version,
        "case_count": case_count,
        "sha256": sha256_file_stream(resolved),
    }


def generate_run_id(
    *,
    prefix: str = "eval",
    timestamp_utc: str,
    short_commit: str,
    corpus_signature: str | None,
    models: Mapping[str, Any],
    threshold: float,
    dataset_hashes: Mapping[str, str],
) -> str:
    """Build a traceable, collision-resistant ``run_id`` binding time, code, corpus, models & data."""
    try:
        dt = datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00"))
        ts_compact = dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    except ValueError:
        ts_compact = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    digest_payload = {
        "corpus_signature": corpus_signature,
        "models": dict(models),
        "threshold": round(float(threshold), 4),
        "datasets": dict(sorted(dataset_hashes.items())),
    }
    raw_blob = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    short_hash = hashlib.sha256(raw_blob).hexdigest()[:8]
    safe_commit = (short_commit or "nogit")[:12]
    return f"{prefix}_{ts_compact}_{safe_commit}_{short_hash}"


def build_run_metadata(
    *,
    run_prefix: str = "eval",
    timestamp_utc: str | None = None,
    git_meta: Mapping[str, Any] | None = None,
    corpus_meta: Mapping[str, Any] | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    provider: str = "gemini",
    llm_model: str | None = "gemini-2.5-flash",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    threshold_min_rerank_score: float = 0.50,
    cache_disabled: bool = True,
    dataset_paths: Mapping[str, Path] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Construct complete reproducibility metadata block for an evaluation run."""
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    git_info = dict(git_meta) if git_meta is not None else collect_git_metadata(repo_root)
    corpus_info = (
        dict(corpus_meta) if corpus_meta is not None else collect_corpus_metadata(manifest_path)
    )
    models_info = {
        "provider": provider,
        "llm_model": llm_model,
        "embedding_model": embedding_model,
        "reranker_model": reranker_model,
    }

    datasets: dict[str, dict[str, Any]] = {}
    dataset_hashes: dict[str, str] = {}
    for sname, spath in (dataset_paths or {}).items():
        fp = fingerprint_dataset(spath, suite_name=sname, base_dir=repo_root)
        datasets[sname] = fp
        dataset_hashes[sname] = fp["sha256"]

    run_id = generate_run_id(
        prefix=run_prefix,
        timestamp_utc=ts,
        short_commit=str(git_info.get("short_commit") or "unknown"),
        corpus_signature=corpus_info.get("corpus_signature"),
        models=models_info,
        threshold=threshold_min_rerank_score,
        dataset_hashes=dataset_hashes,
    )
    return {
        "schema_version": REPRODUCIBILITY_SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": ts,
        "git": git_info,
        "models": models_info,
        "threshold_min_rerank_score": round(float(threshold_min_rerank_score), 4),
        "cache_disabled": bool(cache_disabled),
        "corpus": corpus_info,
        "datasets": datasets,
    }


def validate_run_metadata(
    meta: Mapping[str, Any],
    *,
    verify_files_root: Path | None = None,
    expected_corpus_signature: str | None = None,
    require_corpus_signature: bool = True,
    require_datasets: bool = True,
) -> tuple[bool, list[str]]:
    """Validate completeness and cryptographic consistency of a run metadata block."""
    errors: list[str] = []

    if meta.get("schema_version") != REPRODUCIBILITY_SCHEMA_VERSION:
        errors.append(f"schema_version không hợp lệ: {meta.get('schema_version')!r}")
    if not str(meta.get("run_id") or "").strip():
        errors.append("Thiếu run_id.")
    ts = str(meta.get("timestamp_utc") or "").strip()
    if not ts:
        errors.append("Thiếu timestamp_utc.")
    else:
        try:
            datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            errors.append(f"timestamp_utc không đúng chuẩn ISO-8601: {ts!r}")

    git_info = meta.get("git")
    if not isinstance(git_info, Mapping) or not str(git_info.get("commit") or "").strip():
        errors.append("Thiếu git.commit.")

    models = meta.get("models")
    if not isinstance(models, Mapping):
        errors.append("Thiếu khối models.")
    else:
        for field in ("provider", "embedding_model", "reranker_model"):
            if not str(models.get(field) or "").strip():
                errors.append(f"Thiếu models.{field}.")

    if meta.get("threshold_min_rerank_score") is None:
        errors.append("Thiếu threshold_min_rerank_score.")

    corpus = meta.get("corpus")
    if not isinstance(corpus, Mapping):
        errors.append("Thiếu khối corpus.")
    else:
        if require_corpus_signature:
            sig = str(corpus.get("corpus_signature") or "").strip()
            if not sig:
                errors.append("Thiếu corpus.corpus_signature.")
            elif expected_corpus_signature and sig != expected_corpus_signature:
                errors.append(
                    f"corpus_signature không khớp (lock={sig[:12]} != current={expected_corpus_signature[:12]})."
                )
            if int(corpus.get("pdf_count") or 0) <= 0:
                errors.append("corpus.pdf_count phải > 0.")
            if int(corpus.get("total_chunks") or 0) <= 0:
                errors.append("corpus.total_chunks phải > 0.")

    datasets = meta.get("datasets")
    if require_datasets:
        if not isinstance(datasets, Mapping) or not datasets:
            errors.append("Thiếu danh sách datasets kèm SHA-256.")
        else:
            for sname, fp in datasets.items():
                if not isinstance(fp, Mapping) or not str(fp.get("sha256") or "").strip():
                    errors.append(f"Dataset '{sname}' thiếu sha256.")
                    continue
                if verify_files_root is not None:
                    rel_path = str(fp.get("path") or "")
                    target = (verify_files_root / rel_path).resolve()
                    if not target.exists() or not target.is_file():
                        errors.append(f"Không tìm thấy tệp dataset '{rel_path}' để đối chiếu.")
                        continue
                    actual_sha = sha256_file_stream(target)
                    if actual_sha != str(fp["sha256"]):
                        errors.append(
                            f"Dataset '{sname}' ({rel_path}) đã thay đổi so với bản khóa SHA-256."
                        )

    return len(errors) == 0, errors


def create_reproducibility_lock(
    *,
    repo_root: Path = Path("."),
    eval_report_path: Path = Path("docs/eval_8pdf_5metrics_report.json"),
    adversarial_report_path: Path = Path("docs/adversarial_eval_report.json"),
    reconciliation_report_path: Path = Path("docs/dmn_reconciliation_report.json"),
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    dataset_paths: Mapping[str, Path] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Create a locked provenance record binding live 5-metric report, adversarial suite, and corpus."""
    root = repo_root.resolve()
    eval_file = (root / eval_report_path) if not eval_report_path.is_absolute() else eval_report_path
    adv_file = (
        (root / adversarial_report_path)
        if not adversarial_report_path.is_absolute()
        else adversarial_report_path
    )
    rec_file = (
        (root / reconciliation_report_path)
        if not reconciliation_report_path.is_absolute()
        else reconciliation_report_path
    )
    man_file = (root / manifest_path) if not manifest_path.is_absolute() else manifest_path

    eval_data = json.loads(eval_file.read_text(encoding="utf-8"))
    eval_cfg = eval_data.get("config", {})
    eval_git = eval_data.get("git", {})
    eval_corpus = eval_data.get("corpus", {})

    resolved_datasets = (
        {k: (root / v if not v.is_absolute() else v) for k, v in dataset_paths.items()}
        if dataset_paths is not None
        else {
            "eval_45": root / "data/eval_questions.json",
            "holdout_25": root / "data/eval_holdout_25.json",
            "holdout_fresh_24": root / "data/eval_holdout_fresh.json",
            "adversarial_56": root / "data/eval_adversarial.json",
        }
    )

    live_git = collect_git_metadata(root)
    eval_git_full = {
        "commit": eval_git.get("commit", "unknown"),
        "short_commit": eval_git.get("short_commit", "unknown"),
        "branch": eval_git.get("branch", "unknown"),
        "tag": eval_git.get("tag"),
        "describe": eval_git.get("describe") or eval_git.get("short_commit", "unknown"),
    }
    corpus_meta = collect_corpus_metadata(man_file)
    if eval_corpus.get("corpus_signature"):
        corpus_meta["eval_report_corpus_signature"] = eval_corpus.get("corpus_signature")

    run_meta = build_run_metadata(
        run_prefix="eval8pdf",
        timestamp_utc=str(eval_data.get("generated_at_utc") or datetime.now(timezone.utc).isoformat()),
        git_meta=eval_git_full,
        corpus_meta=corpus_meta,
        provider=str(eval_cfg.get("provider", "gemini")),
        llm_model=eval_cfg.get("llm_model"),
        embedding_model=str(eval_cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL)),
        reranker_model=str(eval_cfg.get("reranker_model", DEFAULT_RERANKER_MODEL)),
        threshold_min_rerank_score=float(eval_cfg.get("threshold_min_rerank_score", 0.50)),
        cache_disabled=bool(eval_cfg.get("cache_disabled", True)),
        dataset_paths=resolved_datasets,
        repo_root=root,
    )

    artifacts: dict[str, dict[str, Any]] = {}
    for label, fpath in (
        ("eval_8pdf_5metrics_report", eval_file),
        ("adversarial_eval_report", adv_file),
        ("dmn_reconciliation_report", rec_file),
    ):
        if fpath.exists():
            try:
                rel = fpath.resolve().relative_to(root).as_posix()
            except ValueError:
                rel = str(fpath)
            artifacts[label] = {
                "path": rel,
                "sha256": sha256_file_stream(fpath),
                "size_bytes": int(fpath.stat().st_size),
            }

    lock_payload = {
        **run_meta,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "lock_git": live_git,
        "artifacts": artifacts,
    }
    if output_path is not None:
        out = (root / output_path) if not output_path.is_absolute() else output_path
        atomic_write_json(out, lock_payload)
    return lock_payload
