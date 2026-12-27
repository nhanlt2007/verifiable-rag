"""Atomic backup, integrity verification, and rollback-safe restore for Qdrant & ingest manifest.

Creates self-contained, checksummed snapshots containing:
- ``qdrant_db/`` (embedded local Qdrant index)
- ``ingest_manifest.json`` (incremental ingestion manifest & ``corpus_signature``)
- optional ``chunks.json`` (processed chunks mirror)
- ``backup_manifest.json`` (schema v1, per-file SHA-256 & byte sizes, corpus signature)

Guarantees:
- Never mutates the source ``data/qdrant_db/`` or ``data/ingest_manifest.json`` during backup.
- Refuses to restore any snapshot that fails SHA-256 or structural verification
  (``BackupIntegrityError``) before touching destination paths.
- Uses staging directories/files + atomic swaps with automatic rollback on mid-restore failure.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ingestion.incremental_ingest import (
    DEFAULT_MANIFEST_PATH,
    acquire_ingest_lock,
    atomic_write_json,
    load_manifest,
    sha256_file_stream,
)
from src.ingestion.parse_pdf import DEFAULT_OUTPUT_PATH
from src.retrieval.hybrid_search import DEFAULT_COLLECTION_NAME, DEFAULT_DB_PATH, _open_qdrant

BACKUP_SCHEMA_VERSION = 1
BACKUP_MANIFEST_FILENAME = "backup_manifest.json"
DEFAULT_BACKUP_ROOT = Path("backups")


class BackupIntegrityError(RuntimeError):
    """Raised when a backup snapshot fails checksum, structure, or signature verification."""


@dataclass(slots=True)
class BackupSummary:
    backup_dir: Path
    corpus_signature: str | None
    file_count: int
    total_bytes: int
    includes_chunks: bool
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "backup_dir": str(self.backup_dir),
            "corpus_signature": self.corpus_signature,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "includes_chunks": self.includes_chunks,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(slots=True)
class BackupVerificationResult:
    ok: bool
    backup_dir: Path
    corpus_signature: str | None = None
    verified_files: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backup_dir": str(self.backup_dir),
            "corpus_signature": self.corpus_signature,
            "verified_files": self.verified_files,
            "errors": self.errors,
        }


@dataclass(slots=True)
class RestoreSummary:
    backup_dir: Path
    db_path: Path
    manifest_path: Path
    chunks_path: Path | None
    corpus_signature: str | None
    restored_files: int
    verified_qdrant_points: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backup_dir": str(self.backup_dir),
            "db_path": str(self.db_path),
            "manifest_path": str(self.manifest_path),
            "chunks_path": str(self.chunks_path) if self.chunks_path else None,
            "corpus_signature": self.corpus_signature,
            "restored_files": self.restored_files,
            "verified_qdrant_points": self.verified_qdrant_points,
        }


def _collect_relative_files(base_dir: Path, *, ignore_names: set[str] | None = None) -> list[Path]:
    ignored = ignore_names or set()
    files: list[Path] = []
    for root, dirs, filenames in os.walk(base_dir):
        dirs.sort()
        for fname in sorted(filenames):
            if fname in ignored or fname.endswith(".lock"):
                continue
            files.append(Path(root) / fname)
    return files


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.restore_{os.getpid()}.tmp"
    try:
        shutil.copy2(src, tmp)
        with tmp.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def create_backup(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    output_dir: Path | str = DEFAULT_BACKUP_ROOT,
    chunks_path: Path | str | None = DEFAULT_OUTPUT_PATH,
    include_chunks: bool = True,
    snapshot_name: str | None = None,
    use_lock: bool = True,
) -> BackupSummary:
    """Create an atomic, SHA-256 checksummed snapshot of Qdrant storage & ingest manifest."""
    src_db = Path(db_path)
    src_manifest = Path(manifest_path)
    src_chunks = Path(chunks_path) if (include_chunks and chunks_path is not None) else None
    out_root = Path(output_dir)

    if not src_db.exists() or not src_db.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục Qdrant '{src_db}' để backup.")
    if not src_manifest.exists() or not src_manifest.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest '{src_manifest}' để backup.")

    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = src_manifest.parent / f"{src_manifest.name}.lock"

    def _run_copy() -> BackupSummary:
        manifest_data = load_manifest(src_manifest)
        corpus_sig = manifest_data.get("corpus_signature")
        short_sig = str(corpus_sig)[:12] if corpus_sig else "nosig"
        ts_utc = datetime.now(timezone.utc)
        final_name = snapshot_name or f"backup_{ts_utc.strftime('%Y%m%dT%H%M%SZ')}_{short_sig}"
        final_dir = out_root / final_name
        if final_dir.exists():
            raise FileExistsError(f"Thư mục backup '{final_dir}' đã tồn tại.")

        staging_dir = out_root / f".staging_{final_name}_{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        try:
            staging_dir.mkdir(parents=True, mode=0o700)
            shutil.copytree(
                src_db,
                staging_dir / "qdrant_db",
                ignore=shutil.ignore_patterns("*.lock", ".lock"),
            )
            shutil.copy2(src_manifest, staging_dir / "ingest_manifest.json")
            copied_chunks = False
            if src_chunks is not None and src_chunks.exists() and src_chunks.is_file():
                shutil.copy2(src_chunks, staging_dir / "chunks.json")
                copied_chunks = True

            entries: list[dict[str, Any]] = []
            total_bytes = 0
            for fpath in _collect_relative_files(
                staging_dir, ignore_names={BACKUP_MANIFEST_FILENAME}
            ):
                rel = fpath.relative_to(staging_dir).as_posix()
                size = int(fpath.stat().st_size)
                digest = sha256_file_stream(fpath)
                entries.append({"rel_path": rel, "size": size, "sha256": digest})
                total_bytes += size

            created_iso = ts_utc.isoformat()
            backup_manifest = {
                "schema_version": BACKUP_SCHEMA_VERSION,
                "created_at_utc": created_iso,
                "corpus_signature": corpus_sig,
                "includes_chunks": copied_chunks,
                "file_count": len(entries),
                "total_bytes": total_bytes,
                "files": entries,
            }
            manifest_out = staging_dir / BACKUP_MANIFEST_FILENAME
            atomic_write_json(manifest_out, backup_manifest)
            try:
                os.chmod(manifest_out, 0o600)
                os.chmod(staging_dir / "ingest_manifest.json", 0o600)
            except OSError:
                pass

            os.replace(staging_dir, final_dir)
            return BackupSummary(
                backup_dir=final_dir,
                corpus_signature=corpus_sig,
                file_count=len(entries),
                total_bytes=total_bytes,
                includes_chunks=copied_chunks,
                created_at_utc=created_iso,
            )
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    if use_lock:
        with acquire_ingest_lock(lock_path):
            return _run_copy()
    return _run_copy()


def verify_backup(backup_dir: Path | str) -> BackupVerificationResult:
    """Verify backup manifest schema, exact SHA-256 checksums, sizes, and corpus signature."""
    root = Path(backup_dir)
    result = BackupVerificationResult(ok=False, backup_dir=root)

    if not root.exists() or not root.is_dir():
        result.errors.append(f"Thư mục backup '{root}' không tồn tại.")
        return result

    bm_path = root / BACKUP_MANIFEST_FILENAME
    if not bm_path.exists():
        result.errors.append(f"Thiếu '{BACKUP_MANIFEST_FILENAME}' trong '{root}'.")
        return result

    try:
        bm = json.loads(bm_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result.errors.append(f"Không thể đọc '{BACKUP_MANIFEST_FILENAME}': {exc}")
        return result

    if not isinstance(bm, dict) or bm.get("schema_version") != BACKUP_SCHEMA_VERSION:
        result.errors.append(f"schema_version không hợp lệ: {bm.get('schema_version')!r}")
        return result

    files_spec = bm.get("files")
    if not isinstance(files_spec, list) or not files_spec:
        result.errors.append("Danh sách 'files' trong backup_manifest.json rỗng hoặc không hợp lệ.")
        return result

    result.corpus_signature = bm.get("corpus_signature")
    expected_rels: set[str] = set()
    verified_count = 0
    resolved_root = root.resolve()

    for item in files_spec:
        if not isinstance(item, dict) or "rel_path" not in item or "sha256" not in item:
            result.errors.append("Bản ghi file trong backup_manifest.json thiếu trường bắt buộc.")
            continue
        rel = str(item["rel_path"])
        if rel.startswith("/") or ".." in Path(rel).parts:
            result.errors.append(f"Đường dẫn không an toàn trong backup_manifest.json: '{rel}'.")
            continue
        expected_rels.add(rel)
        target = (root / rel).resolve()
        if resolved_root not in target.parents:
            result.errors.append(f"Đường dẫn thoát khỏi thư mục backup: '{rel}'.")
            continue
        if not target.exists() or not target.is_file():
            result.errors.append(f"Thiếu tệp trong bản backup: '{rel}'.")
            continue
        actual_size = int(target.stat().st_size)
        expected_size = int(item.get("size", -1))
        if actual_size != expected_size:
            result.errors.append(
                f"Sai kích thước tệp '{rel}': actual={actual_size} != expected={expected_size}."
            )
            continue
        actual_sha = sha256_file_stream(target)
        if actual_sha != str(item["sha256"]):
            result.errors.append(f"Sai checksum SHA-256 tệp '{rel}'.")
            continue
        verified_count += 1

    # Check for required core entries & unexpected untracked files inside snapshot
    if "ingest_manifest.json" not in expected_rels:
        result.errors.append("Backup thiếu 'ingest_manifest.json'.")
    if not any(r.startswith("qdrant_db/") for r in expected_rels):
        result.errors.append("Backup thiếu dữ liệu 'qdrant_db/'.")

    actual_rels = {
        p.relative_to(root).as_posix()
        for p in _collect_relative_files(root, ignore_names={BACKUP_MANIFEST_FILENAME})
    }
    extra_files = sorted(actual_rels - expected_rels)
    if extra_files:
        result.errors.append(f"Phát hiện tệp lạ ngoài backup_manifest.json: {extra_files[:5]}")

    # Cross-check corpus_signature inside ingest_manifest.json
    im_path = root / "ingest_manifest.json"
    if im_path.exists():
        try:
            im_data = load_manifest(im_path)
            if im_data.get("corpus_signature") != result.corpus_signature:
                result.errors.append("corpus_signature giữa backup_manifest và ingest_manifest lệch nhau.")
        except Exception as exc:  # noqa: BLE001
            result.errors.append(f"ingest_manifest.json trong backup không hợp lệ: {exc}")

    result.verified_files = verified_count
    result.ok = len(result.errors) == 0
    return result


def restore_backup(
    *,
    backup_dir: Path | str,
    db_path: Path | str,
    manifest_path: Path | str,
    chunks_path: Path | str | None = None,
    verify_qdrant_collection: str | None = DEFAULT_COLLECTION_NAME,
    use_lock: bool = True,
) -> RestoreSummary:
    """Verify snapshot integrity, then restore Qdrant + manifest atomically with rollback."""
    src_root = Path(backup_dir)
    dst_db = Path(db_path)
    dst_manifest = Path(manifest_path)
    dst_chunks = Path(chunks_path) if chunks_path is not None else None

    verification = verify_backup(src_root)
    if not verification.ok:
        raise BackupIntegrityError(
            f"Từ chối khôi phục từ '{src_root}' vì kiểm tra toàn vẹn thất bại: "
            + "; ".join(verification.errors)
        )

    bm = json.loads((src_root / BACKUP_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    lock_path = dst_manifest.parent / f"{dst_manifest.name}.lock"

    def _run_restore() -> RestoreSummary:
        dst_db.parent.mkdir(parents=True, exist_ok=True)
        dst_manifest.parent.mkdir(parents=True, exist_ok=True)

        pid = os.getpid()
        staged_db = dst_db.parent / f".{dst_db.name}.restore_stage_{pid}"
        prev_db = dst_db.parent / f".{dst_db.name}.pre_restore_{pid}"
        if staged_db.exists():
            shutil.rmtree(staged_db)
        if prev_db.exists():
            shutil.rmtree(prev_db)

        swapped_db = False
        try:
            shutil.copytree(src_root / "qdrant_db", staged_db)
            if dst_db.exists():
                os.replace(dst_db, prev_db)
            os.replace(staged_db, dst_db)
            swapped_db = True

            _copy_file_atomic(src_root / "ingest_manifest.json", dst_manifest)

            src_chunks_file = src_root / "chunks.json"
            if dst_chunks is not None and src_chunks_file.exists():
                _copy_file_atomic(src_chunks_file, dst_chunks)

            # Post-restore SHA-256 verification on destination files
            restored_count = 0
            for item in bm["files"]:
                rel = str(item["rel_path"])
                expected_sha = str(item["sha256"])
                if rel == "ingest_manifest.json":
                    dest_file = dst_manifest
                elif rel == "chunks.json":
                    if dst_chunks is None:
                        continue
                    dest_file = dst_chunks
                elif rel.startswith("qdrant_db/"):
                    dest_file = dst_db / rel[len("qdrant_db/") :]
                else:
                    continue
                if not dest_file.exists() or sha256_file_stream(dest_file) != expected_sha:
                    raise BackupIntegrityError(
                        f"Kiểm chứng hậu khôi phục thất bại cho tệp '{dest_file}'."
                    )
                restored_count += 1

            verified_points: int | None = None
            if verify_qdrant_collection:
                with _open_qdrant(dst_db, qdrant_url="") as client:
                    if not client.collection_exists(verify_qdrant_collection):
                        raise BackupIntegrityError(
                            f"Collection '{verify_qdrant_collection}' không tồn tại sau khi khôi phục."
                        )
                    verified_points = int(
                        client.count(collection_name=verify_qdrant_collection, exact=True).count
                    )

            if prev_db.exists():
                shutil.rmtree(prev_db, ignore_errors=True)

            return RestoreSummary(
                backup_dir=src_root,
                db_path=dst_db,
                manifest_path=dst_manifest,
                chunks_path=dst_chunks if (dst_chunks and src_chunks_file.exists()) else None,
                corpus_signature=verification.corpus_signature,
                restored_files=restored_count,
                verified_qdrant_points=verified_points,
            )
        except Exception:
            # Roll back Qdrant directory if we already swapped it
            if swapped_db and prev_db.exists():
                shutil.rmtree(dst_db, ignore_errors=True)
                try:
                    os.replace(prev_db, dst_db)
                except OSError:
                    pass
            if staged_db.exists():
                shutil.rmtree(staged_db, ignore_errors=True)
            raise

    if use_lock:
        with acquire_ingest_lock(lock_path):
            return _run_restore()
    return _run_restore()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backup, kiểm chứng checksum và khôi phục an toàn chỉ mục Qdrant & manifest."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bkp = sub.add_parser("backup", help="Tạo bản snapshot mới có SHA-256 manifest.")
    p_bkp.add_argument("--db-path", type=Path, default=Path(DEFAULT_DB_PATH))
    p_bkp.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    p_bkp.add_argument("--chunks-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    p_bkp.add_argument("--no-chunks", action="store_true")
    p_bkp.add_argument("--output-dir", type=Path, default=DEFAULT_BACKUP_ROOT)
    p_bkp.add_argument("--name", default=None)

    p_ver = sub.add_parser("verify", help="Kiểm chứng toàn vẹn SHA-256 của bản backup.")
    p_ver.add_argument("--backup-dir", type=Path, required=True)

    p_res = sub.add_parser("restore", help="Khôi phục nguyên tử từ bản backup đã kiểm chứng.")
    p_res.add_argument("--backup-dir", type=Path, required=True)
    p_res.add_argument("--db-path", type=Path, required=True)
    p_res.add_argument("--manifest-path", type=Path, required=True)
    p_res.add_argument("--chunks-path", type=Path, default=None)
    p_res.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    p_res.add_argument("--skip-qdrant-check", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            summary = create_backup(
                db_path=args.db_path,
                manifest_path=args.manifest_path,
                output_dir=args.output_dir,
                chunks_path=args.chunks_path,
                include_chunks=not args.no_chunks,
                snapshot_name=args.name,
            )
            print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "verify":
            res = verify_backup(args.backup_dir)
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
            return 0 if res.ok else 1

        if args.command == "restore":
            res = restore_backup(
                backup_dir=args.backup_dir,
                db_path=args.db_path,
                manifest_path=args.manifest_path,
                chunks_path=args.chunks_path,
                verify_qdrant_collection=None if args.skip_qdrant_check else args.collection,
            )
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
            return 0
    except (BackupIntegrityError, FileNotFoundError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
