"""Deployment readiness checks: directory permissions, .gitignore hygiene, and secret scanning.

Designed for CI, pre-deploy checks, and container startup verification:
- Validates read/write/traverse permissions on operational directories (``data/``,
  ``data/qdrant_db/``, ``logs/``, backup directory) without polluting production stores.
- Checks sensitive runtime files (e.g. ``.env``, ``data/ingest_manifest.json``) for
  excessively permissive world-readable modes.
- Scans git-tracked files or deployment bundles for accidentally included ``.env`` files,
  private keys, or hardcoded API tokens — **never** printing secret values in output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_REQUIRED_GITIGNORE_PATTERNS: tuple[str, ...] = (
    ".env",
    "data/llm_cache/",
    "logs/",
    "backups/",
)

_FORBIDDEN_DEPLOY_FILENAMES = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.staging",
        ".env.development",
        "id_rsa",
        "id_ed25519",
    }
)
_FORBIDDEN_DEPLOY_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx"})

_SKIP_SCAN_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "backups",
        "logs",
    }
)
_SKIP_SCAN_REL_PREFIXES = (
    "data/qdrant_db/",
    "data/raw/",
    "data/processed/",
    "data/llm_cache/",
)
_BINARY_SUFFIXES = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".sqlite", ".db", ".bin", ".pt", ".safetensors", ".woff2"}
)

# High-precision secret signatures (matched value is NEVER printed or stored in reports)
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9\-_]{24,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{36}\b")),
    ("aws_access_key_id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
)
_ENV_ASSIGNMENT_SECRET_RE = re.compile(
    r"(?m)^\s*(?:export\s+)?(GEMINI_API_KEY|OPENAI_API_KEY|RAG_API_KEY|QDRANT_API_KEY|RAG_METRICS_TOKEN)\s*=\s*['\"]?([^\s'\"#]{12,})['\"]?"
)
_SAFE_ASSIGNMENT_PLACEHOLDERS = frozenset(
    {
        "your_gemini_api_key_here",
        "your_openai_api_key_here",
        "your_api_key_here",
        "changeme",
        "replace_me",
        "test-api-key",
    }
)


@dataclass(slots=True)
class DirectoryPermissionCheck:
    name: str
    path: str
    exists: bool
    readable: bool
    writable: bool
    ok: bool
    detail: str = ""


@dataclass(slots=True)
class SecretFinding:
    file_path: str
    line: int | None
    rule: str
    detail: str


@dataclass(slots=True)
class DeployCheckReport:
    passed: bool
    checked_at_utc: str
    repo_root: str
    permissions_ok: bool
    gitignore_ok: bool
    secrets_ok: bool
    directory_checks: list[DirectoryPermissionCheck] = field(default_factory=list)
    permission_warnings: list[str] = field(default_factory=list)
    missing_gitignore_entries: list[str] = field(default_factory=list)
    secret_findings: list[SecretFinding] = field(default_factory=list)
    files_scanned: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checked_at_utc": self.checked_at_utc,
            "repo_root": self.repo_root,
            "checks": {
                "permissions_ok": self.permissions_ok,
                "gitignore_ok": self.gitignore_ok,
                "secrets_ok": self.secrets_ok,
            },
            "files_scanned": self.files_scanned,
            "directory_checks": [
                {
                    "name": d.name,
                    "path": d.path,
                    "exists": d.exists,
                    "readable": d.readable,
                    "writable": d.writable,
                    "ok": d.ok,
                    "detail": d.detail,
                }
                for d in self.directory_checks
            ],
            "permission_warnings": self.permission_warnings,
            "missing_gitignore_entries": self.missing_gitignore_entries,
            "secret_findings": [
                {
                    "file_path": f.file_path,
                    "line": f.line,
                    "rule": f.rule,
                    "detail": f.detail,
                }
                for f in self.secret_findings
            ],
        }


def _nearest_existing_parent(path: Path) -> Path:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def check_directory_permissions(
    directories: Mapping[str, Path],
    *,
    sensitive_files: Sequence[Path] = (),
    require_existing: Sequence[str] = (),
) -> tuple[bool, list[DirectoryPermissionCheck], list[str]]:
    """Verify read/write/traverse permissions on runtime directories and inspect sensitive file modes."""
    required_set = set(require_existing)
    checks: list[DirectoryPermissionCheck] = []
    warnings: list[str] = []
    all_ok = True

    for name, raw_path in directories.items():
        path = Path(raw_path)
        exists = path.exists()
        if exists:
            if not path.is_dir():
                all_ok = False
                checks.append(
                    DirectoryPermissionCheck(
                        name=name,
                        path=str(path),
                        exists=True,
                        readable=False,
                        writable=False,
                        ok=False,
                        detail="Đường dẫn tồn tại nhưng không phải thư mục.",
                    )
                )
                continue
            readable = os.access(path, os.R_OK | os.X_OK)
            writable = os.access(path, os.W_OK | os.X_OK)
            ok = readable and writable
            detail = "ok" if ok else "Thiếu quyền đọc/ghi trên thư mục."
        else:
            if name in required_set:
                readable = False
                writable = False
                ok = False
                detail = "Thư mục bắt buộc chưa tồn tại."
            else:
                ancestor = _nearest_existing_parent(path)
                readable = os.access(ancestor, os.R_OK | os.X_OK)
                writable = os.access(ancestor, os.W_OK | os.X_OK)
                ok = readable and writable
                detail = (
                    f"Chưa tạo nhưng thư mục cha '{ancestor}' có quyền ghi."
                    if ok
                    else f"Chưa tạo và thư mục cha '{ancestor}' không có quyền ghi."
                )

        if not ok:
            all_ok = False
        checks.append(
            DirectoryPermissionCheck(
                name=name,
                path=str(path),
                exists=exists,
                readable=readable,
                writable=writable,
                ok=ok,
                detail=detail,
            )
        )

    for sfile in sensitive_files:
        p = Path(sfile)
        if not p.exists() or not p.is_file():
            continue
        try:
            mode = stat.S_IMODE(p.stat().st_mode)
            if mode & stat.S_IROTH:
                warnings.append(
                    f"Tệp nhạy cảm '{p}' đang có quyền world-readable ({oct(mode)}); "
                    "khuyến nghị chmod 600."
                )
        except OSError:
            pass

    return all_ok, checks, warnings


def check_gitignore_hygiene(
    repo_root: Path,
    required_patterns: Sequence[str] = DEFAULT_REQUIRED_GITIGNORE_PATTERNS,
) -> tuple[bool, list[str]]:
    """Ensure ``.gitignore`` explicitly excludes secret files, logs, caches, and backups."""
    gi_path = repo_root / ".gitignore"
    if not gi_path.exists():
        return False, list(required_patterns)
    lines = {
        line.strip()
        for line in gi_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing = [pat for pat in required_patterns if pat not in lines]
    return len(missing) == 0, missing


def _discover_candidate_files(repo_root: Path, *, use_git: bool = True) -> list[Path]:
    if use_git and (repo_root / ".git").exists():
        try:
            raw = subprocess.check_output(
                ["git", "ls-files", "-z"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            paths: list[Path] = []
            for entry in raw.split(b"\x00"):
                if not entry:
                    continue
                rel = entry.decode("utf-8", errors="ignore")
                full = repo_root / rel
                if full.is_file():
                    paths.append(full)
            return sorted(paths)
        except Exception:  # noqa: BLE001
            pass

    discovered: list[Path] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_SCAN_DIRS)
        for fname in sorted(files):
            discovered.append(Path(root) / fname)
    return discovered


def scan_secrets_and_env(
    repo_root: Path,
    *,
    files_to_scan: Sequence[Path] | None = None,
    use_git: bool = True,
) -> tuple[bool, list[SecretFinding], int]:
    """Scan tracked or bundle files for exposed ``.env`` files, private keys, or API tokens.

    Never echoes matched secret values in findings or logs (obeys B3).
    """
    candidates = (
        list(files_to_scan)
        if files_to_scan is not None
        else _discover_candidate_files(repo_root, use_git=use_git)
    )
    findings: list[SecretFinding] = []
    scanned = 0

    for full_path in candidates:
        try:
            rel_str = full_path.relative_to(repo_root).as_posix()
        except ValueError:
            rel_str = full_path.name

        if any(rel_str.startswith(pref) for pref in _SKIP_SCAN_REL_PREFIXES):
            continue

        fname = full_path.name
        fname_low = fname.lower()
        # 1. Forbidden secret/env filenames (explicitly allowing .env.example / .env.sample)
        if fname_low in _FORBIDDEN_DEPLOY_FILENAMES or (
            fname_low.startswith(".env.") and fname_low not in {".env.example", ".env.sample"}
        ):
            findings.append(
                SecretFinding(
                    file_path=rel_str,
                    line=None,
                    rule="forbidden_env_file",
                    detail="Phát hiện tệp biến môi trường (.env) trong repo/deploy bundle.",
                )
            )
            continue
        if full_path.suffix.lower() in _FORBIDDEN_DEPLOY_SUFFIXES:
            findings.append(
                SecretFinding(
                    file_path=rel_str,
                    line=None,
                    rule="forbidden_key_file",
                    detail="Phát hiện tệp khóa/chứng chỉ riêng tư trong repo/deploy bundle.",
                )
            )
            continue

        if full_path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        try:
            if full_path.stat().st_size > 2 * 1024 * 1024:
                continue
            raw_bytes = full_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:4096]:
            continue

        text = raw_bytes.decode("utf-8", errors="ignore")
        scanned += 1
        lines = text.splitlines()

        for line_no, line_text in enumerate(lines, start=1):
            for rule_name, pattern in _SECRET_RULES:
                if pattern.search(line_text):
                    findings.append(
                        SecretFinding(
                            file_path=rel_str,
                            line=line_no,
                            rule=rule_name,
                            detail=f"Phát hiện mẫu bí mật '{rule_name}' (giá trị đã ẩn ***REDACTED***).",
                        )
                    )

            # Check hardcoded env secret assignments outside tests & .env.example
            if fname_low not in {".env.example", ".env.sample"} and not rel_str.startswith("tests/"):
                m_env = _ENV_ASSIGNMENT_SECRET_RE.match(line_text)
                if m_env:
                    var_name = m_env.group(1)
                    val_candidate = m_env.group(2).strip()
                    if (
                        not val_candidate.startswith("$")
                        and val_candidate.lower() not in _SAFE_ASSIGNMENT_PLACEHOLDERS
                        and "example" not in val_candidate.lower()
                        and "placeholder" not in val_candidate.lower()
                    ):
                        findings.append(
                            SecretFinding(
                                file_path=rel_str,
                                line=line_no,
                                rule="hardcoded_secret_assignment",
                                detail=(
                                    f"Phát hiện gán giá trị trực tiếp cho '{var_name}' "
                                    "(giá trị đã ẩn ***REDACTED***)."
                                ),
                            )
                        )

    return len(findings) == 0, findings, scanned


def run_deploy_check(
    *,
    repo_root: Path = Path("."),
    directories: Mapping[str, Path] | None = None,
    backup_dir: Path | None = None,
    use_git: bool = True,
) -> DeployCheckReport:
    """Run all deployment safety checks (permissions, .gitignore, secret scan)."""
    root = repo_root.resolve()
    dirs_to_check: Mapping[str, Path] = (
        directories
        if directories is not None
        else {
            "data": root / "data",
            "qdrant_db": root / "data" / "qdrant_db",
            "logs": root / "logs",
            "backups": backup_dir if backup_dir is not None else (root / "backups"),
        }
    )
    sensitive = [root / ".env", root / "data" / "ingest_manifest.json"]
    perm_ok, dir_checks, perm_warnings = check_directory_permissions(
        dirs_to_check,
        sensitive_files=sensitive,
        require_existing=("data",),
    )
    gi_ok, missing_gi = check_gitignore_hygiene(root)
    sec_ok, findings, scanned = scan_secrets_and_env(root, use_git=use_git)

    return DeployCheckReport(
        passed=(perm_ok and gi_ok and sec_ok),
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        repo_root=str(root),
        permissions_ok=perm_ok,
        gitignore_ok=gi_ok,
        secrets_ok=sec_ok,
        directory_checks=dir_checks,
        permission_warnings=perm_warnings,
        missing_gitignore_entries=missing_gi,
        secret_findings=findings,
        files_scanned=scanned,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm tra quyền thư mục vận hành, .gitignore và rà soát bí mật trước deploy."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--no-git", action="store_true", help="Quét trực tiếp thư mục deploy thay vì git ls-files.")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = run_deploy_check(
        repo_root=args.repo_root,
        backup_dir=args.backup_dir,
        use_git=not args.no_git,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"\n=== DEPLOY SAFETY CHECK ({status}) ===")
        print(
            f"permissions_ok={report.permissions_ok} | gitignore_ok={report.gitignore_ok} | "
            f"secrets_ok={report.secrets_ok} | files_scanned={report.files_scanned}"
        )
        for d in report.directory_checks:
            print(f"  - [{ 'OK' if d.ok else 'FAIL' }] {d.name:10s}: {d.path} ({d.detail})")
        if report.permission_warnings:
            print("WARNINGS:")
            for w in report.permission_warnings:
                print(f"  ! {w}")
        if report.missing_gitignore_entries:
            print(f"MISSING .gitignore entries: {report.missing_gitignore_entries}")
        if report.secret_findings:
            print(f"SECRET FINDINGS ({len(report.secret_findings)}):")
            for f in report.secret_findings:
                loc = f"{f.file_path}:{f.line}" if f.line else f.file_path
                print(f"  x [{f.rule}] {loc} — {f.detail}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
