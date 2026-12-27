"""Manifest-based incremental PDF ingestion pipeline for Verifiable RAG.

Tracks per-file SHA-256 content hashes (streamed), file sizes, parser version
(constant + hash of ``parse_pdf.py``), ``config/entities.yaml`` hash, embedding
model, chunking parameters, generated ``chunk_id`` lists, and status in an
atomically-written JSON manifest (default: ``data/ingest_manifest.json``).

Key guarantees:
- Atomic manifest & ``chunks.json`` updates (temp file + fsync + ``os.replace``).
- Process-safe file locking (``fcntl.flock``) preventing concurrent ingestion races.
- Classifies documents into ``added``, ``updated``, ``skipped``, and ``deleted``.
- ``updated`` files delete old Qdrant chunks strictly by ``source_file`` filter
  before upserting new chunks, preserving exact ``chunk_id``, point ID, and payload
  schema used by ``src/retrieval/hybrid_search.py``.
- Changing ``embed_model``, chunk parameters (``chunk_size``/``chunk_overlap``),
  or ``parser_version`` forces affected files to re-ingest automatically.
- Consecutive no-op runs skip all files and perform zero Qdrant mutations.
- Computes deterministic ``corpus_signature`` stored in the manifest and exposed
  on ``GET /health``.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.ingestion.metadata_resolver import (
    compute_file_metadata_hashes,
    resolve_document_metadata_and_period,
)
from src.ingestion.ocr_postprocess import (
    OCRPageFn,
    OCRPostprocessStats,
    postprocess_scanned_pages,
)
from src.ingestion.parse_pdf import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_RAW_DIR,
    PARSER_VERSION,
    ChunkRecord,
    build_converter,
    chunk_markdown,
    discover_pdf_files,
    extract_document_metadata,
    parse_single_pdf,
)
from src.retrieval.entity_registry import DEFAULT_ENTITIES_CONFIG_PATH, EntityRegistry
from src.retrieval.hybrid_search import (
    _BM25_CACHE,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    DEFAULT_EMBEDDING_MODEL,
    _chunk_point_id,
    _get_embedding_model,
    _load_index_meta,
    _open_qdrant,
    _save_index_meta,
    _uses_e5_prefixes,
    get_qdrant_server_config,
)
from src.retrieval.page_merger import _chunk_sort_key
from src.retrieval.scope_parser import (
    ChunkPayload,
    detect_entity_tags,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

logger = logging.getLogger("verifiable_rag.ingestion.incremental")

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_MANIFEST_PATH = Path(
    os.getenv("RAG_INGEST_MANIFEST_PATH", "data/ingest_manifest.json")
)
DEFAULT_MIN_CHUNKS_PER_PAGE_SCAN = 2.0
DEFAULT_SCAN_WEAK_TEXT_CHARS_PER_PAGE = 80.0
HASH_STREAM_CHUNK_BYTES = 65536
_PARSE_PDF_SOURCE_PATH = Path(__file__).resolve().parent / "parse_pdf.py"


@dataclass(frozen=True, slots=True)
class PdfTextLayerInfo:
    """Native PDF text-layer probe used to classify scanned (weak text layer) documents."""

    page_count: int
    avg_native_chars_per_page: float
    is_weak_text_layer: bool


ParserFn = Callable[[Path], list[tuple[int, str]]]
EmbedderFn = Callable[[Sequence[str]], list[list[float]]]
PdfInspectorFn = Callable[[Path], PdfTextLayerInfo]
OCRHealthCheckFn = Callable[[], tuple[bool, str]]


class IngestionLockError(RuntimeError):
    """Raised when another incremental ingestion process already holds the file lock."""


class OCRIngestionError(RuntimeError):
    """Raised when OCR engine is unavailable or a scanned PDF yields abnormally low chunks/page."""


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    """Stream-hashed metadata snapshot of a PDF file on disk."""

    source_file: str
    path: Path
    sha256: str
    size: int


@dataclass(slots=True)
class IngestPlan:
    """Classified incremental ingestion plan before any mutations occur."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    snapshots: dict[str, FileSnapshot] = field(default_factory=dict)
    parser_version: str = ""
    entities_hash: str = ""
    embed_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_params: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class IngestSummary:
    """Final execution summary for an incremental ingestion run."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    adopted: list[str] = field(default_factory=list)
    unpruned_deleted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    total_chunks: int = 0
    corpus_signature: str = ""
    dry_run: bool = False
    qdrant_mutated: bool = False
    manifest_updated: bool = False


def resolve_manifest_path(manifest_path: str | Path | None = None) -> Path:
    """Resolve manifest path from explicit arg or ``RAG_INGEST_MANIFEST_PATH`` env var."""
    if manifest_path is not None:
        return Path(manifest_path)
    raw = (os.getenv("RAG_INGEST_MANIFEST_PATH") or "").strip()
    return Path(raw) if raw else Path("data/ingest_manifest.json")


def _resolve_min_chunks_per_page_scan(explicit: float | None = None) -> float:
    if explicit is not None:
        return max(0.0, float(explicit))
    raw = (os.getenv("RAG_MIN_CHUNKS_PER_PAGE_SCAN") or "").strip()
    if not raw:
        return DEFAULT_MIN_CHUNKS_PER_PAGE_SCAN
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_MIN_CHUNKS_PER_PAGE_SCAN


def _resolve_weak_text_chars_threshold(explicit: float | None = None) -> float:
    if explicit is not None:
        return max(0.0, float(explicit))
    raw = (os.getenv("RAG_SCAN_WEAK_TEXT_CHARS_PER_PAGE") or "").strip()
    if not raw:
        return DEFAULT_SCAN_WEAK_TEXT_CHARS_PER_PAGE
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_SCAN_WEAK_TEXT_CHARS_PER_PAGE


def inspect_pdf_text_layer(
    pdf_path: Path,
    *,
    weak_text_chars_threshold: float | None = None,
    max_sample_pages: int | None = None,
) -> PdfTextLayerInfo:
    """Inspect a PDF's native text layer using ``pypdfium2`` to detect scanned or hybrid-scan PDFs.

    Classifies a PDF as weak-text (scanned) when either the mean native characters/page
    is below ``threshold`` OR at least 50% of inspected pages contain fewer than
    ``threshold`` native characters (handling hybrid CBTT cover-letter + scanned BCTC PDFs).
    """
    threshold = _resolve_weak_text_chars_threshold(weak_text_chars_threshold)
    try:
        with pdf_path.open("rb") as fh:
            magic = fh.read(5)
    except OSError:
        return PdfTextLayerInfo(page_count=0, avg_native_chars_per_page=0.0, is_weak_text_layer=False)

    if magic != b"%PDF-":
        return PdfTextLayerInfo(page_count=0, avg_native_chars_per_page=0.0, is_weak_text_layer=False)

    try:
        import pypdfium2 as pdfium
    except ImportError:
        logger.debug("pypdfium2 chưa cài đặt; bỏ qua kiểm tra lớp chữ gốc cho '%s'.", pdf_path.name)
        return PdfTextLayerInfo(page_count=0, avg_native_chars_per_page=0.0, is_weak_text_layer=False)

    doc = None
    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        total_pages = len(doc)
        if total_pages <= 0:
            return PdfTextLayerInfo(page_count=0, avg_native_chars_per_page=0.0, is_weak_text_layer=True)
        sample_n = total_pages if max_sample_pages is None else min(total_pages, max(1, max_sample_pages))
        total_chars = 0
        weak_pages = 0
        for idx in range(sample_n):
            page = doc[idx]
            textpage = page.get_textpage()
            char_len = len(textpage.get_text_bounded().strip())
            total_chars += char_len
            if char_len < threshold:
                weak_pages += 1
        avg_chars = total_chars / sample_n
        weak_ratio = weak_pages / sample_n
        return PdfTextLayerInfo(
            page_count=total_pages,
            avg_native_chars_per_page=round(avg_chars, 2),
            is_weak_text_layer=(avg_chars < threshold or weak_ratio >= 0.5),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không thể đọc lớp text gốc của '%s': %s", pdf_path.name, exc)
        return PdfTextLayerInfo(page_count=0, avg_native_chars_per_page=0.0, is_weak_text_layer=False)
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:  # noqa: BLE001
                pass


def check_ocr_engine_available() -> tuple[bool, str]:
    """Verify at least one Docling-supported OCR engine is installed and importable."""
    candidates = (
        ("ocrmac", "rapidocr_onnxruntime", "easyocr", "tesserocr", "pytesseract")
        if sys.platform == "darwin"
        else ("rapidocr_onnxruntime", "easyocr", "tesserocr", "pytesseract")
    )
    for mod_name in candidates:
        if importlib.util.find_spec(mod_name) is not None:
            return True, mod_name
    return (
        False,
        f"Không tìm thấy OCR engine khả dụng ({', '.join(candidates)}).",
    )


def _compute_page_chunk_stats(
    pages: Sequence[int],
    *,
    pdf_page_count: int = 0,
) -> tuple[int, dict[str, int], float]:
    """Return ``(page_count, chunks_per_page_map, avg_chunks_per_page)``."""
    counts = Counter(int(p) for p in pages)
    max_page_seen = max(counts.keys()) if counts else 0
    page_count = max(int(pdf_page_count), max_page_seen, 1 if counts else 0)
    chunks_per_page = {str(p): int(counts[p]) for p in sorted(counts.keys())}
    avg_per_page = round(len(pages) / page_count, 2) if page_count > 0 else 0.0
    return page_count, chunks_per_page, avg_per_page


def sha256_file_stream(path: Path, chunk_bytes: int = HASH_STREAM_CHUNK_BYTES) -> str:
    """Compute SHA-256 hex digest of ``path`` by streaming fixed-size blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def compute_parser_version(
    parse_pdf_path: Path | None = None,
    base_version: str = PARSER_VERSION,
) -> str:
    """Build deterministic parser version combining constant version + ``parse_pdf.py`` code hash."""
    target = parse_pdf_path or _PARSE_PDF_SOURCE_PATH
    code_hash = sha256_file_stream(target)[:16] if target.exists() else "missing"
    return f"{base_version}+{code_hash}"


def compute_entities_hash(entities_config_path: Path | None = None) -> str:
    """Compute SHA-256 of ``config/entities.yaml`` (or deterministic sentinel if absent)."""
    target = entities_config_path or DEFAULT_ENTITIES_CONFIG_PATH
    if not target.exists():
        return hashlib.sha256(b"").hexdigest()
    return sha256_file_stream(target)


def compute_corpus_signature(
    file_sha256_list: Sequence[str],
    entities_hash: str,
    embed_model: str,
) -> str:
    """Compute ``hash(sorted sha256 of indexed files + entities_hash + embed_model)``."""
    canonical = json.dumps(
        {
            "file_sha256": sorted(file_sha256_list),
            "entities_hash": entities_hash,
            "embed_model": embed_model,
        },
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON via same-directory temporary file, ``fsync``, and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _empty_manifest(
    *,
    embed_model: str = DEFAULT_EMBEDDING_MODEL,
    entities_hash: str = "",
    parser_version: str = "",
    chunk_params: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "corpus_signature": compute_corpus_signature([], entities_hash, embed_model),
        "embed_model": embed_model,
        "entities_hash": entities_hash,
        "parser_version": parser_version,
        "chunk_params": chunk_params
        or {"chunk_size": DEFAULT_CHUNK_SIZE, "chunk_overlap": DEFAULT_CHUNK_OVERLAP},
        "total_chunks": 0,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load existing ingest manifest or return a fresh schema v1 structure if absent."""
    if not manifest_path.exists():
        return _empty_manifest()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest '{manifest_path}' không phải đối tượng JSON hợp lệ.")
    schema_ver = raw.get("schema_version")
    if schema_ver != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version={schema_ver!r} "
            f"(expected {MANIFEST_SCHEMA_VERSION})."
        )
    files = raw.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"Manifest '{manifest_path}' thiếu trường 'files' hợp lệ.")
    return raw


def read_corpus_signature_safe(manifest_path: str | Path | None = None) -> str | None:
    """Fail-open helper for ``GET /health`` returning ``corpus_signature`` or ``None``."""
    target = resolve_manifest_path(manifest_path)
    if not target.exists():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không thể đọc corpus_signature từ '%s': %s", target, exc)
        return None
    if not isinstance(raw, dict):
        return None
    sig = raw.get("corpus_signature")
    return str(sig).strip() or None if isinstance(sig, str) else None


@contextmanager
def acquire_ingest_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking POSIX file lock to serialize ingestion processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise IngestionLockError(
                f"Không thể khóa '{lock_path}': một tiến trình incremental ingestion khác đang chạy."
            ) from exc
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"pid={os.getpid()}\n")
        lock_fh.flush()
        yield
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock_fh.close()


def plan_ingestion(
    *,
    raw_dir: Path,
    manifest: dict[str, Any],
    parser_version: str,
    entities_hash: str,
    embed_model: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force: bool = False,
    force_files: Sequence[str] | None = None,
    file_metadata_hashes: dict[str, str | None] | None = None,
) -> IngestPlan:
    """Compare PDF files in ``raw_dir`` against ``manifest`` and classify each document."""
    chunk_params = {"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)}
    forced_set = {Path(name).name for name in (force_files or ())}
    pdf_files = discover_pdf_files(raw_dir)
    snapshots: dict[str, FileSnapshot] = {}
    for pdf_path in pdf_files:
        snapshots[pdf_path.name] = FileSnapshot(
            source_file=pdf_path.name,
            path=pdf_path,
            sha256=sha256_file_stream(pdf_path),
            size=int(pdf_path.stat().st_size),
        )

    existing_files: dict[str, Any] = manifest.get("files", {})
    plan = IngestPlan(
        snapshots=snapshots,
        parser_version=parser_version,
        entities_hash=entities_hash,
        embed_model=embed_model,
        chunk_params=chunk_params,
    )

    for source_file, snap in sorted(snapshots.items()):
        prev = existing_files.get(source_file)
        if not isinstance(prev, dict):
            plan.added.append(source_file)
            continue

        expected_meta_hash = (
            file_metadata_hashes.get(source_file) if file_metadata_hashes is not None else None
        )
        prev_meta_hash = prev.get("entity_metadata_hash")
        meta_changed = (
            file_metadata_hashes is not None
            and (expected_meta_hash is not None or prev_meta_hash is not None)
            and prev_meta_hash != expected_meta_hash
        )
        needs_reingest = (
            force
            or source_file in forced_set
            or prev.get("status") != "indexed"
            or prev.get("sha256") != snap.sha256
            or int(prev.get("size", -1)) != snap.size
            or prev.get("parser_version") != parser_version
            or prev.get("embed_model") != embed_model
            or prev.get("chunk_params") != chunk_params
            or meta_changed
        )
        if needs_reingest:
            plan.updated.append(source_file)
        else:
            plan.skipped.append(source_file)

    for source_file in sorted(existing_files.keys()):
        if source_file not in snapshots:
            plan.deleted.append(source_file)

    return plan


def build_enriched_chunks_for_file(
    pdf_path: Path,
    pages_markdown: list[tuple[int, str]],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    registry: EntityRegistry | None = None,
    entities_config_path: Path | None = DEFAULT_ENTITIES_CONFIG_PATH,
) -> tuple[list[ChunkRecord], list[ChunkPayload]]:
    """Build ``ChunkRecord`` + enriched Qdrant ``ChunkPayload`` keeping exact schema & IDs."""
    active_registry = registry or EntityRegistry()
    raw_doc_meta = extract_document_metadata(pdf_path.name, pages_markdown)
    doc_meta, period = resolve_document_metadata_and_period(
        source_file=pdf_path.name,
        pages_markdown=pages_markdown,
        base_meta=raw_doc_meta,
        entities_config_path=entities_config_path,
        registry=active_registry,
    )
    raw_records: list[ChunkRecord] = []
    chunk_idx = 1

    for page_no, page_md in pages_markdown:
        for chunk_text in chunk_markdown(
            page_md,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            raw_records.append(
                ChunkRecord(
                    chunk_id=f"{pdf_path.stem}_chunk_{chunk_idx:04d}",
                    source_file=pdf_path.name,
                    page=page_no,
                    char_count=len(chunk_text),
                    company=doc_meta["company"],
                    period=doc_meta["period"],
                    standard=doc_meta["standard"],
                    unit=doc_meta["unit"],
                    text=chunk_text,
                )
            )
            chunk_idx += 1

    active_registry.register_from_chunks(raw_records)

    header_texts = [rec["text"] for rec in raw_records if rec["page"] <= 3][:10]
    header_blob = "\n".join(header_texts)
    doc_tags = list(
        detect_entity_tags(
            f"{pdf_path.name}\n{doc_meta['company']}\n{header_blob[:4000]}",
            registry=active_registry,
        )
    )

    payloads: list[ChunkPayload] = [
        ChunkPayload(
            chunk_id=rec["chunk_id"],
            source_file=rec["source_file"],
            page=rec["page"],
            char_count=rec["char_count"],
            text=rec["text"],
            company=rec["company"],
            period=rec["period"],
            standard=rec["standard"],
            unit=rec["unit"],
            report_period_type=period.period_type,
            report_quarter=period.quarter,
            report_year=period.year,
            covered_years=list(period.covered_years),
            doc_tags=doc_tags,
        )
        for rec in raw_records
    ]
    return raw_records, payloads


def _make_default_embedder(model_name: str, batch_size: int = 32) -> EmbedderFn:
    model = _get_embedding_model(model_name)

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        encode_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if _uses_e5_prefixes(model_name):
            encode_kwargs["prompt"] = "passage: "
        vectors = model.encode(list(texts), **encode_kwargs)
        return [vec.tolist() for vec in vectors]

    return _embed


def _collection_vector_size(client: QdrantClient, collection_name: str) -> int | None:
    try:
        info = client.get_collection(collection_name=collection_name)
    except Exception:  # noqa: BLE001
        return None
    vectors = getattr(getattr(info, "config", None), "params", None)
    vectors_cfg = getattr(vectors, "vectors", None)
    size = getattr(vectors_cfg, "size", None)
    return int(size) if isinstance(size, int) else None


def _delete_points_by_source_file(
    client: QdrantClient,
    collection_name: str,
    source_file: str,
) -> None:
    from qdrant_client import models

    source_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=source_file),
            )
        ]
    )
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(filter=source_filter),
        wait=True,
    )


def _upsert_payloads(
    client: QdrantClient,
    collection_name: str,
    payloads: Sequence[ChunkPayload],
    vectors: Sequence[Sequence[float]],
    batch_size: int = 100,
) -> None:
    from qdrant_client import models

    for start in range(0, len(payloads), batch_size):
        end = min(start + batch_size, len(payloads))
        points = [
            models.PointStruct(
                id=_chunk_point_id(payloads[idx]["chunk_id"]),
                vector=list(vectors[idx]),
                payload=dict(payloads[idx]),
            )
            for idx in range(start, end)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)


def _load_existing_chunks_by_file(chunks_path: Path | None) -> dict[str, list[ChunkRecord]]:
    if chunks_path is None or not chunks_path.exists():
        return {}
    try:
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(raw, list):
        return {}
    grouped: dict[str, list[ChunkRecord]] = {}
    for item in raw:
        if isinstance(item, dict) and "source_file" in item:
            grouped.setdefault(str(item["source_file"]), []).append(item)  # type: ignore[arg-type]
    return grouped


def _compute_manifest_corpus_signature(
    files_map: dict[str, Any],
    entities_hash: str,
    embed_model: str,
) -> str:
    indexed_hashes = [
        str(entry["sha256"])
        for entry in files_map.values()
        if isinstance(entry, dict) and entry.get("status") == "indexed" and entry.get("sha256")
    ]
    return compute_corpus_signature(indexed_hashes, entities_hash, embed_model)


def _count_manifest_chunks(files_map: dict[str, Any]) -> int:
    total = 0
    for entry in files_map.values():
        if isinstance(entry, dict) and entry.get("status") == "indexed":
            chunk_ids = entry.get("chunk_ids")
            if isinstance(chunk_ids, list):
                total += len(chunk_ids)
    return total


def incremental_ingest(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    chunks_path: Path | None = DEFAULT_OUTPUT_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    manifest_path: Path | str | None = None,
    entities_config_path: Path = DEFAULT_ENTITIES_CONFIG_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embed_model: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    enable_ocr: bool = True,
    accurate_tables: bool = True,
    force: bool = False,
    force_files: Sequence[str] | None = None,
    prune: bool = False,
    dry_run: bool = False,
    batch_size: int = 32,
    parser_fn: ParserFn | None = None,
    embedder_fn: EmbedderFn | None = None,
    qdrant_client: QdrantClient | None = None,
    parse_pdf_path: Path | None = None,
    parser_version_override: str | None = None,
    min_chunks_per_page_scan: float | None = None,
    weak_text_chars_threshold: float | None = None,
    pdf_inspector_fn: PdfInspectorFn | None = None,
    ocr_health_check_fn: OCRHealthCheckFn | None = None,
    ocr_page_fn: OCRPageFn | None = None,
) -> IngestSummary:
    """Execute manifest-driven incremental ingestion into Qdrant with atomic state updates."""
    resolved_manifest = resolve_manifest_path(manifest_path)
    lock_path = resolved_manifest.parent / f"{resolved_manifest.name}.lock"
    db_dir = Path(db_path)

    with acquire_ingest_lock(lock_path):
        manifest_existed = resolved_manifest.exists()
        manifest = load_manifest(resolved_manifest)
        parser_version = parser_version_override or compute_parser_version(parse_pdf_path)
        entities_hash = compute_entities_hash(entities_config_path)
        discovered_names = [p.name for p in discover_pdf_files(raw_dir)]
        file_metadata_hashes = compute_file_metadata_hashes(discovered_names, entities_config_path)

        plan = plan_ingestion(
            raw_dir=raw_dir,
            manifest=manifest,
            parser_version=parser_version,
            entities_hash=entities_hash,
            embed_model=embed_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force=force,
            force_files=force_files,
            file_metadata_hashes=file_metadata_hashes,
        )

        to_prune = list(plan.deleted) if prune else []
        unpruned_deleted = [] if prune else list(plan.deleted)

        if dry_run:
            # Project prospective corpus_signature without modifying any file or Qdrant
            projected_files = dict(manifest.get("files", {}))
            for fname in to_prune:
                projected_files.pop(fname, None)
            for fname in (*plan.added, *plan.updated):
                snap = plan.snapshots[fname]
                projected_files[fname] = {
                    "sha256": snap.sha256,
                    "status": "indexed",
                    "chunk_ids": projected_files.get(fname, {}).get("chunk_ids", []),
                }
            projected_sig = _compute_manifest_corpus_signature(
                projected_files,
                entities_hash,
                embed_model,
            )
            return IngestSummary(
                added=list(plan.added),
                updated=list(plan.updated),
                skipped=list(plan.skipped),
                deleted=to_prune,
                unpruned_deleted=unpruned_deleted,
                total_chunks=_count_manifest_chunks(manifest.get("files", {})),
                corpus_signature=projected_sig,
                dry_run=True,
                qdrant_mutated=False,
                manifest_updated=False,
            )

        files_map: dict[str, Any] = dict(manifest.get("files", {}))
        to_process = [*plan.added, *plan.updated]

        # Fast-path no-op: all files skipped and nothing to prune -> never touch Qdrant/parser/embedder
        if not to_process and not to_prune:
            sig = _compute_manifest_corpus_signature(files_map, entities_hash, embed_model)
            total_chunks = _count_manifest_chunks(files_map)
            needs_manifest_write = (
                not manifest_existed
                or manifest.get("corpus_signature") != sig
                or manifest.get("entities_hash") != entities_hash
            )
            if needs_manifest_write:
                manifest.update(
                    {
                        "schema_version": MANIFEST_SCHEMA_VERSION,
                        "corpus_signature": sig,
                        "embed_model": embed_model,
                        "entities_hash": entities_hash,
                        "parser_version": parser_version,
                        "chunk_params": plan.chunk_params,
                        "total_chunks": total_chunks,
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "files": files_map,
                    }
                )
                atomic_write_json(resolved_manifest, manifest)
            return IngestSummary(
                added=[],
                updated=[],
                skipped=list(plan.skipped),
                deleted=[],
                unpruned_deleted=unpruned_deleted,
                total_chunks=total_chunks,
                corpus_signature=sig,
                dry_run=False,
                qdrant_mutated=False,
                manifest_updated=needs_manifest_write,
            )

        # Prepare entity registry from YAML + existing chunks so doc_tags match standard indexing
        registry = EntityRegistry()
        if entities_config_path.exists():
            registry.load_yaml(entities_config_path)
        existing_chunks_by_file = _load_existing_chunks_by_file(chunks_path)
        reprocessed_files = set(to_process) | set(to_prune)
        for existing_src, existing_list in existing_chunks_by_file.items():
            if existing_src not in reprocessed_files:
                registry.register_from_chunks(existing_list)

        # OCR availability guardrail before parsing when OCR is enabled
        resolved_min_cpp = _resolve_min_chunks_per_page_scan(min_chunks_per_page_scan)
        if to_process and enable_ocr and (ocr_health_check_fn is not None or parser_fn is None):
            check_fn = ocr_health_check_fn or check_ocr_engine_available
            ocr_ok, ocr_detail = check_fn()
            if not ocr_ok:
                raise OCRIngestionError(
                    f"Chốt chặn OCR: OCR engine không khả dụng ({ocr_detail}). "
                    "Đã dừng ingestion và không ghi manifest hay Qdrant."
                )

        # Lazy-initialize Docling parser only when there are files to parse
        active_parser: ParserFn | None = parser_fn
        if to_process and active_parser is None:
            converter = build_converter(
                enable_ocr=enable_ocr,
                accurate_tables=accurate_tables,
            )

            def _docling_parse(pdf_path: Path) -> list[tuple[int, str]]:
                return parse_single_pdf(pdf_path, converter)

            active_parser = _docling_parse

        active_inspector: PdfInspectorFn = pdf_inspector_fn or (
            lambda p: inspect_pdf_text_layer(
                p, weak_text_chars_threshold=weak_text_chars_threshold
            )
        )

        # Parse & chunk all added/updated files before deleting anything in Qdrant
        parsed_records_by_file: dict[str, list[ChunkRecord]] = {}
        parsed_payloads_by_file: dict[str, list[ChunkPayload]] = {}
        page_stats_by_file: dict[str, tuple[int, dict[str, int], float]] = {}
        ocr_stats_by_file: dict[str, OCRPostprocessStats] = {}
        failed_files: dict[str, str] = {}
        succeeded_added: list[str] = []
        succeeded_updated: list[str] = []

        for source_file in to_process:
            snap = plan.snapshots[source_file]
            assert active_parser is not None
            text_layer = active_inspector(snap.path)
            try:
                pages_markdown = active_parser(snap.path)
                if not pages_markdown:
                    if text_layer.is_weak_text_layer:
                        raise OCRIngestionError(
                            f"Chốt chặn OCR: file scan/lớp chữ yếu '{source_file}' "
                            f"(page_count={text_layer.page_count}, "
                            f"avg_native_chars={text_layer.avg_native_chars_per_page:.1f}) "
                            "không trích xuất được nội dung (0 chunks). "
                            "Đã dừng ingestion và không ghi manifest hay Qdrant cho file này."
                        )
                    raise RuntimeError("Nội dung trích xuất rỗng.")
                if enable_ocr and text_layer.is_weak_text_layer:
                    pages_markdown, ocr_stats = postprocess_scanned_pages(
                        snap.path,
                        pages_markdown,
                        ocr_page_fn=ocr_page_fn,
                    )
                    ocr_stats_by_file[source_file] = ocr_stats
                raw_recs, payloads = build_enriched_chunks_for_file(
                    snap.path,
                    pages_markdown,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    registry=registry,
                    entities_config_path=entities_config_path,
                )
                page_count, chunks_per_page, avg_cpp = _compute_page_chunk_stats(
                    [p["page"] for p in payloads],
                    pdf_page_count=text_layer.page_count,
                )
                if text_layer.is_weak_text_layer and avg_cpp < resolved_min_cpp:
                    raise OCRIngestionError(
                        f"Chốt chặn OCR: file scan/lớp chữ yếu '{source_file}' "
                        f"(avg_native_chars={text_layer.avg_native_chars_per_page:.1f}/trang) "
                        f"chỉ tạo được {len(payloads)} chunks trên {page_count} trang "
                        f"({avg_cpp:.2f} chunks/trang < ngưỡng tối thiểu {resolved_min_cpp:.2f}). "
                        "Đã dừng ingestion và không ghi manifest hay Qdrant cho file này."
                    )
                if not payloads:
                    raise RuntimeError("Không tạo được chunk nào từ tài liệu.")
                parsed_records_by_file[source_file] = raw_recs
                parsed_payloads_by_file[source_file] = payloads
                page_stats_by_file[source_file] = (page_count, chunks_per_page, avg_cpp)
            except OCRIngestionError:
                # Hard OCR safety stop: abort immediately without writing manifest or Qdrant
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("Lỗi xử lý file '%s': %s", source_file, exc)
                failed_files[source_file] = str(exc)
                if source_file in plan.added:
                    files_map[source_file] = {
                        "sha256": snap.sha256,
                        "size": snap.size,
                        "parser_version": parser_version,
                        "entities_hash": entities_hash,
                        "embed_model": embed_model,
                        "chunk_params": dict(plan.chunk_params),
                        "chunk_ids": [],
                        "status": "failed",
                        "error": str(exc),
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }

        # Embed all parsed chunks in one pass
        vectors_by_file: dict[str, list[list[float]]] = {}
        vector_size: int | None = None
        if parsed_payloads_by_file:
            active_embedder = embedder_fn or _make_default_embedder(
                embed_model, batch_size=batch_size
            )
            flat_texts: list[str] = []
            slices: list[tuple[str, int, int]] = []
            for source_file in to_process:
                payloads = parsed_payloads_by_file.get(source_file)
                if not payloads:
                    continue
                start = len(flat_texts)
                flat_texts.extend(p["text"] for p in payloads)
                slices.append((source_file, start, len(flat_texts)))

            all_vectors = active_embedder(flat_texts)
            if len(all_vectors) != len(flat_texts):
                raise RuntimeError(
                    f"Embedder trả về {len(all_vectors)} vectors nhưng có {len(flat_texts)} chunks."
                )
            if all_vectors:
                vector_size = len(all_vectors[0])
            for source_file, start, end in slices:
                vectors_by_file[source_file] = [list(v) for v in all_vectors[start:end]]

        # Apply mutations to Qdrant (preserving untouched skipped files)
        qdrant_mutated = False
        pruned_files: list[str] = []
        qdrant_url, _ = get_qdrant_server_config()

        if parsed_payloads_by_file or to_prune:
            from qdrant_client import models

            client_cm = (
                nullcontext(qdrant_client)
                if qdrant_client is not None
                else _open_qdrant(db_dir)
            )
            with client_cm as client:
                exists = client.collection_exists(collection_name)
                collection_recreated = False

                if vector_size is not None:
                    if not exists:
                        client.create_collection(
                            collection_name=collection_name,
                            vectors_config=models.VectorParams(
                                size=vector_size,
                                distance=models.Distance.COSINE,
                            ),
                        )
                        exists = True
                        collection_recreated = True
                    else:
                        existing_dim = _collection_vector_size(client, collection_name)
                        if existing_dim is not None and existing_dim != vector_size:
                            logger.info(
                                "Kích thước vector đổi (%d -> %d); tái tạo collection '%s'.",
                                existing_dim,
                                vector_size,
                                collection_name,
                            )
                            client.delete_collection(collection_name)
                            client.create_collection(
                                collection_name=collection_name,
                                vectors_config=models.VectorParams(
                                    size=vector_size,
                                    distance=models.Distance.COSINE,
                                ),
                            )
                            collection_recreated = True

                # Delete old chunks of updated files before upserting new ones
                for source_file in to_process:
                    payloads = parsed_payloads_by_file.get(source_file)
                    if not payloads:
                        continue
                    is_update = source_file in plan.updated
                    if is_update and exists and not collection_recreated:
                        _delete_points_by_source_file(client, collection_name, source_file)

                    _upsert_payloads(
                        client,
                        collection_name,
                        payloads,
                        vectors_by_file[source_file],
                    )
                    qdrant_mutated = True

                    snap = plan.snapshots[source_file]
                    page_count, chunks_per_page, avg_cpp = page_stats_by_file[source_file]
                    file_entry: dict[str, Any] = {
                        "sha256": snap.sha256,
                        "size": snap.size,
                        "page_count": page_count,
                        "avg_chunks_per_page": avg_cpp,
                        "chunks_per_page": chunks_per_page,
                        "parser_version": parser_version,
                        "entities_hash": entities_hash,
                        "embed_model": embed_model,
                        "chunk_params": dict(plan.chunk_params),
                        "chunk_ids": [p["chunk_id"] for p in payloads],
                        "status": "indexed",
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    if file_metadata_hashes.get(source_file) is not None:
                        file_entry["entity_metadata_hash"] = file_metadata_hashes[source_file]
                    ocr_stats_entry = ocr_stats_by_file.get(source_file)
                    if ocr_stats_entry is not None:
                        file_entry["ocr_postprocess"] = {
                            "merged_split_rows": ocr_stats_entry.merged_split_rows,
                            "repaired_tokens": ocr_stats_entry.repaired_tokens,
                            "unresolved_tokens": ocr_stats_entry.unresolved_tokens,
                        }
                    files_map[source_file] = file_entry
                    existing_chunks_by_file[source_file] = parsed_records_by_file[source_file]
                    if is_update:
                        succeeded_updated.append(source_file)
                    else:
                        succeeded_added.append(source_file)

                # Prune removed files when --prune is set
                for source_file in to_prune:
                    if exists:
                        _delete_points_by_source_file(client, collection_name, source_file)
                        qdrant_mutated = True
                    files_map.pop(source_file, None)
                    existing_chunks_by_file.pop(source_file, None)
                    pruned_files.append(source_file)

        # Persist updated chunks.json atomically if path configured and changes occurred
        if chunks_path is not None and (succeeded_added or succeeded_updated or pruned_files):
            merged_records: list[ChunkRecord] = []
            for source_file in sorted(existing_chunks_by_file.keys()):
                if source_file in files_map and files_map[source_file].get("status") == "indexed":
                    merged_records.extend(existing_chunks_by_file[source_file])
            atomic_write_json(chunks_path, merged_records)

        total_chunks = _count_manifest_chunks(files_map)
        corpus_sig = _compute_manifest_corpus_signature(files_map, entities_hash, embed_model)

        if qdrant_mutated:
            if qdrant_client is None and qdrant_url is None and vector_size is not None:
                db_dir.mkdir(parents=True, exist_ok=True)
                _save_index_meta(
                    db_path=db_dir,
                    collection_name=collection_name,
                    model_name=embed_model,
                    vector_size=vector_size,
                    total_chunks=total_chunks,
                )
            if qdrant_url is None:
                _BM25_CACHE.pop(str(db_dir.resolve()), None)
            else:
                _BM25_CACHE.pop(f"server::{qdrant_url}::{collection_name}", None)

        manifest_payload = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "corpus_signature": corpus_sig,
            "embed_model": embed_model,
            "entities_hash": entities_hash,
            "parser_version": parser_version,
            "chunk_params": dict(plan.chunk_params),
            "total_chunks": total_chunks,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "files": dict(sorted(files_map.items())),
        }
        atomic_write_json(resolved_manifest, manifest_payload)

        return IngestSummary(
            added=succeeded_added,
            updated=succeeded_updated,
            skipped=list(plan.skipped),
            deleted=pruned_files,
            unpruned_deleted=unpruned_deleted,
            failed=failed_files,
            total_chunks=total_chunks,
            corpus_signature=corpus_sig,
            dry_run=False,
            qdrant_mutated=qdrant_mutated,
            manifest_updated=True,
        )


def _scroll_chunk_rows_by_file(
    client: QdrantClient,
    collection_name: str,
) -> dict[str, list[tuple[str, int]]]:
    """Scroll Qdrant payloads (without vectors) and group sorted ``(chunk_id, page)`` per ``source_file``."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    offset: Any = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for rec in records:
            payload = rec.payload or {}
            cid = payload.get("chunk_id")
            src = payload.get("source_file")
            if cid and src:
                grouped.setdefault(str(src), []).append(
                    {
                        "source_file": str(src),
                        "page": int(payload.get("page", 1)),
                        "chunk_id": str(cid),
                    }
                )
        if next_offset is None:
            break
        offset = next_offset

    result: dict[str, list[tuple[str, int]]] = {}
    for src, rows in sorted(grouped.items()):
        rows.sort(key=_chunk_sort_key)
        result[src] = [(str(r["chunk_id"]), int(r["page"])) for r in rows]
    return result


def _scroll_chunk_ids_by_file(
    client: QdrantClient,
    collection_name: str,
) -> dict[str, list[str]]:
    """Scroll Qdrant payloads (without vectors) and group sorted ``chunk_id``s per ``source_file``."""
    rows_by_file = _scroll_chunk_rows_by_file(client, collection_name)
    return {src: [cid for cid, _ in rows] for src, rows in rows_by_file.items()}


def adopt_existing_index(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    chunks_path: Path | None = DEFAULT_OUTPUT_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    manifest_path: Path | str | None = None,
    entities_config_path: Path = DEFAULT_ENTITIES_CONFIG_PATH,
    collection_name: str | None = None,
    embed_model: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    dry_run: bool = False,
    qdrant_client: QdrantClient | None = None,
    parse_pdf_path: Path | None = None,
    parser_version_override: str | None = None,
) -> IngestSummary:
    """Adopt an existing Qdrant index + ``chunks.json`` into a manifest WITHOUT reparsing or re-embedding."""
    resolved_manifest = resolve_manifest_path(manifest_path)
    lock_path = resolved_manifest.parent / f"{resolved_manifest.name}.lock"
    db_dir = Path(db_path)

    with acquire_ingest_lock(lock_path):
        meta = _load_index_meta(db_dir) if (qdrant_client is None and db_dir.exists()) else {}
        resolved_collection = (
            collection_name
            or os.getenv("QDRANT_COLLECTION")
            or str(meta.get("collection_name", DEFAULT_COLLECTION_NAME))
        )
        resolved_model = (
            embed_model
            or os.getenv("RAG_EMBEDDING_MODEL")
            or str(meta.get("model_name", DEFAULT_EMBEDDING_MODEL))
        )
        parser_version = parser_version_override or compute_parser_version(parse_pdf_path)
        entities_hash = compute_entities_hash(entities_config_path)
        chunk_params = {"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)}

        pdf_files = discover_pdf_files(raw_dir)
        if not pdf_files:
            raise ValueError(f"Không tìm thấy file PDF nào trong '{raw_dir}' để adopt.")

        snapshots = {
            pdf.name: FileSnapshot(
                source_file=pdf.name,
                path=pdf,
                sha256=sha256_file_stream(pdf),
                size=int(pdf.stat().st_size),
            )
            for pdf in pdf_files
        }

        client_cm = (
            nullcontext(qdrant_client)
            if qdrant_client is not None
            else _open_qdrant(db_dir)
        )
        with client_cm as client:
            if not client.collection_exists(resolved_collection):
                raise RuntimeError(
                    f"Collection '{resolved_collection}' chưa tồn tại trong Qdrant; không thể --adopt-existing."
                )
            qdrant_rows_by_file = _scroll_chunk_rows_by_file(client, resolved_collection)
            qdrant_ids_by_file = {
                src: [cid for cid, _ in rows] for src, rows in qdrant_rows_by_file.items()
            }

        chunks_json_ids_by_file: dict[str, list[str]] | None = None
        if chunks_path is not None and chunks_path.exists():
            existing_chunks = _load_existing_chunks_by_file(chunks_path)
            chunks_json_ids_by_file = {}
            for src, rows in existing_chunks.items():
                sorted_rows = sorted(
                    rows,
                    key=lambda r: _chunk_sort_key(
                        {
                            "source_file": str(r.get("source_file", src)),
                            "page": int(r.get("page", 1)),
                            "chunk_id": str(r["chunk_id"]),
                        }
                    ),
                )
                chunks_json_ids_by_file[src] = [str(r["chunk_id"]) for r in sorted_rows]

        # Validate consistency between raw_dir, Qdrant index, and chunks.json
        missing_in_qdrant = sorted(set(snapshots.keys()) - set(qdrant_ids_by_file.keys()))
        if missing_in_qdrant:
            raise ValueError(
                f"Các file trong '{raw_dir}' chưa có trong Qdrant index: {missing_in_qdrant}."
            )

        extra_in_qdrant = sorted(set(qdrant_ids_by_file.keys()) - set(snapshots.keys()))
        if extra_in_qdrant:
            raise ValueError(
                f"Qdrant index chứa file không tồn tại trong '{raw_dir}': {extra_in_qdrant}."
            )

        if chunks_json_ids_by_file is not None:
            for src in sorted(snapshots.keys()):
                q_ids = qdrant_ids_by_file.get(src, [])
                c_ids = chunks_json_ids_by_file.get(src, [])
                if set(q_ids) != set(c_ids) or len(q_ids) != len(c_ids):
                    raise ValueError(
                        f"Lệch chunk_ids cho '{src}' giữa Qdrant ({len(q_ids)}) "
                        f"và '{chunks_path}' ({len(c_ids)})."
                    )

        now_utc = datetime.now(timezone.utc).isoformat()
        files_map: dict[str, Any] = {}
        adopted_files: list[str] = []
        for src in sorted(snapshots.keys()):
            snap = snapshots[src]
            rows = qdrant_rows_by_file[src]
            chunk_ids = [cid for cid, _ in rows]
            page_count, chunks_per_page, avg_cpp = _compute_page_chunk_stats(
                [page for _, page in rows]
            )
            files_map[src] = {
                "sha256": snap.sha256,
                "size": snap.size,
                "page_count": page_count,
                "avg_chunks_per_page": avg_cpp,
                "chunks_per_page": chunks_per_page,
                "parser_version": parser_version,
                "entities_hash": entities_hash,
                "embed_model": resolved_model,
                "chunk_params": dict(chunk_params),
                "chunk_ids": list(chunk_ids),
                "status": "indexed",
                "updated_at_utc": now_utc,
            }
            adopted_files.append(src)

        total_chunks = _count_manifest_chunks(files_map)
        corpus_sig = _compute_manifest_corpus_signature(files_map, entities_hash, resolved_model)

        if not dry_run:
            manifest_payload = {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "corpus_signature": corpus_sig,
                "embed_model": resolved_model,
                "entities_hash": entities_hash,
                "parser_version": parser_version,
                "chunk_params": dict(chunk_params),
                "total_chunks": total_chunks,
                "updated_at_utc": now_utc,
                "files": files_map,
            }
            atomic_write_json(resolved_manifest, manifest_payload)

        return IngestSummary(
            adopted=adopted_files,
            total_chunks=total_chunks,
            corpus_signature=corpus_sig,
            dry_run=dry_run,
            qdrant_mutated=False,
            manifest_updated=not dry_run,
        )


def print_ingest_summary(summary: IngestSummary) -> None:
    """Print concise operational statistics for an incremental ingestion run."""
    if summary.adopted:
        mode = "DRY-RUN ADOPT-EXISTING" if summary.dry_run else "ADOPT-EXISTING MANIFEST SUMMARY"
    else:
        mode = "DRY-RUN PLAN" if summary.dry_run else "INCREMENTAL INGESTION SUMMARY"
    print(f"\n=== {mode} ===")
    print(
        f"added={len(summary.added)} | updated={len(summary.updated)} | "
        f"skipped={len(summary.skipped)} | deleted={len(summary.deleted)} | "
        f"adopted={len(summary.adopted)} | total_chunks={summary.total_chunks}"
    )
    print(f"corpus_signature={summary.corpus_signature}")
    if summary.adopted:
        print(f"  * adopted : {', '.join(summary.adopted)}")
    if summary.added:
        print(f"  + added   : {', '.join(summary.added)}")
    if summary.updated:
        print(f"  ~ updated : {', '.join(summary.updated)}")
    if summary.skipped:
        print(f"  = skipped : {', '.join(summary.skipped)}")
    if summary.deleted:
        print(f"  - deleted : {', '.join(summary.deleted)}")
    if summary.unpruned_deleted:
        print(
            f"  ! missing on disk (pass --prune to remove): {', '.join(summary.unpruned_deleted)}"
        )
    if summary.failed:
        print(f"  x failed  : {', '.join(summary.failed.keys())}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incremental PDF ingestion với manifest nguyên tử, file lock và Qdrant upsert/delete."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--db-path", type=Path, default=Path(DEFAULT_DB_PATH))
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--entities-config", type=Path, default=DEFAULT_ENTITIES_CONFIG_PATH)
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION_NAME))
    parser.add_argument("--model", default=os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--fast-tables", action="store_true")
    parser.add_argument(
        "--adopt-existing",
        action="store_true",
        help="Nhận chỉ mục Qdrant & chunks.json hiện có vào manifest mà KHÔNG parse lại hay embed lại.",
    )
    parser.add_argument("--force", action="store_true", help="Buộc nạp lại toàn bộ các file PDF hiện có.")
    parser.add_argument(
        "--force-file",
        action="append",
        default=[],
        help="Buộc nạp lại chỉ định một file PDF cụ thể (có thể truyền nhiều lần), giữ nguyên các file còn lại.",
    )
    parser.add_argument("--prune", action="store_true", help="Xóa chunk của các file đã bị gỡ khỏi thư mục nguồn.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch added/updated/skipped/deleted, không ghi.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.adopt_existing:
        if args.force or args.prune:
            logger.error("Không thể kết hợp --adopt-existing với --force hoặc --prune.")
            return 2
        summary = adopt_existing_index(
            raw_dir=args.raw_dir,
            chunks_path=args.chunks_path,
            db_path=args.db_path,
            manifest_path=args.manifest_path,
            entities_config_path=args.entities_config,
            collection_name=args.collection,
            embed_model=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            dry_run=args.dry_run,
        )
        print_ingest_summary(summary)
        return 0

    try:
        summary = incremental_ingest(
            raw_dir=args.raw_dir,
            chunks_path=args.chunks_path,
            db_path=args.db_path,
            manifest_path=args.manifest_path,
            entities_config_path=args.entities_config,
            collection_name=args.collection,
            embed_model=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            enable_ocr=not args.no_ocr,
            accurate_tables=not args.fast_tables,
            force=args.force,
            force_files=args.force_file,
            prune=args.prune,
            dry_run=args.dry_run,
        )
    except (OCRIngestionError, IngestionLockError) as exc:
        logger.error("%s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print_ingest_summary(summary)
    return 1 if summary.failed else 0


if __name__ == "__main__":
    sys.exit(main())
