"""Hybrid Search (Dense + BM25 + RRF) + Same-Page Merge + Multi-Entity Split + Cross-Encoder Reranking.

Key capabilities:
  1. Dense semantic search via SentenceTransformers (``intfloat/multilingual-e5-base``)
     stored in local persistent Qdrant (``data/qdrant_db``).
  2. Sparse lexical search via ``rank_bm25.BM25Okapi`` with Vietnamese + financial
     number tokenization.
  3. Entity/standard & reporting-period scope isolation (prevents cross-company or
     cross-period mixing on single-entity queries).
  4. Multi-entity split retrieval when ``is_comparison=True`` (retrieves & reranks
     each compared company independently, then interleaves top results fairly).
  5. Same-page adjacent chunk merging with Markdown table compaction & header
     deduplication so multi-chunk financial statements keep full headers & total rows.
  6. Cross-Encoder reranking via ``BAAI/bge-reranker-v2-m3`` (``max_length=2048``,
     Sigmoid scores in ``[0, 1]``).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.api.metrics import add_stage_duration, record_runtime_error, get_active_stage_duration
from src.retrieval.entity_registry import EntityRegistry, get_default_registry
from src.retrieval.page_merger import (
    DEFAULT_MAX_MERGED_CHARS,
    _chunk_sort_key,
    _compact_markdown_line,
    _expand_same_page_region,
    _merge_chunks_text,
    _score_page_chunks_for_query,
    _select_best_page_seed,
)
from src.retrieval.scope_parser import (
    _CUMULATIVE_INTENT_RE,
    ChunkPayload,
    PeriodType,
    QueryScope,
    ReportPeriod,
    SearchResult,
    StatementIntent,
    _classify_page_statement_type,
    _describe_available_docs,
    _detect_statement_intent,
    _infer_quarter_from_date,
    _is_q4_annual_end_query,
    _matches_entities,
    _matches_period,
    _normalize_text,
    detect_document_period,
    detect_entity_tags,
    detect_query_period,
    detect_query_scope,
    tokenize_vi,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder, SentenceTransformer

DEFAULT_CHUNKS_PATH = "data/processed/chunks.json"
DEFAULT_DB_PATH = "data/qdrant_db"
DEFAULT_COLLECTION_NAME = "financial_chunks"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANK_TOP_K = 8
DEFAULT_RERANK_CANDIDATES = 15
DEFAULT_RERANK_MAX_LENGTH = 1024
DEFAULT_RERANK_DTYPE = "auto"
DEFAULT_RRF_K = 60
DEFAULT_QDRANT_TIMEOUT_SECONDS = 30
INDEX_META_FILENAME = "index_meta.json"

logger = logging.getLogger("verifiable_rag.retrieval")


class VectorStoreUnavailableError(RuntimeError):
    """Raised when the Qdrant vector database (local or server) cannot be reached or queried."""


@dataclass(slots=True)
class _BM25CacheEntry:
    signature: tuple[int, str]
    bm25: BM25Okapi
    chunks: list[ChunkPayload]
    chunks_by_page: dict[tuple[str, int], list[ChunkPayload]]
    page_statement_types: dict[tuple[str, int], StatementIntent]


_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}
_RERANKER_CACHE: dict[tuple[str, str, int, str], CrossEncoder] = {}
_BM25_CACHE: dict[str, _BM25CacheEntry] = {}


def _detect_device() -> str:
    """Select PyTorch device via ``RAG_DEVICE`` env (``auto|cpu|mps|cuda``, default ``auto``)."""
    import torch

    requested = (os.getenv("RAG_DEVICE") or "auto").strip().lower()
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _uses_e5_prefixes(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _skip_rerank_on_scope_mismatch() -> bool:
    return _env_flag("RAG_SKIP_RERANK_ON_SCOPE_MISMATCH", True)


def resolve_rerank_candidates(explicit: int | None = None) -> int:
    """Resolve candidate pool size from explicit arg, ``RAG_RERANK_CANDIDATES`` env, or default (15)."""
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.getenv("RAG_RERANK_CANDIDATES")
    if raw is None or not raw.strip():
        return DEFAULT_RERANK_CANDIDATES
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return DEFAULT_RERANK_CANDIDATES


def _get_embedding_model(model_name: str) -> SentenceTransformer:
    device = _detect_device()
    cache_key = (model_name, device)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài đặt 'sentence-transformers'. Hãy cài bằng lệnh: "
            "uv pip install --python .venv/bin/python qdrant-client sentence-transformers rank-bm25"
        ) from exc

    logger.info("Đang nạp mô hình embedding '%s' trên thiết bị '%s'...", model_name, device)
    model = SentenceTransformer(model_name, device=device)
    _MODEL_CACHE[cache_key] = model
    return model


def resolve_rerank_max_length(explicit: int | None = None) -> int:
    """Resolve Cross-Encoder ``max_length`` from explicit arg, ``RAG_RERANK_MAX_LENGTH``, or default."""
    if explicit is not None:
        return max(128, int(explicit))
    raw = os.getenv("RAG_RERANK_MAX_LENGTH")
    if raw is None or not raw.strip():
        return DEFAULT_RERANK_MAX_LENGTH
    try:
        return max(128, int(raw.strip()))
    except ValueError:
        return DEFAULT_RERANK_MAX_LENGTH


def resolve_rerank_dtype(device: str, explicit: str | None = None) -> str:
    """Resolve Cross-Encoder precision (``fp16``, ``bf16``, ``fp32``) safely for ``device``."""
    raw = (explicit if explicit is not None else os.getenv("RAG_RERANK_DTYPE") or DEFAULT_RERANK_DTYPE).strip().lower()
    if raw in {"fp32", "float32"}:
        return "fp32"
    if raw in {"fp16", "float16", "half"}:
        return "fp16" if device in {"mps", "cuda"} else "fp32"
    if raw in {"bf16", "bfloat16"}:
        return "bf16"
    # auto: use fp16 on MPS/CUDA (hardware-accelerated); keep fp32 on CPU to avoid emulation slowdown
    if device in {"mps", "cuda"}:
        return "fp16"
    return "fp32"


def get_reranker(
    model_name: str = DEFAULT_RERANKER_MODEL,
    max_length: int | None = None,
    dtype: str | None = None,
) -> CrossEncoder:
    """Load and cache CrossEncoder reranker with configurable ``max_length``, dtype & Sigmoid."""
    device = _detect_device()
    resolved_max_length = resolve_rerank_max_length(max_length)
    resolved_dtype = resolve_rerank_dtype(device, dtype)
    cache_key = (model_name, device, resolved_max_length, resolved_dtype)
    cached = _RERANKER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài đặt 'sentence-transformers' hoặc 'torch'. Hãy cài bằng lệnh: "
            "uv pip install --python .venv/bin/python sentence-transformers"
        ) from exc

    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    torch_dtype = dtype_map[resolved_dtype]
    logger.info(
        "Đang nạp Cross-Encoder reranker '%s' trên thiết bị '%s' (max_length=%d, dtype=%s)...",
        model_name,
        device,
        resolved_max_length,
        resolved_dtype,
    )
    model = CrossEncoder(
        model_name,
        max_length=resolved_max_length,
        activation_fn=torch.nn.Sigmoid(),
        device=device,
        model_kwargs={"dtype": torch_dtype},
    )
    _RERANKER_CACHE[cache_key] = model
    return model


def get_qdrant_server_config(
    qdrant_url: str | None = None,
    qdrant_api_key: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve optional remote Qdrant server ``(url, api_key)`` from args or environment.

    When ``QDRANT_URL`` is unset/empty, returns ``(None, None)`` so the pipeline stays on
    the default embedded local Qdrant storage at ``data/qdrant_db``.
    """
    raw_url = qdrant_url if qdrant_url is not None else os.getenv("QDRANT_URL")
    url = (raw_url or "").strip() or None
    if url is None:
        return None, None
    raw_key = qdrant_api_key if qdrant_api_key is not None else os.getenv("QDRANT_API_KEY")
    api_key = (raw_key or "").strip() or None
    return url, api_key


def _qdrant_timeout_seconds() -> int:
    raw = os.getenv("QDRANT_TIMEOUT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_QDRANT_TIMEOUT_SECONDS
    try:
        return max(3, int(float(raw.strip())))
    except ValueError:
        return DEFAULT_QDRANT_TIMEOUT_SECONDS


@contextmanager
def _open_qdrant(
    db_path: Path,
    *,
    qdrant_url: str | None = None,
    qdrant_api_key: str | None = None,
) -> Iterator[QdrantClient]:
    """Open Qdrant client (remote server when ``QDRANT_URL`` is set, else local storage)."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài đặt 'qdrant-client'. Hãy cài bằng lệnh: "
            "uv pip install --python .venv/bin/python qdrant-client sentence-transformers rank-bm25"
        ) from exc

    url, api_key = get_qdrant_server_config(qdrant_url, qdrant_api_key)
    if url is not None:
        client = QdrantClient(url=url, api_key=api_key, timeout=_qdrant_timeout_seconds())
    else:
        db_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(db_path))
    try:
        yield client
    finally:
        client.close()


def _load_chunks_file(chunks_path: Path) -> list[ChunkPayload]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp chunks đầu vào: '{chunks_path}'.")

    with chunks_path.open("r", encoding="utf-8") as fh:
        raw_data = json.load(fh)

    if not isinstance(raw_data, list):
        raise ValueError(f"Tệp '{chunks_path}' phải chứa danh sách JSON các chunk.")

    required_keys = {"chunk_id", "source_file", "char_count", "text"}
    grouped_headers: dict[str, list[str]] = defaultdict(list)

    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ValueError(
                f"Phần tử thứ {idx} trong '{chunks_path}' thiếu trường bắt buộc {sorted(required_keys)}."
            )
        source_file = str(item["source_file"])
        page = int(item.get("page", 1))
        if page <= 3 and len(grouped_headers[source_file]) < 10:
            grouped_headers[source_file].append(str(item["text"]))

    registry = get_default_registry()
    registry.register_from_chunks(raw_data)

    period_by_file: dict[str, ReportPeriod] = {}
    tags_by_file: dict[str, list[str]] = {}
    company_by_file: dict[str, str] = {}
    for item in raw_data:
        src = str(item["source_file"])
        if src not in company_by_file and item.get("company"):
            company_by_file[src] = str(item["company"])
    for source_file, texts in grouped_headers.items():
        header_blob = "\n".join(texts)
        company_meta = company_by_file.get(source_file, "")
        period = detect_document_period(source_file, header_blob)
        tags = list(
            detect_entity_tags(
                f"{source_file}\n{company_meta}\n{header_blob[:4000]}",
                registry=registry,
            )
        )
        period_by_file[source_file] = period
        tags_by_file[source_file] = tags
        logger.info(
            "Nhận diện tài liệu '%s': period=%s(Q=%s, Y=%s, years=%s), tags=%s",
            source_file,
            period.period_type,
            period.quarter,
            period.year,
            list(period.covered_years),
            tags,
        )

    chunks: list[ChunkPayload] = []
    for item in raw_data:
        source_file = str(item["source_file"])
        period = period_by_file.get(source_file, ReportPeriod())
        chunks.append(
            ChunkPayload(
                chunk_id=str(item["chunk_id"]),
                source_file=source_file,
                page=int(item.get("page", 1)),
                char_count=int(item["char_count"]),
                text=str(item["text"]),
                company=str(item.get("company", "")),
                period=str(item.get("period", "")),
                standard=str(item.get("standard", "")),
                unit=str(item.get("unit", "")),
                report_period_type=period.period_type,
                report_quarter=period.quarter,
                report_year=period.year,
                covered_years=list(period.covered_years),
                doc_tags=tags_by_file.get(source_file, []),
            )
        )
    return chunks


def _meta_path(db_path: Path) -> Path:
    return db_path / INDEX_META_FILENAME


def _save_index_meta(
    db_path: Path,
    collection_name: str,
    model_name: str,
    vector_size: int,
    total_chunks: int,
) -> None:
    payload = {
        "collection_name": collection_name,
        "model_name": model_name,
        "vector_size": vector_size,
        "total_chunks": total_chunks,
    }
    _meta_path(db_path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_index_meta(db_path: Path) -> dict[str, Any]:
    path = _meta_path(db_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"verifiable-rag:{chunk_id}"))


def build_index(
    chunks_path: str = DEFAULT_CHUNKS_PATH,
    db_path: str = DEFAULT_DB_PATH,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 32,
) -> int:
    """Build local Qdrant Dense index from ``chunks.json`` with page, period & entity metadata."""
    from qdrant_client import models

    chunks_file = Path(chunks_path)
    db_dir = Path(db_path)

    chunks = _load_chunks_file(chunks_file)
    if not chunks:
        logger.warning("Tệp '%s' không có chunk nào để lập chỉ mục.", chunks_file)
        return 0

    model = _get_embedding_model(model_name)
    texts = [chunk["text"] for chunk in chunks]
    encode_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": True,
    }
    if _uses_e5_prefixes(model_name):
        encode_kwargs["prompt"] = "passage: "

    logger.info("Đang tạo dense vector cho %d chunks bằng '%s'...", len(chunks), model_name)
    embeddings = model.encode(texts, **encode_kwargs)
    vector_size = int(embeddings.shape[1])

    qdrant_url, _ = get_qdrant_server_config()
    with _open_qdrant(db_dir) as client:
        if client.collection_exists(collection_name):
            logger.info("Xóa collection cũ '%s' trước khi nạp lại.", collection_name)
            client.delete_collection(collection_name)

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        upsert_batch_size = 100
        for start in range(0, len(chunks), upsert_batch_size):
            end = min(start + upsert_batch_size, len(chunks))
            points = [
                models.PointStruct(
                    id=_chunk_point_id(chunks[idx]["chunk_id"]),
                    vector=embeddings[idx].tolist(),
                    payload=dict(chunks[idx]),
                )
                for idx in range(start, end)
            ]
            client.upsert(collection_name=collection_name, points=points)

    if qdrant_url is None:
        _save_index_meta(
            db_path=db_dir,
            collection_name=collection_name,
            model_name=model_name,
            vector_size=vector_size,
            total_chunks=len(chunks),
        )
        _BM25_CACHE.pop(str(db_dir.resolve()), None)
        target_label = str(db_dir)
    else:
        _BM25_CACHE.pop(f"server::{qdrant_url}::{collection_name}", None)
        target_label = qdrant_url

    logger.info(
        "Đã lập chỉ mục thành công %d chunks (dim=%d) vào '%s' (collection='%s').",
        len(chunks),
        vector_size,
        target_label,
        collection_name,
    )
    return len(chunks)


def _payload_to_chunk(payload: dict[str, Any]) -> ChunkPayload:
    period_raw = str(payload.get("report_period_type", "unknown"))
    period_type: PeriodType = (
        period_raw if period_raw in {"annual", "quarter", "unknown"} else "unknown"  # type: ignore[assignment]
    )
    quarter_val = payload.get("report_quarter")
    year_val = payload.get("report_year")
    raw_years = payload.get("covered_years") or ([] if year_val is None else [year_val])
    raw_tags = payload.get("doc_tags") or []
    return ChunkPayload(
        chunk_id=str(payload["chunk_id"]),
        source_file=str(payload.get("source_file", "")),
        page=int(payload.get("page", 1)),
        char_count=int(payload.get("char_count", len(str(payload["text"])))),
        text=str(payload["text"]),
        company=str(payload.get("company", "")),
        period=str(payload.get("period", "")),
        standard=str(payload.get("standard", "")),
        unit=str(payload.get("unit", "")),
        report_period_type=period_type,
        report_quarter=int(quarter_val) if quarter_val is not None else None,
        report_year=int(year_val) if year_val is not None else None,
        covered_years=[int(y) for y in raw_years],
        doc_tags=[str(t) for t in raw_tags],
    )


def _scroll_all_chunks(client: QdrantClient, collection_name: str) -> list[ChunkPayload]:
    chunks: list[ChunkPayload] = []
    offset: Any = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for record in records:
            payload = record.payload or {}
            if "chunk_id" in payload and "text" in payload:
                chunks.append(_payload_to_chunk(payload))
        if next_offset is None:
            break
        offset = next_offset
    chunks.sort(key=_chunk_sort_key)
    return chunks


def _get_bm25_index(
    client: QdrantClient,
    db_dir: Path,
    collection_name: str,
    *,
    qdrant_url: str | None = None,
) -> _BM25CacheEntry:
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài đặt 'rank-bm25'. Hãy cài bằng lệnh: "
            "uv pip install --python .venv/bin/python qdrant-client sentence-transformers rank-bm25"
        ) from exc

    cache_key = (
        f"server::{qdrant_url}::{collection_name}"
        if qdrant_url is not None
        else str(db_dir.resolve())
    )
    point_count = int(client.count(collection_name=collection_name, exact=True).count)
    signature = (point_count, collection_name)

    cached = _BM25_CACHE.get(cache_key)
    if cached is not None and cached.signature == signature:
        return cached

    chunks = _scroll_all_chunks(client, collection_name)
    get_default_registry().register_from_chunks(chunks)
    by_page: dict[tuple[str, int], list[ChunkPayload]] = defaultdict(list)
    for chunk in chunks:
        by_page[(chunk["source_file"], chunk["page"])].append(chunk)

    page_statement_types: dict[tuple[str, int], StatementIntent] = {}
    for page_key, page_chunks in by_page.items():
        opening_text = "\n".join(c["text"] for c in page_chunks[:2])
        stmt_type = _classify_page_statement_type(opening_text)
        if stmt_type is not None:
            page_statement_types[page_key] = stmt_type

    tokenized_corpus = [tokenize_vi(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    entry = _BM25CacheEntry(
        signature=signature,
        bm25=bm25,
        chunks=chunks,
        chunks_by_page=dict(by_page),
        page_statement_types=page_statement_types,
    )
    _BM25_CACHE[cache_key] = entry
    return entry


def reciprocal_rank_fusion(
    dense_ids: list[str],
    bm25_ids: list[str],
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    dense_rank_map: dict[str, int] = {}

    for rank, chunk_id in enumerate(dense_ids, start=1):
        dense_rank_map[chunk_id] = rank
        scores[chunk_id] = scores.get(chunk_id, 0.0) + dense_weight / (rrf_k + rank)

    for rank, chunk_id in enumerate(bm25_ids, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + bm25_weight / (rrf_k + rank)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], dense_rank_map.get(item[0], sys.maxsize), item[0]),
    )


def _build_qdrant_filter(allowed_files: set[str] | None) -> Any | None:
    if not allowed_files:
        return None
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key="source_file",
                match=models.MatchAny(any=sorted(allowed_files)),
            )
        ]
    )


def _retrieve_and_rerank_subset(
    client: QdrantClient,
    bm25_entry: _BM25CacheEntry,
    collection_name: str,
    cleaned_query: str,
    query_vector: list[float],
    allowed_files: set[str] | None,
    top_k: int,
    rrf_k: int,
    candidate_multiplier: int,
    use_rerank: bool,
    rerank_candidates: int,
    reranker_model: str,
    merge_adjacent_same_page: bool,
    max_merged_chars: int,
    scope_mismatch: bool,
    scope_mismatch_reason: str | None,
    skip_rerank_on_scope_mismatch: bool | None = None,
) -> list[SearchResult]:
    """Run Dense + BM25 + RRF + same-page adjacent merging + Cross-Encoder reranking on a file subset."""
    effective_skip_on_mismatch = (
        _skip_rerank_on_scope_mismatch()
        if skip_rerank_on_scope_mismatch is None
        else skip_rerank_on_scope_mismatch
    )
    rerank_skipped_by_scope = bool(use_rerank and scope_mismatch and effective_skip_on_mismatch)
    run_rerank = bool(use_rerank and not rerank_skipped_by_scope)
    rerank_pool_size = max(rerank_candidates, top_k) if run_rerank else top_k
    candidate_limit = max(rerank_pool_size * 3, top_k * candidate_multiplier, 45)

    qdrant_filter = _build_qdrant_filter(allowed_files)
    dense_points = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=candidate_limit,
        with_payload=True,
    ).points

    payload_by_id: dict[str, ChunkPayload] = {}
    dense_ids: list[str] = []
    for point in dense_points:
        payload = point.payload or {}
        if "chunk_id" not in payload or "text" not in payload:
            continue
        chunk = _payload_to_chunk(payload)
        dense_ids.append(chunk["chunk_id"])
        payload_by_id[chunk["chunk_id"]] = chunk

    query_tokens = tokenize_vi(cleaned_query)
    bm25_ids: list[str] = []
    bm25_score_by_id: dict[str, float] = {}
    if query_tokens and bm25_entry.chunks:
        bm25_scores = bm25_entry.bm25.get_scores(query_tokens)
        for idx, score in enumerate(bm25_scores):
            if score > 0.0:
                bm25_score_by_id[bm25_entry.chunks[idx]["chunk_id"]] = float(score)
        ranked_indices = sorted(
            (
                idx
                for idx, score in enumerate(bm25_scores)
                if score > 0.0
                and (allowed_files is None or bm25_entry.chunks[idx]["source_file"] in allowed_files)
            ),
            key=lambda idx: float(bm25_scores[idx]),
            reverse=True,
        )[:candidate_limit]
        for idx in ranked_indices:
            chunk = bm25_entry.chunks[idx]
            bm25_ids.append(chunk["chunk_id"])
            payload_by_id.setdefault(chunk["chunk_id"], chunk)

    fused = reciprocal_rank_fusion(dense_ids=dense_ids, bm25_ids=bm25_ids, rrf_k=rrf_k)
    if not fused:
        return []

    # Build deduplicated candidate regions (optionally merging query-matched chunks on the same page)
    prepared: list[tuple[ChunkPayload, float, str, list[str]]] = []
    seen_regions: set[tuple[str, int, tuple[str, ...]]] = set()

    for cid, rrf_score in fused:
        chunk = payload_by_id[cid]
        if merge_adjacent_same_page:
            page_chunks = bm25_entry.chunks_by_page.get((chunk["source_file"], chunk["page"]), [chunk])
            page_scores = _score_page_chunks_for_query(page_chunks, cleaned_query, bm25_score_by_id)
            merged_text, merged_ids = _expand_same_page_region(
                chunk,
                page_chunks,
                max_merged_chars=max_merged_chars,
                chunk_scores=page_scores,
            )
            region_key = (chunk["source_file"], chunk["page"], tuple(merged_ids))
            if region_key in seen_regions:
                continue
            seen_regions.add(region_key)
            prepared.append((chunk, rrf_score, merged_text, merged_ids))
        else:
            prepared.append((chunk, rrf_score, chunk["text"], [chunk["chunk_id"]]))

        if len(prepared) >= rerank_pool_size:
            break

    # Targeted primary financial statement injection (Income Statement / Balance Sheet / Cash Flow)
    # Ensures primary statement pages (B01/B02/B03 & IFRS) are always scored by Cross-Encoder,
    # anchored on the highest query-matched chunk of each page rather than blindly chunk 0.
    statement_intent = _detect_statement_intent(cleaned_query)
    if statement_intent is not None and merge_adjacent_same_page and not scope_mismatch:
        base_rrf = prepared[-1][1] if prepared else 0.01
        for (src_file, page_no), stmt_type in sorted(bm25_entry.page_statement_types.items()):
            if stmt_type != statement_intent:
                continue
            if allowed_files is not None and src_file not in allowed_files:
                continue
            page_chunks = bm25_entry.chunks_by_page.get((src_file, page_no))
            if not page_chunks:
                continue
            seed_chunk, page_scores = _select_best_page_seed(
                page_chunks, cleaned_query, bm25_score_by_id
            )
            merged_text, merged_ids = _expand_same_page_region(
                seed_chunk,
                page_chunks,
                max_merged_chars=max_merged_chars,
                chunk_scores=page_scores,
            )
            region_key = (src_file, page_no, tuple(merged_ids))
            if region_key not in seen_regions:
                seen_regions.add(region_key)
                prepared.append((seed_chunk, base_rrf, merged_text, merged_ids))

    if not prepared:
        return []

    if not run_rerank:
        return [
            SearchResult(
                chunk_id=chunk["chunk_id"],
                source_file=chunk["source_file"],
                page=chunk["page"],
                score=round(float(rrf_score), 6),
                rrf_score=round(float(rrf_score), 6),
                rerank_score=None,
                report_period_type=chunk["report_period_type"],
                report_quarter=chunk["report_quarter"],
                report_year=chunk["report_year"],
                doc_tags=chunk["doc_tags"],
                merged_chunk_ids=merged_ids,
                scope_mismatch=scope_mismatch,
                scope_mismatch_reason=scope_mismatch_reason,
                rerank_skipped=rerank_skipped_by_scope,
                text=merged_text,
            )
            for chunk, rrf_score, merged_text, merged_ids in prepared[:top_k]
        ]

    rerank_fail_open = (os.getenv("RAG_RERANK_FAIL_OPEN", "true").strip().lower()) not in {
        "0",
        "false",
        "no",
        "off",
    }
    try:
        reranker = get_reranker(reranker_model)
        pairs = [(cleaned_query, merged_text) for _, _, merged_text, _ in prepared]
        rerank_started = time.perf_counter()
        rerank_scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        add_stage_duration("rerank", time.perf_counter() - rerank_started)
    except Exception as exc:  # noqa: BLE001
        if not rerank_fail_open:
            raise
        record_runtime_error("reranker_degraded", "reranker")
        logger.warning(
            "Cross-Encoder reranker gặp sự cố (%s); fallback an toàn về thứ hạng RRF (fail-open).",
            type(exc).__name__,
            extra={
                "error_category": "reranker_degraded",
                "component": "reranker",
                "degraded": True,
            },
        )
        return [
            SearchResult(
                chunk_id=chunk["chunk_id"],
                source_file=chunk["source_file"],
                page=chunk["page"],
                score=round(float(rrf_score), 6),
                rrf_score=round(float(rrf_score), 6),
                rerank_score=None,
                report_period_type=chunk["report_period_type"],
                report_quarter=chunk["report_quarter"],
                report_year=chunk["report_year"],
                doc_tags=chunk["doc_tags"],
                merged_chunk_ids=merged_ids,
                scope_mismatch=scope_mismatch,
                scope_mismatch_reason=scope_mismatch_reason,
                rerank_skipped=True,
                rerank_degraded=True,
                text=merged_text,
            )
            for chunk, rrf_score, merged_text, merged_ids in prepared[:top_k]
        ]

    # Sort with a primary-statement priority bonus (only when raw rerank_score >= 0.50
    # and scope matches) so B01/B02 primary sheets outrank verbose notes pages, while
    # keeping raw `rerank_score` untouched for guardrail threshold integrity.
    has_cumulative_cue = bool(_CUMULATIVE_INTENT_RE.search(_normalize_text(cleaned_query)))
    scored_with_sort: list[tuple[float, SearchResult]] = []
    for (chunk, rrf_score, merged_text, merged_ids), ce_score in zip(
        prepared, rerank_scores, strict=True
    ):
        ce_val = round(float(ce_score), 6)
        stmt_type = bm25_entry.page_statement_types.get((chunk["source_file"], chunk["page"]))
        if (
            statement_intent is not None
            and stmt_type == statement_intent
            and ce_val >= 0.50
            and not scope_mismatch
        ):
            priority_bonus = 0.40 if (has_cumulative_cue or stmt_type in {"balance_sheet", "income_statement"}) else 0.15
        else:
            priority_bonus = 0.0
        res = SearchResult(
            chunk_id=chunk["chunk_id"],
            source_file=chunk["source_file"],
            page=chunk["page"],
            score=ce_val,
            rrf_score=round(float(rrf_score), 6),
            rerank_score=ce_val,
            report_period_type=chunk["report_period_type"],
            report_quarter=chunk["report_quarter"],
            report_year=chunk["report_year"],
            doc_tags=chunk["doc_tags"],
            merged_chunk_ids=merged_ids,
            scope_mismatch=scope_mismatch,
            scope_mismatch_reason=scope_mismatch_reason,
            rerank_skipped=False,
            text=merged_text,
        )
        scored_with_sort.append((ce_val + priority_bonus, res))

    scored_with_sort.sort(
        key=lambda pair: (-pair[0], -pair[1]["score"], -pair[1]["rrf_score"], pair[1]["chunk_id"])
    )
    return [pair[1] for pair in scored_with_sort[:top_k]]


def search(
    query: str,
    top_k: int = DEFAULT_RERANK_TOP_K,
    db_path: str = DEFAULT_DB_PATH,
    collection_name: str | None = None,
    model_name: str | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    candidate_multiplier: int = 5,
    use_rerank: bool = True,
    rerank_candidates: int | None = None,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    filter_period: bool = True,
    filter_entity: bool = True,
    merge_adjacent_same_page: bool = True,
    max_merged_chars: int = DEFAULT_MAX_MERGED_CHARS,
    skip_rerank_on_scope_mismatch: bool | None = None,
) -> list[SearchResult]:
    """Run upgraded Hybrid Search with same-page merging, multi-entity split & reranking."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []
    if top_k <= 0:
        raise ValueError(f"top_k phải là số nguyên dương, nhận được: {top_k}")

    effective_rerank_candidates = resolve_rerank_candidates(rerank_candidates)
    search_started = time.perf_counter()
    rerank_before = get_active_stage_duration("rerank")
    qdrant_url, _ = get_qdrant_server_config()
    db_dir = Path(db_path)
    if qdrant_url is None and not db_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy cơ sở dữ liệu Qdrant tại '{db_dir}'. "
            "Hãy chạy build_index() trước khi tìm kiếm."
        )

    meta = _load_index_meta(db_dir) if db_dir.exists() else {}
    resolved_collection = (
        collection_name
        or os.getenv("QDRANT_COLLECTION")
        or str(meta.get("collection_name", DEFAULT_COLLECTION_NAME))
    )
    resolved_model = (
        model_name
        or os.getenv("RAG_EMBEDDING_MODEL")
        or str(meta.get("model_name", DEFAULT_EMBEDDING_MODEL))
    )

    try:
        model = _get_embedding_model(resolved_model)
        encode_kwargs: dict[str, Any] = {
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if _uses_e5_prefixes(resolved_model):
            encode_kwargs["prompt"] = "query: "
        query_vector = model.encode(cleaned_query, **encode_kwargs).tolist()

        with _open_qdrant(db_dir) as client:
            if not client.collection_exists(resolved_collection):
                target = qdrant_url or str(db_dir)
                raise VectorStoreUnavailableError(
                    f"Collection '{resolved_collection}' chưa tồn tại trong '{target}'."
                )

            bm25_entry = _get_bm25_index(client, db_dir, resolved_collection, qdrant_url=qdrant_url)
            registry = get_default_registry()
            scope = detect_query_scope(cleaned_query, registry=registry)
            if scope.entity_tags or scope.period.period_type != "unknown":
                logger.info(
                    "Phát hiện ngữ cảnh câu hỏi: entities=%s, period=%s(Q=%s, Y=%s), comparison=%s",
                    scope.entity_tags,
                    scope.period.period_type,
                    scope.period.quarter,
                    scope.period.year,
                    scope.is_comparison,
                )

            # Multi-entity comparison mode: retrieve & rerank each company independently, then interleave
            standard_tags = registry.standard_tags()
            company_tags = [t for t in scope.entity_tags if t not in standard_tags]
            if filter_entity and scope.is_comparison and len(company_tags) >= 2:
                per_entity_k = max(2, math.ceil(top_k / len(company_tags)))
                per_entity_results: list[list[SearchResult]] = []

                for ent in company_tags:
                    ent_files = {c["source_file"] for c in bm25_entry.chunks if ent in c["doc_tags"]}
                    if not ent_files:
                        continue
                    sub_res = _retrieve_and_rerank_subset(
                        client=client,
                        bm25_entry=bm25_entry,
                        collection_name=resolved_collection,
                        cleaned_query=cleaned_query,
                        query_vector=query_vector,
                        allowed_files=ent_files,
                        top_k=per_entity_k,
                        rrf_k=rrf_k,
                        candidate_multiplier=candidate_multiplier,
                        use_rerank=use_rerank,
                        rerank_candidates=max(effective_rerank_candidates // 2, per_entity_k * 3),
                        reranker_model=reranker_model,
                        merge_adjacent_same_page=merge_adjacent_same_page,
                        max_merged_chars=max_merged_chars,
                        scope_mismatch=False,
                        scope_mismatch_reason=None,
                    )
                    if sub_res:
                        per_entity_results.append(sub_res)

                if per_entity_results:
                    # Round-robin interleave so every compared entity gets top slots cleanly
                    interleaved: list[SearchResult] = []
                    seen_ids: set[str] = set()
                    max_len = max(len(lst) for lst in per_entity_results)
                    for idx in range(max_len):
                        # Order entities by their best score at this rank
                        rank_slice = [
                            lst[idx] for lst in per_entity_results if idx < len(lst)
                        ]
                        rank_slice.sort(key=lambda item: (-item["score"], -item["rrf_score"]))
                        for item in rank_slice:
                            if item["chunk_id"] not in seen_ids:
                                seen_ids.add(item["chunk_id"])
                                interleaved.append(item)
                            if len(interleaved) >= top_k:
                                return interleaved
                    return interleaved[:top_k]

            # Standard single-scope retrieval with entity & reporting period isolation
            apply_entity = filter_entity and bool(scope.entity_tags) and not scope.is_comparison
            apply_period = filter_period and (
                scope.period.period_type != "unknown" or scope.period.year is not None
            )

            entity_matched_files: set[str] | None = None
            if apply_entity:
                entity_matched_files = {
                    c["source_file"]
                    for c in bm25_entry.chunks
                    if _matches_entities(c, scope.entity_tags)
                }

            full_matched_files: set[str] = {
                c["source_file"]
                for c in bm25_entry.chunks
                if (not apply_entity or _matches_entities(c, scope.entity_tags))
                and (not apply_period or _matches_period(c, scope.period))
            }

            # Allow annual-end queries ("31/12/YYYY", "cuối năm YYYY", "lũy kế cả năm YYYY")
            # to fall back strictly to Q4/YYYY reports when no dedicated annual report exists
            # for the same entity/scope (never Q1/Q2/Q3).
            if (
                not full_matched_files
                and apply_period
                and scope.period.period_type == "annual"
                and _is_q4_annual_end_query(cleaned_query)
            ):
                q4_period = ReportPeriod(
                    period_type="quarter",
                    quarter=4,
                    year=scope.period.year,
                    covered_years=scope.period.covered_years,
                )
                full_matched_files = {
                    c["source_file"]
                    for c in bm25_entry.chunks
                    if (not apply_entity or _matches_entities(c, scope.entity_tags))
                    and _matches_period(c, q4_period)
                }

            scope_mismatch = False
            scope_mismatch_reason: str | None = None
            allowed_files: set[str] | None = None

            if apply_entity or apply_period:
                if full_matched_files:
                    allowed_files = full_matched_files
                else:
                    scope_mismatch = True
                    available_desc = _describe_available_docs(
                        bm25_entry.chunks,
                        scope.entity_tags if apply_entity else (),
                    )
                    req_parts: list[str] = []
                    if apply_entity:
                        req_parts.append(f"thực thể/chuẩn mực={', '.join(scope.entity_tags)}")
                    if apply_period:
                        if scope.period.period_type == "quarter":
                            q_lbl = f"Q{scope.period.quarter}" if scope.period.quarter else "quý"
                            req_parts.append(f"kỳ báo cáo={q_lbl}/{scope.period.year or '?'}")
                        elif scope.period.period_type == "annual":
                            req_parts.append(f"kỳ báo cáo=năm {scope.period.year or '?'}")
                        elif scope.period.year is not None:
                            req_parts.append(f"năm={scope.period.year}")
                    scope_mismatch_reason = (
                        f"Không có tài liệu khớp điều kiện ({'; '.join(req_parts)}). "
                        f"Tài liệu hiện có: {available_desc}."
                    )
                    logger.info("Phát hiện lệch phạm vi/kỳ báo cáo: %s", scope_mismatch_reason)
                    if entity_matched_files:
                        allowed_files = entity_matched_files

            return _retrieve_and_rerank_subset(
                client=client,
                bm25_entry=bm25_entry,
                collection_name=resolved_collection,
                cleaned_query=cleaned_query,
                query_vector=query_vector,
                allowed_files=allowed_files,
                top_k=top_k,
                rrf_k=rrf_k,
                candidate_multiplier=candidate_multiplier,
                use_rerank=use_rerank,
                rerank_candidates=effective_rerank_candidates,
                reranker_model=reranker_model,
                merge_adjacent_same_page=merge_adjacent_same_page,
                max_merged_chars=max_merged_chars,
                scope_mismatch=scope_mismatch,
                scope_mismatch_reason=scope_mismatch_reason,
                skip_rerank_on_scope_mismatch=skip_rerank_on_scope_mismatch,
            )
    except VectorStoreUnavailableError:
        raise
    except (ConnectionError, TimeoutError, OSError) as exc:
        raise VectorStoreUnavailableError("Không thể kết nối tới cơ sở dữ liệu Qdrant.") from exc
    except Exception as exc:  # noqa: BLE001
        exc_mod = type(exc).__module__ or ""
        if qdrant_url is not None and (exc_mod.startswith("httpx") or exc_mod.startswith("qdrant_client")):
            raise VectorStoreUnavailableError("Qdrant Server gặp lỗi kết nối hoặc phản hồi.") from exc
        raise
    finally:
        rerank_delta = max(0.0, get_active_stage_duration("rerank") - rerank_before)
        retrieval_sec = max(0.0, (time.perf_counter() - search_started) - rerank_delta)
        add_stage_duration("retrieval", retrieval_sec)


def _print_search_results(query: str, results: list[SearchResult], preview_chars: int = 380) -> None:
    divider = "=" * 78
    print(f"\n{divider}")
    print(f"TRUY VẤN: {query}")
    print(divider)
    if not results:
        print("Không tìm thấy kết quả phù hợp.")
        return

    if results[0]["scope_mismatch"]:
        print(f"[CẢNH BÁO LỆCH PHẠM VI/KỲ BÁO CÁO]: {results[0]['scope_mismatch_reason']}")

    for rank, item in enumerate(results, start=1):
        snippet = item["text"].strip()
        if len(snippet) > preview_chars:
            snippet = snippet[:preview_chars].rstrip() + "..."
        score_detail = (
            f"rerank={item['rerank_score']:.4f} | rrf={item['rrf_score']:.6f}"
            if item["rerank_score"] is not None
            else f"rrf={item['rrf_score']:.6f}"
        )
        merged_note = (
            f" (+{len(item['merged_chunk_ids']) - 1} adj)"
            if len(item["merged_chunk_ids"]) > 1
            else ""
        )
        print(
            f"\n[{rank}] chunk_id={item['chunk_id']}{merged_note} | file={item['source_file']} | "
            f"page={item['page']} | period={item['report_period_type']}/{item['report_year']} | "
            f"{score_detail}"
        )
        print("-" * 78)
        print(snippet)
    print(f"\n{divider}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid Search + gộp chunk cùng trang + tách so sánh đa thực thể + Reranking."
    )
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--chunks-path", default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-period-filter", action="store_true")
    parser.add_argument("--no-entity-filter", action="store_true")
    parser.add_argument("--no-merge-same-page", action="store_true")
    parser.add_argument("--rerank-candidates", type=int, default=DEFAULT_RERANK_CANDIDATES)
    parser.add_argument("--query", action="append", dest="queries")
    parser.add_argument("--top-k", type=int, default=DEFAULT_RERANK_TOP_K)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.build and not args.queries:
        print("Hãy truyền --build để lập chỉ mục và/hoặc --query '<câu hỏi>' để tìm kiếm.")
        return 1

    if args.build:
        build_index(
            chunks_path=args.chunks_path,
            db_path=args.db_path,
            model_name=args.model,
        )

    for query in args.queries or []:
        results = search(
            query=query,
            top_k=args.top_k,
            db_path=args.db_path,
            use_rerank=not args.no_rerank,
            rerank_candidates=args.rerank_candidates,
            reranker_model=args.reranker_model,
            filter_period=not args.no_period_filter,
            filter_entity=not args.no_entity_filter,
            merge_adjacent_same_page=not args.no_merge_same_page,
        )
        _print_search_results(query, results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
