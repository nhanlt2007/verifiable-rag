"""Offline tests for GĐ1 manifest-based incremental ingestion and health corpus_signature.

All tests use ``tmp_path`` + Qdrant in-memory (``:memory:``) + stub parser/embedder
and NEVER read, write, or delete ``data/qdrant_db/``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from src.api import app as api_module
from src.api.security import SlidingWindowRateLimiter
from src.generation.answer_generator import GuardrailConfig
from src.ingestion.incremental_ingest import (
    MANIFEST_SCHEMA_VERSION,
    IngestionLockError,
    OCRIngestionError,
    PdfTextLayerInfo,
    acquire_ingest_lock,
    adopt_existing_index,
    compute_corpus_signature,
    compute_entities_hash,
    incremental_ingest,
    print_ingest_summary,
    sha256_file_stream,
)
from src.retrieval.hybrid_search import _chunk_point_id


class _SpyQdrantClient:
    """Thin proxy around an in-memory ``QdrantClient`` that counts mutating calls."""

    def __init__(self) -> None:
        self._inner = QdrantClient(":memory:")
        self.upsert_calls = 0
        self.delete_calls = 0
        self.create_collection_calls = 0
        self.delete_collection_calls = 0

    def reset_counters(self) -> None:
        self.upsert_calls = 0
        self.delete_calls = 0
        self.create_collection_calls = 0
        self.delete_collection_calls = 0

    def upsert(self, *args: Any, **kwargs: Any) -> Any:
        self.upsert_calls += 1
        return self._inner.upsert(*args, **kwargs)

    def delete(self, *args: Any, **kwargs: Any) -> Any:
        self.delete_calls += 1
        return self._inner.delete(*args, **kwargs)

    def create_collection(self, *args: Any, **kwargs: Any) -> Any:
        self.create_collection_calls += 1
        return self._inner.create_collection(*args, **kwargs)

    def delete_collection(self, *args: Any, **kwargs: Any) -> Any:
        self.delete_collection_calls += 1
        return self._inner.delete_collection(*args, **kwargs)

    def snapshot(self, collection_name: str) -> dict[str, dict[str, Any]]:
        if not self._inner.collection_exists(collection_name):
            return {}
        records, _ = self._inner.scroll(
            collection_name=collection_name,
            limit=500,
            with_payload=True,
            with_vectors=True,
        )
        return {
            str(rec.id): {
                "payload": dict(rec.payload or {}),
                "vector": list(rec.vector) if isinstance(rec.vector, list) else rec.vector,
            }
            for rec in records
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _make_stub_embedder(dim: int = 4) -> tuple[Any, list[int]]:
    calls: list[int] = []

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        calls.append(len(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [round(((digest[i % len(digest)] / 255.0) * 2.0) - 1.0, 4) for i in range(dim)]
            vectors.append(vec)
        return vectors

    return _embed, calls


def _make_stub_parser() -> tuple[Any, list[str]]:
    calls: list[str] = []

    def _parse(pdf_path: Path) -> list[tuple[int, str]]:
        calls.append(pdf_path.name)
        body = pdf_path.read_text(encoding="utf-8")
        # Split pseudo-pages using "---PAGE---" marker in test fixtures
        pages = [seg.strip() for seg in body.split("---PAGE---") if seg.strip()]
        return [(idx, page_md) for idx, page_md in enumerate(pages, start=1)]

    return _parse, calls


def _write_entities_yaml(path: Path, extra_alias: str = "MWG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"entities:\n"
        f"  mwg:\n"
        f"    display_name: Thế Giới Di Động\n"
        f"    aliases:\n"
        f"      - {extra_alias}\n"
        f"      - Thế Giới Di Động\n",
        encoding="utf-8",
    )


def test_consecutive_runs_all_skipped_and_qdrant_unchanged(tmp_path: Path) -> None:
    """Gate 1(a): second consecutive run skips all files and performs zero Qdrant mutations."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)

    (raw_dir / "MWG_Q1_2024.pdf").write_text(
        "# Báo cáo tài chính quý 1 năm 2024 - MWG\n"
        "| Chỉ tiêu | 31/03/2024 |\n|---|---|\n| Tổng tài sản | 60.000.000 |\n",
        encoding="utf-8",
    )
    (raw_dir / "FPT_2024.pdf").write_text(
        "# Báo cáo tài chính hợp nhất năm 2024 - Công ty TNHH FPT IS\n"
        "| Chỉ tiêu | 31/12/2024 |\n|---|---|\n| Nợ dài hạn | 89.829.559.000 |\n",
        encoding="utf-8",
    )

    spy_qdrant = _SpyQdrantClient()
    parser_fn, parse_calls = _make_stub_parser()
    embedder_fn, embed_calls = _make_stub_embedder(dim=4)
    collection = "test_financial_chunks"

    run1 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        db_path=tmp_path / "qdrant_unused",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="test/e5-stub",
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )

    assert sorted(run1.added) == ["FPT_2024.pdf", "MWG_Q1_2024.pdf"]
    assert run1.updated == []
    assert run1.skipped == []
    assert run1.deleted == []
    assert run1.qdrant_mutated is True
    assert run1.total_chunks == 2
    assert manifest_path.exists()

    # Validate manifest schema and per-file metadata fields
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest_data["corpus_signature"] == run1.corpus_signature
    mwg_entry = manifest_data["files"]["MWG_Q1_2024.pdf"]
    assert mwg_entry["sha256"] == sha256_file_stream(raw_dir / "MWG_Q1_2024.pdf")
    assert mwg_entry["size"] == (raw_dir / "MWG_Q1_2024.pdf").stat().st_size
    assert mwg_entry["parser_version"].startswith("1.0+")
    assert mwg_entry["entities_hash"] == compute_entities_hash(entities_path)
    assert mwg_entry["embed_model"] == "test/e5-stub"
    assert mwg_entry["chunk_params"] == {"chunk_size": 1200, "chunk_overlap": 150}
    assert mwg_entry["chunk_ids"] == ["MWG_Q1_2024_chunk_0001"]
    assert mwg_entry["status"] == "indexed"

    # Validate Qdrant point ID & payload schema matches existing hybrid_search contract
    snap_after_run1 = spy_qdrant.snapshot(collection)
    expected_pid = _chunk_point_id("MWG_Q1_2024_chunk_0001")
    assert expected_pid in snap_after_run1
    mwg_payload = snap_after_run1[expected_pid]["payload"]
    required_payload_keys = {
        "chunk_id",
        "source_file",
        "page",
        "char_count",
        "text",
        "company",
        "period",
        "standard",
        "unit",
        "report_period_type",
        "report_quarter",
        "report_year",
        "covered_years",
        "doc_tags",
    }
    assert required_payload_keys.issubset(mwg_payload.keys())
    assert mwg_payload["chunk_id"] == "MWG_Q1_2024_chunk_0001"
    assert mwg_payload["source_file"] == "MWG_Q1_2024.pdf"

    # Second consecutive run: everything skipped, zero mutations to Qdrant or manifest
    manifest_bytes_before = manifest_path.read_bytes()
    spy_qdrant.reset_counters()
    parse_calls.clear()
    embed_calls.clear()

    run2 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        db_path=tmp_path / "qdrant_unused",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="test/e5-stub",
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )

    assert run2.added == []
    assert run2.updated == []
    assert run2.deleted == []
    assert sorted(run2.skipped) == ["FPT_2024.pdf", "MWG_Q1_2024.pdf"]
    assert run2.total_chunks == 2
    assert run2.corpus_signature == run1.corpus_signature
    assert run2.qdrant_mutated is False
    assert run2.manifest_updated is False
    assert parse_calls == []
    assert embed_calls == []
    assert spy_qdrant.upsert_calls == 0
    assert spy_qdrant.delete_calls == 0
    assert spy_qdrant.snapshot(collection) == snap_after_run1
    assert manifest_path.read_bytes() == manifest_bytes_before


def test_four_incremental_cases_unchanged_added_updated_deleted(tmp_path: Path) -> None:
    """Gate 1(b): offline verification of unchanged, added, updated, and deleted files."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)

    unchanged_pdf = raw_dir / "unchanged.pdf"
    modified_pdf = raw_dir / "modified.pdf"
    removed_pdf = raw_dir / "removed.pdf"

    unchanged_pdf.write_text("Báo cáo tài chính năm 2024 không đổi.", encoding="utf-8")
    modified_pdf.write_text(
        "Trang 1 bản cũ: Doanh thu 100.000 VND.\n---PAGE---\nTrang 2 bản cũ: Lợi nhuận 20.000 VND.",
        encoding="utf-8",
    )
    removed_pdf.write_text("Tài liệu sẽ bị gỡ khỏi thư mục.", encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, parse_calls = _make_stub_parser()
    embedder_fn, embed_calls = _make_stub_embedder(dim=4)
    collection = "test_four_cases"

    # Initial ingest: 3 files (1 + 2 + 1 = 4 chunks)
    r1 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="test/embed-v1",
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert r1.total_chunks == 4
    snap1 = spy_qdrant.snapshot(collection)
    assert _chunk_point_id("modified_chunk_0002") in snap1
    assert _chunk_point_id("removed_chunk_0001") in snap1

    # Mutate raw_dir: keep unchanged.pdf, edit modified.pdf (now only 1 page -> 1 chunk),
    # add added.pdf, and remove removed.pdf
    modified_pdf.write_text("Trang 1 bản MỚI: Doanh thu 999.000 VND.", encoding="utf-8")
    added_pdf = raw_dir / "added.pdf"
    added_pdf.write_text("Tài liệu mới thêm năm 2024: Tài sản 500.000 VND.", encoding="utf-8")
    removed_pdf.unlink()

    parse_calls.clear()
    embed_calls.clear()
    spy_qdrant.reset_counters()

    # Run 2 without --prune: unchanged skipped, added added, modified updated (stale chunk_0002 deleted),
    # removed detected in unpruned_deleted but NOT deleted from Qdrant yet
    r2 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="test/embed-v1",
        prune=False,
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )

    assert r2.skipped == ["unchanged.pdf"]
    assert r2.added == ["added.pdf"]
    assert r2.updated == ["modified.pdf"]
    assert r2.deleted == []
    assert r2.unpruned_deleted == ["removed.pdf"]
    assert sorted(parse_calls) == ["added.pdf", "modified.pdf"]
    assert spy_qdrant.delete_calls == 1  # deleted old modified.pdf chunks before upsert

    snap2 = spy_qdrant.snapshot(collection)
    assert _chunk_point_id("unchanged_chunk_0001") in snap2
    assert _chunk_point_id("added_chunk_0001") in snap2
    assert _chunk_point_id("modified_chunk_0001") in snap2
    assert "999.000" in snap2[_chunk_point_id("modified_chunk_0001")]["payload"]["text"]
    # Old stale second chunk of modified.pdf MUST be gone
    assert _chunk_point_id("modified_chunk_0002") not in snap2
    # removed.pdf still present until --prune is requested
    assert _chunk_point_id("removed_chunk_0001") in snap2

    # Run 3 WITH --prune: removes deleted file from Qdrant, manifest, and chunks.json without re-parsing
    parse_calls.clear()
    embed_calls.clear()
    spy_qdrant.reset_counters()

    r3 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="test/embed-v1",
        prune=True,
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )

    assert r3.added == []
    assert r3.updated == []
    assert sorted(r3.skipped) == ["added.pdf", "modified.pdf", "unchanged.pdf"]
    assert r3.deleted == ["removed.pdf"]
    assert r3.unpruned_deleted == []
    assert r3.total_chunks == 3
    assert parse_calls == []
    assert embed_calls == []
    assert spy_qdrant.delete_calls == 1
    assert spy_qdrant.upsert_calls == 0

    snap3 = spy_qdrant.snapshot(collection)
    assert len(snap3) == 3
    assert _chunk_point_id("removed_chunk_0001") not in snap3
    assert r3.corpus_signature != r1.corpus_signature

    chunks_on_disk = json.loads(chunks_path.read_text(encoding="utf-8"))
    assert {c["source_file"] for c in chunks_on_disk} == {
        "unchanged.pdf",
        "modified.pdf",
        "added.pdf",
    }


def test_config_changes_and_force_trigger_reingest(tmp_path: Path) -> None:
    """Changing embed_model, chunk params, parser_version, or --force forces re-ingest."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)

    long_doc = "\n\n".join(f"Đoạn báo cáo tài chính số {i}: doanh thu {i}.000.000 VND." for i in range(1, 25))
    (raw_dir / "report.pdf").write_text(long_doc, encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, _ = _make_stub_parser()
    embedder_v1, _ = _make_stub_embedder(dim=4)
    embedder_v2, _ = _make_stub_embedder(dim=8)
    collection = "test_reingest_triggers"

    r1 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="model-v1",
        chunk_size=1200,
        chunk_overlap=150,
        parser_fn=parser_fn,
        embedder_fn=embedder_v1,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        parser_version_override="1.0+aaaa1111",
    )
    assert r1.added == ["report.pdf"]

    # 1. Change embed_model (and vector dimension 4 -> 8)
    r_model = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="model-v2",
        chunk_size=1200,
        chunk_overlap=150,
        parser_fn=parser_fn,
        embedder_fn=embedder_v2,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        parser_version_override="1.0+aaaa1111",
    )
    assert r_model.updated == ["report.pdf"]
    assert r_model.corpus_signature != r1.corpus_signature
    snap_v2 = spy_qdrant.snapshot(collection)
    assert all(len(entry["vector"]) == 8 for entry in snap_v2.values())

    # 2. Change chunk_size -> more chunks produced and old chunks replaced cleanly
    r_chunk = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="model-v2",
        chunk_size=300,
        chunk_overlap=50,
        parser_fn=parser_fn,
        embedder_fn=embedder_v2,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        parser_version_override="1.0+aaaa1111",
    )
    assert r_chunk.updated == ["report.pdf"]
    assert r_chunk.total_chunks > r_model.total_chunks
    assert len(spy_qdrant.snapshot(collection)) == r_chunk.total_chunks

    # 3. Change parser_version -> forces re-ingest
    r_parser = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="model-v2",
        chunk_size=300,
        chunk_overlap=50,
        parser_fn=parser_fn,
        embedder_fn=embedder_v2,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        parser_version_override="1.0+bbbb2222",
    )
    assert r_parser.updated == ["report.pdf"]

    # 4. --force re-ingests unchanged files
    r_force = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="model-v2",
        chunk_size=300,
        chunk_overlap=50,
        force=True,
        parser_fn=parser_fn,
        embedder_fn=embedder_v2,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        parser_version_override="1.0+bbbb2222",
    )
    assert r_force.updated == ["report.pdf"]


def test_dry_run_and_file_lock_and_summary_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --dry-run makes zero mutations, file lock blocks concurrent runs, and stats print cleanly."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)
    (raw_dir / "a.pdf").write_text("Báo cáo tài chính A năm 2024.", encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, parse_calls = _make_stub_parser()
    embedder_fn, embed_calls = _make_stub_embedder(dim=4)
    collection = "test_dry_lock"

    # Dry-run on fresh directory: reports planned addition, creates nothing
    dry = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        dry_run=True,
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert dry.dry_run is True
    assert dry.added == ["a.pdf"]
    assert dry.qdrant_mutated is False
    assert not manifest_path.exists()
    assert parse_calls == []
    assert embed_calls == []
    assert spy_qdrant.upsert_calls == 0

    print_ingest_summary(dry)
    captured = capsys.readouterr().out
    assert "added=1" in captured
    assert "updated=0" in captured
    assert "skipped=0" in captured
    assert "deleted=0" in captured
    assert "total_chunks=0" in captured
    assert f"corpus_signature={dry.corpus_signature}" in captured

    # File lock blocks a second overlapping ingestion attempt
    lock_path = manifest_path.parent / f"{manifest_path.name}.lock"
    with acquire_ingest_lock(lock_path):
        with pytest.raises(IngestionLockError):
            incremental_ingest(
                raw_dir=raw_dir,
                chunks_path=tmp_path / "chunks.json",
                manifest_path=manifest_path,
                entities_config_path=entities_path,
                collection_name=collection,
                parser_fn=parser_fn,
                embedder_fn=embedder_fn,
                qdrant_client=spy_qdrant,  # type: ignore[arg-type]
            )


def test_health_exposes_corpus_signature_and_fails_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health returns corpus_signature from manifest and fails open if manifest is absent/corrupt."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)
    pdf_file = raw_dir / "doc.pdf"
    pdf_file.write_text("Báo cáo tài chính năm 2024.", encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, _ = _make_stub_parser()
    embedder_fn, _ = _make_stub_embedder(dim=4)

    summary = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=tmp_path / "chunks.json",
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name="test_health_col",
        embed_model="test/model",
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )

    expected_sig = compute_corpus_signature(
        [sha256_file_stream(pdf_file)],
        compute_entities_hash(entities_path),
        "test/model",
    )
    assert summary.corpus_signature == expected_sig

    monkeypatch.setattr(api_module, "_read_qdrant_chunk_count", lambda *a, **kw: 12)
    old_state = getattr(api_module.app.state, "rag", None)
    try:
        api_module.app.state.rag = api_module._AppRuntimeState(
            db_path=str(tmp_path / "unused_db"),
            collection_name="test_health_col",
            embedding_model="test/model",
            reranker_model="test/reranker",
            llm_provider="gemini",
            llm_model="gemini-2.5-flash",
            base_config=GuardrailConfig(),
            log_path=tmp_path / "api_calls.jsonl",
            api_key=None,
            rate_limiter=SlidingWindowRateLimiter(max_requests=30),
            manifest_path=manifest_path,
        )
        client = TestClient(api_module.app)

        # 1. Valid manifest -> returns exact corpus_signature and preserves all existing fields
        resp_ok = client.get("/health")
        assert resp_ok.status_code == 200
        body = resp_ok.json()
        assert body["status"] == "ok"
        assert body["total_chunks"] == 12
        assert body["corpus_signature"] == expected_sig
        assert "components" in body

        # 2. Missing manifest -> fail-open (HTTP 200, corpus_signature=None)
        api_module.app.state.rag.manifest_path = tmp_path / "does_not_exist.json"
        resp_missing = client.get("/health")
        assert resp_missing.status_code == 200
        assert resp_missing.json()["corpus_signature"] is None

        # 3. Corrupted manifest JSON -> fail-open (HTTP 200, corpus_signature=None, never 500)
        corrupt_manifest = tmp_path / "corrupt_manifest.json"
        corrupt_manifest.write_text("{not valid json", encoding="utf-8")
        api_module.app.state.rag.manifest_path = corrupt_manifest
        resp_corrupt = client.get("/health")
        assert resp_corrupt.status_code == 200
        assert resp_corrupt.json()["corpus_signature"] is None
    finally:
        if old_state is None:
            if hasattr(api_module.app.state, "rag"):
                delattr(api_module.app.state, "rag")
        else:
            api_module.app.state.rag = old_state


def test_adopt_existing_builds_manifest_and_next_ingest_skips_all(tmp_path: Path) -> None:
    """--adopt-existing captures an existing Qdrant + chunks.json corpus without reparsing or re-embedding."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)

    (raw_dir / "corp_a.pdf").write_text("Báo cáo A năm 2024: Doanh thu 100.000.", encoding="utf-8")
    (raw_dir / "corp_b.pdf").write_text(
        "Trang 1 B\n---PAGE---\nTrang 2 B",
        encoding="utf-8",
    )

    spy_qdrant = _SpyQdrantClient()
    parser_fn, parse_calls = _make_stub_parser()
    embedder_fn, embed_calls = _make_stub_embedder(dim=4)
    collection = "test_adopt_col"

    # Seed an existing index + chunks.json, then delete the manifest to simulate pre-GĐ1 repo state
    seed = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="intfloat/multilingual-e5-base",
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    manifest_path.unlink()
    assert not manifest_path.exists()
    snap_before_adopt = spy_qdrant.snapshot(collection)

    spy_qdrant.reset_counters()
    parse_calls.clear()
    embed_calls.clear()

    # Adopt existing index without touching parser/embedder or mutating Qdrant
    adopted = adopt_existing_index(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="intfloat/multilingual-e5-base",
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert sorted(adopted.adopted) == ["corp_a.pdf", "corp_b.pdf"]
    assert adopted.total_chunks == 3
    assert adopted.qdrant_mutated is False
    assert adopted.manifest_updated is True
    assert adopted.corpus_signature == seed.corpus_signature
    assert spy_qdrant.upsert_calls == 0
    assert spy_qdrant.delete_calls == 0
    assert manifest_path.exists()

    # Follow-up default incremental_ingest must skip 100% with zero parser/embedder/Qdrant mutations
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Parser/embedder must NOT be called after --adopt-existing")

    followup = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        embed_model="intfloat/multilingual-e5-base",
        parser_fn=_fail_if_called,
        embedder_fn=_fail_if_called,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert followup.added == []
    assert followup.updated == []
    assert followup.deleted == []
    assert sorted(followup.skipped) == ["corp_a.pdf", "corp_b.pdf"]
    assert followup.total_chunks == 3
    assert followup.qdrant_mutated is False
    assert spy_qdrant.upsert_calls == 0
    assert spy_qdrant.delete_calls == 0
    assert spy_qdrant.snapshot(collection) == snap_before_adopt


def test_adopt_existing_rejects_qdrant_chunks_json_mismatch(tmp_path: Path) -> None:
    """--adopt-existing fails fast if chunks.json disagrees with Qdrant index chunk_ids."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)
    (raw_dir / "doc.pdf").write_text("Nội dung báo cáo năm 2024.", encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, _ = _make_stub_parser()
    embedder_fn, _ = _make_stub_embedder(dim=4)
    collection = "test_adopt_mismatch"

    incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    manifest_path.unlink()

    # Corrupt chunks.json so it no longer matches Qdrant chunk_ids
    chunks_path.write_text(
        json.dumps([{"chunk_id": "doc_chunk_9999", "source_file": "doc.pdf", "page": 1}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Lệch chunk_ids"):
        adopt_existing_index(
            raw_dir=raw_dir,
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            entities_config_path=entities_path,
            collection_name=collection,
            qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        )
    assert not manifest_path.exists()


def test_manifest_records_page_count_and_chunks_per_page(tmp_path: Path) -> None:
    """Both incremental_ingest and --adopt-existing persist page_count & chunks_per_page in manifest."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)

    long_page1 = "\n\n".join(f"Dòng tài chính trang 1 mục {i}: giá trị {i}00.000 VND." for i in range(1, 20))
    long_page2 = "\n\n".join(f"Dòng tài chính trang 2 mục {i}: giá trị {i}50.000 VND." for i in range(1, 10))
    (raw_dir / "multi_page.pdf").write_text(f"{long_page1}\n---PAGE---\n{long_page2}", encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, _ = _make_stub_parser()
    embedder_fn, _ = _make_stub_embedder(dim=4)
    collection = "test_page_stats"

    incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        chunk_size=300,
        chunk_overlap=50,
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )

    m1 = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = m1["files"]["multi_page.pdf"]
    assert entry["page_count"] == 2
    assert isinstance(entry["chunks_per_page"], dict)
    assert set(entry["chunks_per_page"].keys()) == {"1", "2"}
    assert sum(entry["chunks_per_page"].values()) == len(entry["chunk_ids"])
    assert entry["avg_chunks_per_page"] == round(len(entry["chunk_ids"]) / 2, 2)

    # Re-create manifest via --adopt-existing and verify identical per-page statistics
    manifest_path.unlink()
    adopt_existing_index(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        chunk_size=300,
        chunk_overlap=50,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    m2 = json.loads(manifest_path.read_text(encoding="utf-8"))
    adopted_entry = m2["files"]["multi_page.pdf"]
    assert adopted_entry["page_count"] == entry["page_count"]
    assert adopted_entry["chunks_per_page"] == entry["chunks_per_page"]
    assert adopted_entry["avg_chunks_per_page"] == entry["avg_chunks_per_page"]


def test_ocr_guardrail_blocks_low_chunks_on_scanned_pdf_without_mutating_manifest_or_qdrant(
    tmp_path: Path,
) -> None:
    """Scanned PDF yielding < 2 chunks/page stops with OCRIngestionError and writes nothing for that file."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)

    # First index one healthy native-text PDF so we verify existing state stays untouched on later OCR failure
    (raw_dir / "healthy_text.pdf").write_text("Báo cáo tài chính text gốc năm 2024.", encoding="utf-8")
    spy_qdrant = _SpyQdrantClient()
    parser_fn, _ = _make_stub_parser()
    embedder_fn, _ = _make_stub_embedder(dim=4)
    collection = "test_ocr_guardrail"

    incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        parser_fn=parser_fn,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    manifest_before = manifest_path.read_bytes()
    qdrant_before = spy_qdrant.snapshot(collection)

    # Add a 10-page scanned PDF (weak text layer), with parser stub returning only 2 tiny chunks (0.20 chunks/page < 2.0)
    scanned_pdf = raw_dir / "scanned_broken_ocr.pdf"
    scanned_pdf.write_text("dummy scan bytes", encoding="utf-8")

    def _low_chunk_parser(path: Path) -> list[tuple[int, str]]:
        return [(1, "Header mờ trang 1"), (2, "Header mờ trang 2")]

    def _scan_inspector(path: Path) -> PdfTextLayerInfo:
        if path.name == "scanned_broken_ocr.pdf":
            return PdfTextLayerInfo(
                page_count=10,
                avg_native_chars_per_page=0.0,
                is_weak_text_layer=True,
            )
        return PdfTextLayerInfo(page_count=1, avg_native_chars_per_page=1500.0, is_weak_text_layer=False)

    spy_qdrant.reset_counters()
    with pytest.raises(OCRIngestionError, match="scanned_broken_ocr.pdf"):
        incremental_ingest(
            raw_dir=raw_dir,
            chunks_path=chunks_path,
            manifest_path=manifest_path,
            entities_config_path=entities_path,
            collection_name=collection,
            parser_fn=_low_chunk_parser,
            embedder_fn=embedder_fn,
            qdrant_client=spy_qdrant,  # type: ignore[arg-type]
            pdf_inspector_fn=_scan_inspector,
            min_chunks_per_page_scan=2.0,
        )

    # Manifest and Qdrant must NOT have been modified for the blocked scanned file
    assert manifest_path.read_bytes() == manifest_before
    assert "scanned_broken_ocr.pdf" not in json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    assert spy_qdrant.upsert_calls == 0
    assert spy_qdrant.delete_calls == 0
    assert spy_qdrant.snapshot(collection) == qdrant_before

    # When OCR produces healthy density (>= 2.0 chunks/page), the scanned PDF ingests cleanly
    dense_page = "\n\n".join(f"Chỉ tiêu kế toán mục {i}: {i}.500.000 VND." for i in range(1, 20))

    def _healthy_scan_parser(path: Path) -> list[tuple[int, str]]:
        return [(1, dense_page), (2, dense_page)]

    def _two_page_scan_inspector(path: Path) -> PdfTextLayerInfo:
        return PdfTextLayerInfo(page_count=2, avg_native_chars_per_page=0.0, is_weak_text_layer=True)

    ok_res = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        chunk_size=300,
        chunk_overlap=50,
        parser_fn=_healthy_scan_parser,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
        pdf_inspector_fn=_two_page_scan_inspector,
        min_chunks_per_page_scan=2.0,
    )
    assert ok_res.added == ["scanned_broken_ocr.pdf"]
    m_after = json.loads(manifest_path.read_text(encoding="utf-8"))
    scan_entry = m_after["files"]["scanned_broken_ocr.pdf"]
    assert scan_entry["page_count"] == 2
    assert scan_entry["avg_chunks_per_page"] >= 2.0


def test_ocr_guardrail_blocks_when_ocr_engine_unavailable(tmp_path: Path) -> None:
    """Unavailable OCR engine stops ingestion immediately with zero manifest or Qdrant writes."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    _write_entities_yaml(entities_path)
    (raw_dir / "doc.pdf").write_text("Nội dung tài liệu.", encoding="utf-8")

    spy_qdrant = _SpyQdrantClient()
    parser_fn, parse_calls = _make_stub_parser()
    embedder_fn, embed_calls = _make_stub_embedder(dim=4)

    with pytest.raises(OCRIngestionError, match="OCR engine không khả dụng"):
        incremental_ingest(
            raw_dir=raw_dir,
            chunks_path=tmp_path / "chunks.json",
            manifest_path=manifest_path,
            entities_config_path=entities_path,
            collection_name="test_ocr_missing",
            enable_ocr=True,
            parser_fn=parser_fn,
            embedder_fn=embedder_fn,
            qdrant_client=spy_qdrant,  # type: ignore[arg-type]
            ocr_health_check_fn=lambda: (False, "ocrmac not available"),
        )

    assert parse_calls == []
    assert embed_calls == []
    assert not manifest_path.exists()
    assert spy_qdrant.upsert_calls == 0
    assert spy_qdrant.snapshot("test_ocr_missing") == {}


def _dmn_sample_pages() -> list[tuple[int, str]]:
    return [
        (
            1,
            "## CÔNG TY CP DOMENAL CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n\n"
            "Mã cổ phiếu: DMN\nĐộc Lập - Tự Do - Hạnh Phúc\n"
            "Đồng Tháp, ngày 31 tháng 03 năm 2025\n"
            "## CÔNG BỐ THÔNG TIN ĐỊNH KỲ BÁO CÁO TÀI CHÍNH HỢP NHẤT KIỂM TOÁN NĂM 2024\n",
        ),
        (
            3,
            "## CÔNG TY CỔ PHẦN DOMENAL\n"
            "Báo cáo tài chính hợp nhất đã được kiểm toán cho năm tài chính kết thúc ngày 31 tháng 12 năm 2024\n",
        ),
        (
            8,
            "## Ý kiến của Kiểm toán viên\n"
            "Báo cáo tài chính hợp nhất phù hợp với chuẩn mực kế toán, chế độ kế toán doanh nghiệp Việt Nam.\n",
        ),
        (
            10,
            "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
            "| CHỈ TIÊU | Mã số | 31/12/2024 VND | 01/01/2024 VND |\n"
            "| --- | --- | --- | --- |\n"
            "| TỔNG CỘNG TÀI SẢN | 270 | 578.048.648.348 | 622.276.892.611 |\n",
        ),
        (
            14,
            "## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\n"
            "| CHỈ TIÊU | Mã số | Năm 2024 VND | Năm 2023 VND |\n"
            "| --- | --- | --- | --- |\n"
            "| Doanh thu thuần | 10 | 804.254.065.280 | 718.844.770.881 |\n",
        ),
    ]


def test_dmn_metadata_resolution_with_yaml_sync_cleans_company_standard_and_period(
    tmp_path: Path,
) -> None:
    """DMN ingestion syncs clean company, VAS standard, annual 2024 period, and single dmn tag."""
    from src.ingestion.incremental_ingest import build_enriched_chunks_for_file
    from src.retrieval.entity_registry import EntityRegistry

    entities_path = tmp_path / "entities.yaml"
    entities_path.write_text(
        """entities:
  dmn:
    display_name: "Công ty Cổ phần Domenal (DMN)"
    period: "Năm 2024"
    standard: "VAS"
    unit: "VND"
    aliases:
      - "DMN"
      - "Domenal"
      - "Công ty CP Domenal"
      - "Công ty Cổ phần Domenal"
""",
        encoding="utf-8",
    )
    registry = EntityRegistry()
    registry.load_yaml(entities_path)

    pdf_path = tmp_path / "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"
    raw_records, payloads = build_enriched_chunks_for_file(
        pdf_path,
        _dmn_sample_pages(),
        registry=registry,
        entities_config_path=entities_path,
    )

    assert len(raw_records) == len(payloads) >= 5
    for rec in raw_records:
        assert rec["company"] == "Công ty Cổ phần Domenal (DMN)"
        assert "CỘNG HÒA XÃ HỘI" not in rec["company"].upper()
        assert rec["standard"] == "VAS"
        assert rec["period"] == "Năm 2024"
        assert rec["unit"] == "VND"

    for payload in payloads:
        assert payload["company"] == "Công ty Cổ phần Domenal (DMN)"
        assert payload["standard"] == "VAS"
        assert payload["report_period_type"] == "annual"
        assert payload["report_year"] == 2024
        assert payload["report_quarter"] is None
        assert payload["covered_years"] == [2023, 2024]
        assert payload["doc_tags"] == ["dmn"]


def test_dmn_cover_letter_fallback_without_yaml_still_resolves_clean_vas_annual(
    tmp_path: Path,
) -> None:
    """Even without YAML metadata override, CBTT cover motto and March signing date do not corrupt DMN."""
    from src.ingestion.incremental_ingest import build_enriched_chunks_for_file

    pdf_path = tmp_path / "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"
    raw_records, payloads = build_enriched_chunks_for_file(
        pdf_path,
        _dmn_sample_pages(),
        entities_config_path=tmp_path / "missing_entities.yaml",
    )

    assert raw_records[0]["company"] == "CÔNG TY CP DOMENAL"
    assert "CỘNG HÒA XÃ HỘI" not in raw_records[0]["company"].upper()
    assert raw_records[0]["standard"] == "VAS"
    assert payloads[0]["report_period_type"] == "annual"
    assert payloads[0]["report_year"] == 2024
    assert payloads[0]["report_quarter"] is None
    assert payloads[0]["covered_years"] == [2023, 2024]


def test_incremental_ingest_updates_only_dmn_when_yaml_metadata_added(
    tmp_path: Path,
) -> None:
    """Adding metadata overrides for dmn in entities.yaml updates ONLY DMN and skips untouched PDFs."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_path = tmp_path / "config" / "entities.yaml"
    entities_path.parent.mkdir(parents=True, exist_ok=True)
    entities_path.write_text(
        """entities:
  mwg:
    display_name: "MWG"
    aliases: ["MWG", "Thế Giới Di Động"]
  dmn:
    display_name: "Công ty Cổ phần Domenal (DMN)"
    aliases: ["DMN", "Domenal"]
""",
        encoding="utf-8",
    )

    (raw_dir / "MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf").write_bytes(b"%PDF-1.4 mwg")
    (raw_dir / "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf").write_bytes(b"%PDF-1.7 dmn")

    parse_calls: list[str] = []

    def _parser(pdf_path: Path) -> list[tuple[int, str]]:
        parse_calls.append(pdf_path.name)
        if pdf_path.name.startswith("DMN"):
            return _dmn_sample_pages()
        return [(1, "BCTC Hợp nhất Quý 1 năm 2024 Thế Giới Di Động (MWG). Đơn vị tính: VND.")]

    embedder_fn, _ = _make_stub_embedder(dim=4)
    spy_qdrant = _SpyQdrantClient()
    collection = "test_dmn_targeted_update"

    # Initial ingest indexes both files
    r1 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        parser_fn=_parser,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert sorted(r1.added) == [
        "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf",
        "MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf",
    ]
    parse_calls.clear()

    # Now declare explicit metadata for DMN only in entities.yaml
    entities_path.write_text(
        """entities:
  mwg:
    display_name: "MWG"
    aliases: ["MWG", "Thế Giới Di Động"]
  dmn:
    display_name: "Công ty Cổ phần Domenal (DMN)"
    period: "Năm 2024"
    standard: "VAS"
    unit: "VND"
    aliases: ["DMN", "Domenal"]
""",
        encoding="utf-8",
    )

    r2 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        parser_fn=_parser,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert r2.updated == ["DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"]
    assert r2.skipped == ["MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf"]
    assert parse_calls == ["DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"]

    # Verify Qdrant payload for DMN is clean
    dmn_payloads = [
        pt["payload"]
        for pt in spy_qdrant.snapshot(collection).values()
        if pt["payload"]["source_file"] == "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"
    ]
    assert dmn_payloads
    assert all(p["company"] == "Công ty Cổ phần Domenal (DMN)" for p in dmn_payloads)
    assert all(p["standard"] == "VAS" for p in dmn_payloads)
    assert all(p["report_period_type"] == "annual" for p in dmn_payloads)
    assert all(p["report_quarter"] is None for p in dmn_payloads)
    assert all(p["report_year"] == 2024 for p in dmn_payloads)
    assert all(p["doc_tags"] == ["dmn"] for p in dmn_payloads)

    # Third consecutive run skips both files (idempotent)
    parse_calls.clear()
    r3 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_path,
        collection_name=collection,
        parser_fn=_parser,
        embedder_fn=embedder_fn,
        qdrant_client=spy_qdrant,  # type: ignore[arg-type]
    )
    assert r3.added == [] and r3.updated == []
    assert len(r3.skipped) == 2
    assert parse_calls == []



