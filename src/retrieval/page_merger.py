"""Same-page chunk merging, Markdown table compaction & long-table total-row prioritization.

Provides pure helpers used by ``src.retrieval.hybrid_search`` to reconstruct coherent
financial statement tables across chunks on the same page while respecting character budgets.
"""

from __future__ import annotations

import re

from src.retrieval.scope_parser import (
    _TOTAL_ROW_QUERY_RE,
    _TOTAL_ROW_TEXT_RE,
    ChunkPayload,
    _normalize_text,
    tokenize_vi,
)

DEFAULT_MAX_MERGED_CHARS = 4500

_CHUNK_NUM_RE = re.compile(r"_chunk_(\d+)$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")


def _chunk_sort_key(chunk: ChunkPayload) -> tuple[str, int, int, str]:
    m = _CHUNK_NUM_RE.search(chunk["chunk_id"])
    num = int(m.group(1)) if m else 0
    return (chunk["source_file"], chunk["page"], num, chunk["chunk_id"])


def _compact_markdown_line(line: str) -> str:
    """Compact redundant Markdown table cell padding while keeping exact content."""
    stripped = line.strip()
    if not stripped:
        return ""
    if stripped.startswith("|") and stripped.count("|") >= 2:
        if _TABLE_SEP_RE.match(stripped):
            cols = stripped.strip("|").split("|")
            return "| " + " | ".join("---" for _ in cols) + " |"
        cells = [re.sub(r"\s+", " ", cell.strip()) for cell in stripped.strip("|").split("|")]
        return "| " + " | ".join(cells) + " |"
    return stripped


def _merge_chunks_text(chunks: list[ChunkPayload]) -> str:
    """Merge ordered chunks from the same page, deduplicating repeated table headers & overlaps."""
    output_lines: list[str] = []
    seen_table_headers: set[str] = set()
    prev_non_empty = ""

    for chunk in chunks:
        lines = chunk["text"].splitlines()
        idx = 0
        while idx < len(lines):
            compact = _compact_markdown_line(lines[idx])
            if not compact:
                idx += 1
                continue

            # Detect repeated table header + separator pair across adjacent chunks
            if (
                compact.startswith("|")
                and idx + 1 < len(lines)
                and _TABLE_SEP_RE.match(lines[idx + 1].strip())
            ):
                sep_compact = _compact_markdown_line(lines[idx + 1])
                header_sig = f"{compact}\n{sep_compact}"
                if header_sig in seen_table_headers:
                    idx += 2
                    continue
                seen_table_headers.add(header_sig)
                output_lines.append(compact)
                output_lines.append(sep_compact)
                prev_non_empty = sep_compact
                idx += 2
                continue

            # Skip exact duplicate boundary line caused by chunk overlap
            if compact == prev_non_empty:
                idx += 1
                continue

            output_lines.append(compact)
            prev_non_empty = compact
            idx += 1

    return "\n".join(output_lines)


def _score_page_chunks_for_query(
    page_chunks: list[ChunkPayload],
    query: str,
    bm25_score_by_id: dict[str, float] | None = None,
) -> dict[str, float]:
    """Score chunks on the same page by query relevance (BM25 + lexical overlap + total-row cue)."""
    query_tokens = set(tokenize_vi(query))
    wants_total = bool(_TOTAL_ROW_QUERY_RE.search(_normalize_text(query)))
    scores: dict[str, float] = {}
    for chunk in page_chunks:
        cid = chunk["chunk_id"]
        bm25_val = float(bm25_score_by_id.get(cid, 0.0)) if bm25_score_by_id else 0.0
        chunk_tokens = set(tokenize_vi(chunk["text"]))
        overlap = len(query_tokens & chunk_tokens) / max(len(query_tokens), 1) if query_tokens else 0.0
        total_bonus = (
            1.5
            if (wants_total and _TOTAL_ROW_TEXT_RE.search(_normalize_text(chunk["text"])))
            else 0.0
        )
        scores[cid] = bm25_val + overlap + total_bonus
    return scores


def _select_best_page_seed(
    page_chunks: list[ChunkPayload],
    query: str,
    bm25_score_by_id: dict[str, float] | None = None,
) -> tuple[ChunkPayload, dict[str, float]]:
    """Select the chunk on a page that best matches ``query`` (avoiding hardcoded chunk 0)."""
    scores = _score_page_chunks_for_query(page_chunks, query, bm25_score_by_id)
    if not page_chunks:
        raise ValueError("page_chunks must not be empty")
    best_idx = max(
        range(len(page_chunks)),
        key=lambda i: (scores.get(page_chunks[i]["chunk_id"], 0.0), -i),
    )
    return page_chunks[best_idx], scores


def _expand_same_page_region(
    seed_chunk: ChunkPayload,
    page_chunks: list[ChunkPayload],
    max_merged_chars: int = DEFAULT_MAX_MERGED_CHARS,
    chunk_scores: dict[str, float] | None = None,
) -> tuple[str, list[str]]:
    """Expand around ``seed_chunk`` across chunks on the same page within ``max_merged_chars``.

    When the full page fits, returns all chunks in reading order. On long financial
    tables exceeding ``max_merged_chars``, prioritizes the highest query-matched chunks
    (e.g. bottom total rows like ``TỔNG CỘNG TÀI SẢN``) alongside the table header chunk
    before hitting the character budget, then restores reading order.
    """
    if len(page_chunks) <= 1:
        return _merge_chunks_text([seed_chunk]), [seed_chunk["chunk_id"]]

    seed_pos = next(
        (i for i, c in enumerate(page_chunks) if c["chunk_id"] == seed_chunk["chunk_id"]),
        None,
    )
    if seed_pos is None:
        return _merge_chunks_text([seed_chunk]), [seed_chunk["chunk_id"]]

    full_text = _merge_chunks_text(page_chunks)
    if len(full_text) <= max_merged_chars:
        return full_text, [c["chunk_id"] for c in page_chunks]

    # Long table page: prioritize query-matched chunks (+ header chunk 0) before hitting budget
    if chunk_scores:
        selected_indices: set[int] = {seed_pos}
        best_text = _merge_chunks_text([page_chunks[seed_pos]])

        # Preserve opening table/statement header chunk when it fits
        if 0 not in selected_indices:
            cand_indices = sorted(selected_indices | {0})
            cand_text = _merge_chunks_text([page_chunks[i] for i in cand_indices])
            if len(cand_text) <= max_merged_chars:
                selected_indices.add(0)
                best_text = cand_text

        remaining = [i for i in range(len(page_chunks)) if i not in selected_indices]
        remaining.sort(
            key=lambda i: (
                -chunk_scores.get(page_chunks[i]["chunk_id"], 0.0),
                abs(i - seed_pos),
                i,
            )
        )
        for idx in remaining:
            cand_indices = sorted(selected_indices | {idx})
            cand_text = _merge_chunks_text([page_chunks[i] for i in cand_indices])
            if len(cand_text) <= max_merged_chars:
                selected_indices.add(idx)
                best_text = cand_text

        ordered_indices = sorted(selected_indices)
        merged_ids = [page_chunks[i]["chunk_id"] for i in ordered_indices]
        return best_text, merged_ids

    left = seed_pos
    right = seed_pos
    best_text = _merge_chunks_text([page_chunks[seed_pos]])

    while left > 0 or right < len(page_chunks) - 1:
        expanded = False
        if left > 0:
            candidate_slice = page_chunks[left - 1 : right + 1]
            candidate_text = _merge_chunks_text(candidate_slice)
            if len(candidate_text) <= max_merged_chars:
                left -= 1
                best_text = candidate_text
                expanded = True
        if right < len(page_chunks) - 1:
            candidate_slice = page_chunks[left : right + 2]
            candidate_text = _merge_chunks_text(candidate_slice)
            if len(candidate_text) <= max_merged_chars:
                right += 1
                best_text = candidate_text
                expanded = True
        if not expanded:
            break

    merged_ids = [c["chunk_id"] for c in page_chunks[left : right + 1]]
    return best_text, merged_ids
