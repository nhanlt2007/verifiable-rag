"""Guardrail Layer 4: Citation parsing and post-generation verification."""

from __future__ import annotations

import logging
import re

from src.generation.schemas import INSUFFICIENT_CONTEXT_MESSAGE, Citation, RetrievedChunk

logger = logging.getLogger("verifiable_rag.generation")

_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]]*\|[^\[\]]*)\]")
_SINGLE_CITATION_ITEM_RE = re.compile(
    r"^\s*([^|]+?)(?:\s*\|\s*p\.\s*\d+)?\s*\|\s*([^|]+?)\s*$"
)
_CHUNK_ID_ONLY_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+_chunk_\d+)\s*$")


def _split_grouped_citation_items(inner: str) -> list[str]:
    """Split grouped citations inside ``[...]`` by ``,`` or ``;`` without breaking commas in filenames/IDs."""
    text = inner.strip()
    if not text:
        return []

    items: list[str] = []
    start = 0
    seen_pipe_in_segment = False
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if ch == "|":
            seen_pipe_in_segment = True
        elif ch in {",", ";"} and seen_pipe_in_segment:
            rest = text[i + 1 :].lstrip()
            left_so_far = text[start:i].rstrip()
            # Split if the remaining text begins a new `file | id` item, OR if this segment
            # already ended a chunk_id (or delimiter is followed by whitespace) before another chunk_id.
            starts_full_item = bool(re.match(r"^[^,;]*\|", rest))
            starts_shorthand_id = bool(
                (ch == ";" or text[i + 1 : i + 2].isspace())
                and re.match(r"^[A-Za-z0-9_.\-]+_chunk_\d+\s*(?:$|[,;])", rest)
                and re.search(r"_chunk_\d+$", left_so_far)
            )
            if starts_full_item or starts_shorthand_id:
                segment = text[start:i].strip()
                if segment:
                    items.append(segment)
                start = i + 1
                seen_pipe_in_segment = False
        i += 1

    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


def extract_citation_pairs(text: str) -> list[tuple[str, str, str]]:
    """Extract ``(source_file, chunk_id, raw_item)`` pairs from bracket citations.

    Supports single citations (``[a.pdf | id1]`` or ``[a.pdf | p.1 | id1]``) as well as
    grouped multi-citations inside one bracket separated by commas or semicolons:
    - ``[a.pdf | id1, b.pdf | id2]``
    - ``[a.pdf | id1; b.pdf | id2]``
    - ``[a.pdf | id1, id2]`` (inherits ``a.pdf`` when the next token is a chunk_id)
    """
    pairs: list[tuple[str, str, str]] = []
    for bracket_match in _BRACKET_CITATION_RE.finditer(text):
        inner = bracket_match.group(1)
        raw_items = _split_grouped_citation_items(inner)
        last_source_file = ""
        for item in raw_items:
            item_clean = item.strip()
            if not item_clean:
                continue
            m_full = _SINGLE_CITATION_ITEM_RE.match(item_clean)
            if m_full:
                src = m_full.group(1).strip()
                cid = m_full.group(2).strip()
                last_source_file = src
                pairs.append((src, cid, f"[{item_clean}]"))
                continue
            m_cid = _CHUNK_ID_ONLY_RE.match(item_clean)
            if m_cid and last_source_file:
                cid = m_cid.group(1).strip()
                pairs.append((last_source_file, cid, f"[{item_clean}]"))
                continue
            pairs.append(("", item_clean, f"[{item_clean}]"))
    return pairs


def strip_citations(text: str) -> str:
    """Remove all bracketed source citations from text prior to numeric verification."""
    return _BRACKET_CITATION_RE.sub(" ", text)


def verify_and_extract_citations(
    answer_text: str,
    has_sufficient_context: bool,
    allowed_chunks: list[RetrievedChunk],
) -> tuple[bool, str, list[Citation], list[RetrievedChunk]]:
    """Post-generation guardrail verifying all ``[source_file | chunk_id]`` citations."""
    if not has_sufficient_context:
        return False, answer_text.strip() or INSUFFICIENT_CONTEXT_MESSAGE, [], []

    chunk_lookup: dict[tuple[str, str], RetrievedChunk] = {
        (chunk.source_file, chunk.chunk_id): chunk for chunk in allowed_chunks
    }
    chunk_by_id: dict[str, RetrievedChunk] = {
        chunk.chunk_id: chunk for chunk in allowed_chunks
    }

    verified: dict[str, Citation] = {}
    cited_chunks_map: dict[str, RetrievedChunk] = {}
    invalid_citations: list[str] = []

    for cited_file, cited_id, raw_label in extract_citation_pairs(answer_text):
        matched_chunk = chunk_lookup.get((cited_file, cited_id))
        if matched_chunk is None and cited_id in chunk_by_id:
            matched_chunk = chunk_by_id[cited_id]

        if matched_chunk is not None:
            verified[matched_chunk.chunk_id] = Citation(
                source_file=matched_chunk.source_file,
                page=matched_chunk.page,
                chunk_id=matched_chunk.chunk_id,
                rerank_score=matched_chunk.rerank_score,
            )
            cited_chunks_map[matched_chunk.chunk_id] = matched_chunk
        else:
            invalid_citations.append(raw_label)

    if invalid_citations:
        logger.warning(
            "Phát hiện trích dẫn không tồn tại trong ngữ cảnh truy xuất: %s",
            invalid_citations,
        )

    if not verified:
        logger.warning(
            "Guardrail từ chối câu trả lời vì không có trích dẫn hợp lệ nào được xác minh."
        )
        return False, INSUFFICIENT_CONTEXT_MESSAGE, [], []

    ordered_citations = sorted(
        verified.values(),
        key=lambda c: (-c.rerank_score, c.chunk_id),
    )
    cited_chunks = [cited_chunks_map[c.chunk_id] for c in ordered_citations]
    return True, answer_text.strip(), ordered_citations, cited_chunks
