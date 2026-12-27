"""Retrieval-only evaluation suite (zero LLM calls) for Verifiable RAG.

Evaluates ``src.retrieval.hybrid_search.search()`` on all in-scope questions
(``expected_sufficient == true``) in ``data/eval_questions.json`` using
``(source_file, page)`` ground truth extracted from ``note`` and ``expected_sources``.

Metrics:
  - ``Hit@5``, ``Hit@8``, ``Hit@10`` and ``MRR`` by ``(source_file, page)``.
  - ``ValueHit@5``, ``ValueHit@8`` checking whether the exact answer figure(s)
    from ``note`` appear inside the retrieved chunk texts (important for long
    scanned financial tables split across multiple chunks on the same page).
  - Breakdown by category (``direct_lookup``, ``cross_period_compare``, ``qualitative``).
  - Optional side-by-side diff against a baseline JSON via ``--compare-with``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.retrieval.hybrid_search import DEFAULT_CHUNKS_PATH, DEFAULT_DB_PATH, search

DEFAULT_QUESTIONS_FILE = Path("data/eval_questions.json")

_PAGE_SPAN_RE = re.compile(r"\bp\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?", re.IGNORECASE)
_BIG_NUM_RE = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    case_id: str
    category: str
    query: str
    expected_sources: tuple[str, ...]
    expected_pages_by_source: dict[str, tuple[int, ...]]
    expected_figures: tuple[str, ...]
    note: str


def parse_pages_from_note(note: str) -> list[int]:
    """Extract sorted unique page numbers from strings like ``(p1)``, ``(p1, p3)``, ``(p1-3)``."""
    pages: set[int] = set()
    for match in _PAGE_SPAN_RE.finditer(note):
        start_p = int(match.group(1))
        end_p = int(match.group(2)) if match.group(2) else start_p
        for p in range(min(start_p, end_p), max(start_p, end_p) + 1):
            pages.add(p)
    return sorted(pages)


def _infer_pages_from_chunks(
    source_file: str,
    figures: list[str],
    chunks_by_file: dict[str, list[dict[str, Any]]],
) -> list[int]:
    """Infer ground-truth page(s) for a source file by matching note figures in chunks.json."""
    file_chunks = chunks_by_file.get(source_file, [])
    matched_pages: set[int] = set()
    for fig in figures:
        for ch in file_chunks:
            if fig in ch["text"]:
                matched_pages.add(int(ch.get("page", 1)))
    return sorted(matched_pages)


def load_retrieval_cases(
    questions_file: Path = DEFAULT_QUESTIONS_FILE,
    chunks_path: Path = Path(DEFAULT_CHUNKS_PATH),
) -> list[RetrievalCase]:
    """Load all ``expected_sufficient == True`` questions with ground-truth ``(source_file, page)``."""
    raw_questions = json.loads(questions_file.read_text(encoding="utf-8"))
    chunks_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if chunks_path.exists():
        for ch in json.loads(chunks_path.read_text(encoding="utf-8")):
            chunks_by_file[str(ch["source_file"])].append(ch)

    cases: list[RetrievalCase] = []
    for row in raw_questions:
        if not row.get("expected_sufficient"):
            continue
        case_id = str(row["case_id"])
        category = str(row.get("category", "unknown"))
        query = str(row["query"]).strip()
        note = str(row.get("note", ""))
        expected_sources = tuple(str(s) for s in (row.get("expected_sources") or []))

        # Extract key financial figures from note (exclude comparative diff numbers after "tăng")
        note_primary_part = note.split("tăng")[0]
        figures = _BIG_NUM_RE.findall(note_primary_part)
        parsed_pages = parse_pages_from_note(note)

        pages_by_source: dict[str, tuple[int, ...]] = {}
        if len(expected_sources) == 1:
            src = expected_sources[0]
            pages = parsed_pages or _infer_pages_from_chunks(src, figures, chunks_by_file)
            pages_by_source[src] = tuple(pages)
        else:
            for src in expected_sources:
                inferred = _infer_pages_from_chunks(src, figures, chunks_by_file)
                pages_by_source[src] = tuple(inferred or parsed_pages)

        # Keep first 1-2 anchor figures from note (excluding unit-converted `=...`)
        anchor_figs = tuple(
            f for f in _BIG_NUM_RE.findall(re.sub(r"\(=[^)]*\)", "", note_primary_part))
        )[:2]

        cases.append(
            RetrievalCase(
                case_id=case_id,
                category=category,
                query=query,
                expected_sources=expected_sources,
                expected_pages_by_source=pages_by_source,
                expected_figures=anchor_figs,
                note=note,
            )
        )
    return cases


def _compute_case_metrics(
    case: RetrievalCase,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Hit@5, Hit@8, Hit@10, MRR by ``(source_file, page)`` and ValueHit@K."""
    first_rank_per_source: dict[str, int | None] = {src: None for src in case.expected_sources}

    for rank, item in enumerate(results, start=1):
        src = str(item["source_file"])
        page = int(item.get("page", 1))
        if src in first_rank_per_source and first_rank_per_source[src] is None:
            expected_pages = case.expected_pages_by_source.get(src, ())
            if not expected_pages or page in expected_pages:
                first_rank_per_source[src] = rank

    # For multi-source comparison questions (e.g. C07, C08), require ALL expected sources to hit
    ranks = list(first_rank_per_source.values())
    if ranks and all(r is not None for r in ranks):
        effective_rank: int | None = max(r for r in ranks if r is not None)
    else:
        effective_rank = None

    hit5 = effective_rank is not None and effective_rank <= 5
    hit8 = effective_rank is not None and effective_rank <= 8
    hit10 = effective_rank is not None and effective_rank <= 10
    rr = (1.0 / effective_rank) if effective_rank is not None else 0.0

    def _value_hit(k: int) -> bool:
        if not case.expected_figures:
            return hit5 if k == 5 else (hit8 if k == 8 else hit10)
        joined = "\n".join(str(r["text"]) for r in results[:k])
        return all(fig in joined for fig in case.expected_figures)

    return {
        "case_id": case.case_id,
        "category": case.category,
        "query": case.query,
        "expected_pages_by_source": {
            k: list(v) for k, v in case.expected_pages_by_source.items()
        },
        "expected_figures": list(case.expected_figures),
        "first_rank_per_source": first_rank_per_source,
        "effective_rank": effective_rank,
        "hit_at_5": hit5,
        "hit_at_8": hit8,
        "hit_at_10": hit10,
        "rr": round(rr, 6),
        "value_hit_at_5": _value_hit(5),
        "value_hit_at_8": _value_hit(8),
        "value_hit_at_10": _value_hit(10),
        "top_retrieved": [
            {
                "rank": idx,
                "chunk_id": r["chunk_id"],
                "source_file": r["source_file"],
                "page": r["page"],
                "score": r["score"],
            }
            for idx, r in enumerate(results[:10], start=1)
        ],
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "hit_at_5": 0.0,
            "hit_at_8": 0.0,
            "hit_at_10": 0.0,
            "mrr": 0.0,
            "value_hit_at_5": 0.0,
            "value_hit_at_8": 0.0,
            "value_hit_at_10": 0.0,
        }
    return {
        "count": n,
        "hit_at_5": round(sum(1 for r in rows if r["hit_at_5"]) / n, 4),
        "hit_at_8": round(sum(1 for r in rows if r["hit_at_8"]) / n, 4),
        "hit_at_10": round(sum(1 for r in rows if r["hit_at_10"]) / n, 4),
        "mrr": round(sum(float(r["rr"]) for r in rows) / n, 4),
        "value_hit_at_5": round(sum(1 for r in rows if r["value_hit_at_5"]) / n, 4),
        "value_hit_at_8": round(sum(1 for r in rows if r["value_hit_at_8"]) / n, 4),
        "value_hit_at_10": round(sum(1 for r in rows if r["value_hit_at_10"]) / n, 4),
    }


def _print_summary_table(overall: dict[str, Any], by_group: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 98)
    print("BẢNG ĐÁNH GIÁ TRUY XUẤT (KHÔNG GỌI LLM — THEO CẶP (source_file, page) & GIÁ TRỊ ĐÁP ÁN)")
    print("=" * 98)
    header = (
        f"{'Nhóm':<22} | {'N':>2} | {'Hit@5':>7} | {'Hit@8':>7} | {'Hit@10':>7} | "
        f"{'MRR':>7} | {'Val@5':>7} | {'Val@8':>7}"
    )
    print(header)
    print("-" * len(header))
    for group in ["direct_lookup", "cross_period_compare", "qualitative"]:
        if group in by_group:
            m = by_group[group]
            print(
                f"{group:<22} | {m['count']:>2} | {m['hit_at_5']*100:>6.1f}% | "
                f"{m['hit_at_8']*100:>6.1f}% | {m['hit_at_10']*100:>6.1f}% | "
                f"{m['mrr']:>7.4f} | {m['value_hit_at_5']*100:>6.1f}% | {m['value_hit_at_8']*100:>6.1f}%"
            )
    print("-" * len(header))
    print(
        f"{'OVERALL':<22} | {overall['count']:>2} | {overall['hit_at_5']*100:>6.1f}% | "
        f"{overall['hit_at_8']*100:>6.1f}% | {overall['hit_at_10']*100:>6.1f}% | "
        f"{overall['mrr']:>7.4f} | {overall['value_hit_at_5']*100:>6.1f}% | {overall['value_hit_at_8']*100:>6.1f}%"
    )
    print("=" * 98)


def _print_comparison_table(baseline_path: Path, current_overall: dict[str, Any], current_by_group: dict[str, dict[str, Any]]) -> None:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_overall = base["overall"]
    base_groups = base["by_group"]

    print("\n" + "=" * 108)
    print(f"SO SÁNH TRUY XUẤT TRƯỚC / SAU (Baseline: {baseline_path.name} -> V2)")
    print("=" * 108)
    header = (
        f"{'Nhóm':<22} | {'Hit@5 (B -> V2)':>17} | {'Hit@8 (B -> V2)':>17} | "
        f"{'Hit@10 (B -> V2)':>17} | {'MRR (B -> V2)':>17} | {'Val@8 (B -> V2)':>17}"
    )
    print(header)
    print("-" * len(header))
    for grp in ["direct_lookup", "cross_period_compare", "qualitative"]:
        if grp in current_by_group and grp in base_groups:
            b, v = base_groups[grp], current_by_group[grp]
            print(
                f"{grp:<22} | {b['hit_at_5']*100:>5.1f}% -> {v['hit_at_5']*100:>5.1f}%  | "
                f"{b['hit_at_8']*100:>5.1f}% -> {v['hit_at_8']*100:>5.1f}%  | "
                f"{b['hit_at_10']*100:>5.1f}% -> {v['hit_at_10']*100:>5.1f}%  | "
                f"{b['mrr']:>6.4f} -> {v['mrr']:>6.4f} | "
                f"{b['value_hit_at_8']*100:>5.1f}% -> {v['value_hit_at_8']*100:>5.1f}%"
            )
    print("-" * len(header))
    b, v = base_overall, current_overall
    print(
        f"{'OVERALL':<22} | {b['hit_at_5']*100:>5.1f}% -> {v['hit_at_5']*100:>5.1f}%  | "
        f"{b['hit_at_8']*100:>5.1f}% -> {v['hit_at_8']*100:>5.1f}%  | "
        f"{b['hit_at_10']*100:>5.1f}% -> {v['hit_at_10']*100:>5.1f}%  | "
        f"{b['mrr']:>6.4f} -> {v['mrr']:>6.4f} | "
        f"{b['value_hit_at_8']*100:>5.1f}% -> {v['value_hit_at_8']*100:>5.1f}%"
    )
    print("=" * 108)


def run_retrieval_eval(
    questions_file: Path = DEFAULT_QUESTIONS_FILE,
    db_path: str = DEFAULT_DB_PATH,
    top_k: int = 10,
    rerank_candidates: int | None = None,
    output_json: Path | None = None,
    compare_with: Path | None = None,
) -> int:
    cases = load_retrieval_cases(questions_file)
    records: list[dict[str, Any]] = []
    started = time.perf_counter()

    for case in cases:
        t0 = time.perf_counter()
        search_kwargs: dict[str, Any] = {
            "query": case.query,
            "top_k": top_k,
            "db_path": db_path,
            "use_rerank": True,
            "filter_period": True,
            "filter_entity": True,
        }
        if rerank_candidates is not None:
            search_kwargs["rerank_candidates"] = rerank_candidates

        results = search(**search_kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        metric = _compute_case_metrics(case, results)
        metric["latency_ms"] = latency_ms
        records.append(metric)

        status = "HIT" if metric["hit_at_8"] else "MISS"
        val_flag = "VAL_OK" if metric["value_hit_at_8"] else "VAL_MISS"
        print(
            f"[{status:4s} | {val_flag:8s}] {case.case_id:<4s} ({case.category:<20s}) | "
            f"rank={str(metric['effective_rank']):>4s} | "
            f"target={metric['expected_pages_by_source']} | {latency_ms:.0f}ms"
        )

    total_sec = round(time.perf_counter() - started, 2)
    overall = _aggregate(records)
    by_group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_group_rows[row["category"]].append(row)
    by_group = {grp: _aggregate(rows) for grp, rows in by_group_rows.items()}

    _print_summary_table(overall, by_group)
    print(f"Tổng thời gian đánh giá {len(cases)} câu (không gọi LLM): {total_sec:.2f}s")

    if compare_with is not None and compare_with.exists():
        _print_comparison_table(compare_with, overall, by_group)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "questions_file": str(questions_file),
            "total_cases": len(cases),
            "elapsed_sec": total_sec,
            "overall": overall,
            "by_group": by_group,
            "cases": records,
        }
        output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã lưu báo cáo truy xuất ra: {output_json}")

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá chất lượng truy xuất (Hit@5, Hit@8, Hit@10, MRR) không gọi LLM."
    )
    parser.add_argument("--questions-file", type=Path, default=DEFAULT_QUESTIONS_FILE)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rerank-candidates", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--compare-with", type=Path, default=None)
    parser.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return run_retrieval_eval(
        questions_file=args.questions_file,
        db_path=args.db_path,
        top_k=args.top_k,
        rerank_candidates=args.rerank_candidates,
        output_json=args.output_json,
        compare_with=args.compare_with,
    )


if __name__ == "__main__":
    sys.exit(main())
