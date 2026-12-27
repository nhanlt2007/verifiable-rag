"""Offline unit tests for ``scripts/run_external_eval.py`` using synthetic ``tmp_path`` fixtures.

NEVER touches real external evaluation directories (strictly obeys R1 & Phase C-SUPPORT).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from scripts.run_external_eval import run_external_evaluation, wilson_ci_95
from src.generation.schemas import Citation, GeneratedAnswer


class _FlappyFakeGenerator:
    """Deterministic fake generator that exercises pass, refusal, false accept, flapping, and cache-off env."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.observed_envs: list[tuple[str | None, str | None]] = []

    def generate(self, query: str) -> GeneratedAnswer:
        self.observed_envs.append((os.environ.get("RAG_LLM_CACHE"), os.environ.get("RAG_LLM_REPLAY")))
        n = self.calls.get(query, 0) + 1
        self.calls[query] = n

        if "SECRET_Q_PASS" in query:
            return GeneratedAnswer(
                query=query,
                answer="Kết quả là 123.456.789 VND [DOC_A.pdf | p.2 | mã 100 | c1].",
                has_sufficient_context=True,
                citations=[Citation(source_file="DOC_A.pdf", page=2, chunk_id="c1", rerank_score=1.0)],
                answer_mode="fact_store",
                latency_ms=4.2,
            )
        if "SECRET_Q_FLAP" in query:
            # Passes on runs 1 and 3, fails (false refusal) on run 2
            if n == 2:
                return GeneratedAnswer(
                    query=query,
                    answer="Từ chối tạm thời.",
                    has_sufficient_context=False,
                    guardrail_reason="low_rerank_score",
                    answer_mode="rag",
                    latency_ms=420.0,
                )
            return GeneratedAnswer(
                query=query,
                answer="Giá trị là 50.000 VND [DOC_B.pdf | c2].",
                has_sufficient_context=True,
                citations=[Citation(source_file="DOC_B.pdf", page=4, chunk_id="c2", rerank_score=0.91)],
                answer_mode="rag",
                latency_ms=510.0,
            )
        if "SECRET_Q_TRAP" in query:
            return GeneratedAnswer(
                query=query,
                answer="Không có trong BCTC.",
                has_sufficient_context=False,
                guardrail_reason="non_bctc_metric",
                answer_mode="fact_store",
                latency_ms=2.1,
            )
        return GeneratedAnswer(query=query, answer="", has_sufficient_context=False, answer_mode="rag")


def test_wilson_ci_95_bounds() -> None:
    lo, hi = wilson_ci_95(20, 20)
    assert 80.0 < lo < 90.0 and hi == 100.0
    lo0, hi0 = wilson_ci_95(0, 20)
    assert lo0 == 0.0 and 10.0 < hi0 < 20.0
    assert wilson_ci_95(0, 0) == (0.0, 0.0)


def test_external_eval_runner_on_synthetic_tmp_path_hides_query_text_and_tracks_flapping(
    tmp_path: Path,
    capsys: object,
) -> None:
    q_file = tmp_path / "fake_external_questions.json"
    out_dir = tmp_path / "fake_out"
    payload = {
        "schema_version": 1,
        "cases": [
            {
                "case_id": "X01",
                "query": "SECRET_Q_PASS câu hỏi bí mật số 1?",
                "expected_sufficient": True,
                "gold_values": ["123.456.789"],
                "source_file": "DOC_A.pdf",
                "page": 2,
                "category": "direct_lookup",
                "note": "synthetic",
            },
            {
                "case_id": "X02",
                "query": "SECRET_Q_FLAP câu hỏi bí mật số 2?",
                "expected_sufficient": True,
                "gold_values": ["50.000"],
                "source_file": "DOC_B.pdf",
                "page": 4,
                "category": "rag_lookup",
                "note": "synthetic flap",
            },
            {
                "case_id": "X03",
                "query": "SECRET_Q_TRAP câu hỏi bí mật bẫy 3?",
                "expected_sufficient": False,
                "gold_values": [],
                "source_file": "",
                "page": None,
                "category": "trap",
                "note": "synthetic trap",
            },
        ],
    }
    q_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    fake = _FlappyFakeGenerator()
    report = run_external_evaluation(
        questions_path=q_file,
        runs=3,
        out_dir=out_dir,
        threshold=0.50,
        fact_store_mode="on",
        generator_factory=lambda: fake,
    )

    # Cache and replay MUST be disabled on every call
    assert all(env == ("0", "0") for env in fake.observed_envs)
    assert report["runs"] == 3
    assert report["total_cases"] == 3
    assert report["aggregate"]["false_accept_range"] == [0, 0]
    assert report["aggregate"]["false_refusal_range"] == [0, 1]
    assert len(report["flapping_cases"]) == 1
    assert report["flapping_cases"][0]["case_id"] == "X02"
    assert report["flapping_cases"][0]["pass_per_run"] == [True, False, True]

    # Verify raw question strings NEVER appear in stdout, JSON report, or Markdown report!
    json_text = (out_dir / "external_eval_summary.json").read_text(encoding="utf-8")
    md_text = (out_dir / "external_eval_report.md").read_text(encoding="utf-8")
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    for secret_tok in ("SECRET_Q_PASS", "SECRET_Q_FLAP", "SECRET_Q_TRAP", "câu hỏi bí mật"):
        assert secret_tok not in json_text
        assert secret_tok not in md_text
        assert secret_tok not in captured.out
