"""Cross-Encoder Reranking + Grounded Answer Generation + Multi-Layer Guardrails.

Orchestrates the 5-layer Verifiable RAG pipeline while delegating focused responsibilities to:
- ``src.generation.schemas``: Pydantic response models & ``GuardrailConfig`` (`0.50` default).
- ``src.generation.citation_verifier``: Layer 4 citation parsing & verification.
- ``src.generation.number_verifier``: Layer 5 numeric existence, derived math & metric binding.
- ``src.generation.llm_clients``: Grounded prompts, provider resolution & Gemini/OpenAI clients.

Public symbols from those submodules are re-exported here for full backward compatibility.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import unicodedata
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

from src.api.metrics import capture_stage_timings
from src.generation.citation_verifier import (
    _split_grouped_citation_items,
    extract_citation_pairs,
    strip_citations,
    verify_and_extract_citations,
)
from src.generation.llm_cache import (
    LLMReplayMissError,
    get_last_llm_replay_meta,
    reset_last_llm_replay_meta,
)
from src.generation.llm_clients import (
    _LLM_VERIFIER_PROMPT,
    _SYSTEM_PROMPT,
    _call_gemini,
    _call_openai_compatible,
    _format_context_block,
    _parse_json_payload,
    _resolve_provider_and_model,
    _run_llm_metric_verification,
)
from src.generation.number_verifier import (
    _DATE_SLASH_RE,
    _FINANCIAL_NUM_RE,
    _TABLE_SEP_RE,
    _VI_STOPWORDS,
    _WORD_RE,
    _YEAR_RE,
    _build_source_number_contexts,
    _canonicalize_decimal_str,
    _check_derived_number,
    _concept_tokens,
    _extract_answer_number_bindings,
    _extract_canonical_number_set,
    _extract_markdown_row_label,
    _has_antonym_conflict,
    _is_financial_figure,
    _matches_any_source_context,
    _normalize_accounting_ocr,
    verify_numbers,
)
from src.generation.schemas import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MIN_CONTEXT_SCORE,
    DEFAULT_MIN_RERANK_SCORE,
    DEFAULT_OPENAI_MODEL,
    INSUFFICIENT_CONTEXT_MESSAGE,
    Citation,
    GeneratedAnswer,
    GuardrailConfig,
    NumberMatchDetail,
    NumberVerificationResult,
    RetrievedChunk,
    _env_bool,
    _env_float,
    _LLMGroundedPayload,
    _LLMVerificationPayload,
    _load_dotenv_if_available,
)
from src.retrieval.entity_registry import EntityRegistry, get_default_registry
from src.retrieval.hybrid_search import (
    DEFAULT_DB_PATH,
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_RERANK_TOP_K,
    DEFAULT_RERANKER_MODEL,
    SearchResult,
    detect_entity_tags,
    get_reranker,
    resolve_rerank_candidates,
    search,
)

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_RETRIEVE_TOP_K = DEFAULT_RERANK_CANDIDATES

logger = logging.getLogger("verifiable_rag.generation")

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MIN_CONTEXT_SCORE",
    "DEFAULT_MIN_RERANK_SCORE",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_RETRIEVE_TOP_K",
    "INSUFFICIENT_CONTEXT_MESSAGE",
    "Citation",
    "GeneratedAnswer",
    "GuardrailConfig",
    "NumberMatchDetail",
    "NumberVerificationResult",
    "RAGAnswerGenerator",
    "RetrievedChunk",
    "extract_citation_pairs",
    "generate_answer",
    "rerank_chunks",
    "strip_citations",
    "verify_and_extract_citations",
    "verify_numbers",
]


def _get_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    """Reuse shared CrossEncoder reranker cache from ``hybrid_search``."""
    return get_reranker(model_name)


def rerank_chunks(
    query: str,
    candidates: list[SearchResult],
    top_k: int = DEFAULT_RERANK_TOP_K,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
) -> list[RetrievedChunk]:
    """Rerank hybrid search candidates using a Cross-Encoder and return top-k."""
    if not candidates or top_k <= 0:
        return []

    reranker = _get_reranker(reranker_model)
    pairs = [(query, item["text"]) for item in candidates]
    raw_scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)

    scored: list[RetrievedChunk] = []
    for item, score in zip(candidates, raw_scores, strict=True):
        scored.append(
            RetrievedChunk(
                chunk_id=item["chunk_id"],
                source_file=item["source_file"],
                page=int(item.get("page", 1)),
                rrf_score=round(float(item.get("rrf_score", item["score"])), 6),
                rerank_score=round(float(score), 6),
                report_period_type=str(item.get("report_period_type", "unknown")),
                report_year=item.get("report_year"),
                text=item["text"],
            )
        )

    scored.sort(key=lambda c: (-c.rerank_score, -c.rrf_score, c.chunk_id))
    return scored[:top_k]


def _content_tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFC", text).lower()
    return {tok for tok in _WORD_RE.findall(normalized) if tok not in _VI_STOPWORDS and len(tok) > 1}


def _metric_tokens(query: str, registry: EntityRegistry | None = None) -> set[str]:
    """Extract metric/subject tokens excluding entity names, dates, and pure years."""
    reg = registry or get_default_registry()
    tokens = _content_tokens(reg.strip_company_phrases(query))
    entity_tags = set(detect_entity_tags(query, registry=reg))
    entity_noise = reg.entity_noise_tokens()
    return {
        tok
        for tok in tokens
        if tok not in entity_noise
        and tok not in entity_tags
        and not _YEAR_RE.match(tok)
        and not _DATE_SLASH_RE.match(tok)
        and not re.match(r"^q[1-4]$", tok)
    }


def _extract_table_context_header(lines: list[str], line_idx: int) -> str | None:
    """Find the nearest Markdown table header row above ``line_idx``."""
    for idx in range(line_idx - 1, -1, -1):
        stripped = lines[idx].strip()
        if not stripped.startswith("|"):
            break
        if _TABLE_SEP_RE.match(stripped) and idx > 0 and lines[idx - 1].strip().startswith("|"):
            cols = [c.strip() for c in lines[idx - 1].strip().strip("|").split("|")]
            non_empty = [c for c in cols if c]
            if non_empty:
                return " | ".join(non_empty)
    return None


def _format_evidence_line(line: str, table_header: str | None) -> str:
    stripped = line.strip()
    if stripped.startswith("|") and stripped.count("|") >= 2:
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        cells_non_empty = [c for c in cells if c]
        if not cells_non_empty:
            return ""
        row_str = " | ".join(cells_non_empty)
        if table_header:
            return f"{row_str} (Cột: {table_header})"
        return row_str
    return re.sub(r"^#{1,6}\s+", "", stripped)


def _generate_mock_extractive_answer(
    query: str,
    context_chunks: list[RetrievedChunk],
) -> _LLMGroundedPayload:
    """Safe zero-hallucination extractive fallback when no LLM API key is configured."""
    metric_terms = _metric_tokens(query)
    query_terms = metric_terms or _content_tokens(query)
    candidates: list[tuple[float, set[str], str, RetrievedChunk]] = []

    for chunk in context_chunks:
        lines = chunk.text.splitlines()
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped or _TABLE_SEP_RE.match(stripped) or stripped.startswith("<!--"):
                continue

            line_terms = _content_tokens(stripped)
            matched_metrics = query_terms & line_terms
            if not matched_metrics:
                continue

            has_numbers = bool(_FINANCIAL_NUM_RE.search(stripped))
            is_table_row = stripped.startswith("|") and stripped.count("|") >= 2
            if not has_numbers and len(matched_metrics) < 2:
                continue

            base_score = (
                len(matched_metrics) * 2.5
                + (2.5 if has_numbers else 0.0)
                + (1.0 if is_table_row else 0.0)
                + chunk.rerank_score * 3.0
            )
            table_header = _extract_table_context_header(lines, idx) if is_table_row else None
            formatted = _format_evidence_line(stripped, table_header)
            if formatted:
                candidates.append((base_score, matched_metrics, formatted, chunk))

    if not candidates:
        return _LLMGroundedPayload(
            has_sufficient_context=False,
            answer=INSUFFICIENT_CONTEXT_MESSAGE,
        )

    selected_bullets: list[str] = []
    seen_texts: set[str] = set()
    covered_terms: set[str] = set()
    remaining = list(candidates)

    while remaining and len(selected_bullets) < 5:
        best_idx = max(
            range(len(remaining)),
            key=lambda i: (
                remaining[i][0] + 2.5 * len(remaining[i][1] - covered_terms),
                remaining[i][3].rerank_score,
            ),
        )
        _, matched_terms, formatted_line, chunk = remaining.pop(best_idx)
        dedup_key = formatted_line.lower()
        if dedup_key in seen_texts:
            continue
        seen_texts.add(dedup_key)
        covered_terms.update(matched_terms)
        selected_bullets.append(
            f"- {formatted_line} [{chunk.source_file} | {chunk.chunk_id}]"
        )

    if metric_terms and not covered_terms:
        return _LLMGroundedPayload(
            has_sufficient_context=False,
            answer=INSUFFICIENT_CONTEXT_MESSAGE,
        )

    answer = (
        "Dưới đây là các bằng chứng và số liệu trích xuất trực tiếp từ tài liệu "
        "(chế độ fallback/mock chưa cấu hình LLM API key):\n"
        + "\n".join(selected_bullets)
    )
    return _LLMGroundedPayload(has_sufficient_context=True, answer=answer)


class RAGAnswerGenerator:
    """End-to-end Verifiable RAG pipeline with configurable guardrails and binding verification."""

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        retrieve_top_k: int | None = None,
        rerank_top_k: int = DEFAULT_RERANK_TOP_K,
        min_rerank_score: float | None = None,
        guardrail_config: GuardrailConfig | None = None,
        provider: str | None = None,
        llm_model: str | None = None,
        require_llm: bool = False,
        retrieval_lock: AbstractContextManager[Any] | None = None,
        facts_db_path: str | None = None,
    ) -> None:
        resolved_retrieve_top_k = resolve_rerank_candidates(retrieve_top_k)
        if resolved_retrieve_top_k <= 0 or rerank_top_k <= 0:
            raise ValueError("retrieve_top_k và rerank_top_k phải là số nguyên dương.")
        self.db_path = db_path
        self.reranker_model = reranker_model
        self.retrieve_top_k = resolved_retrieve_top_k
        self.rerank_top_k = rerank_top_k
        self.config = guardrail_config or GuardrailConfig.from_env()
        if min_rerank_score is not None:
            self.config = self.config.model_copy(update={"min_rerank_score": min_rerank_score})
        self.provider = provider
        self.llm_model = llm_model
        self.require_llm = require_llm
        self.retrieval_lock = retrieval_lock
        self.facts_db_path = facts_db_path

    def generate(self, query: str) -> GeneratedAnswer:
        """Execute full retrieval, scope filtering, reranking, grounded generation & verification."""
        started = time.perf_counter()
        with capture_stage_timings() as stage_timings:
            active_provider, active_model = _resolve_provider_and_model(
                explicit_provider=self.provider,
                explicit_model=self.llm_model,
                require_llm=self.require_llm,
            )
            cleaned_query = query.strip()

            def _finish_timings() -> tuple[float, dict[str, float]]:
                total_sec = max(0.0, time.perf_counter() - started)
                stage_timings.set("total", total_sec)
                return round(total_sec * 1000.0, 1), stage_timings.as_ms_dict()

            if not cleaned_query:
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=query,
                    answer="Vui lòng nhập câu hỏi cần tra cứu.",
                    has_sufficient_context=False,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason="empty_query",
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                )

            # 0. Phase B3 single hook: Deterministic Fact Store router behind RAG_FACT_STORE=on|off.
            # When RAG_FACT_STORE=off (default), this hook is completely bypassed (R5 invariant).
            from src.factstore.router import FactStoreRouter, is_fact_store_enabled

            if active_provider == "facts" or is_fact_store_enabled():
                from src.facts.schema import DEFAULT_FACTS_DB_PATH
                from src.factstore.calculator import format_vn_number, native_value_from_fact

                fs_started = time.perf_counter()
                router = FactStoreRouter(
                    db_path=self.facts_db_path or DEFAULT_FACTS_DB_PATH,
                )
                route_res = router.route(cleaned_query)
                stage_timings.add("verify", time.perf_counter() - fs_started)

                if route_res.action == "answer":
                    seen_cite: set[tuple[str, int, str]] = set()
                    fs_citations: list[Citation] = []
                    fs_chunks: list[RetrievedChunk] = []
                    exact_nums: list[str] = []
                    derived_nums: list[str] = []
                    details: list[NumberMatchDetail] = []
                    for f in route_res.used_facts:
                        ckey = (f.source_file, f.page, f.chunk_id)
                        if ckey not in seen_cite:
                            seen_cite.add(ckey)
                            fs_citations.append(
                                Citation(
                                    source_file=f.source_file,
                                    page=f.page,
                                    chunk_id=f.chunk_id,
                                    rerank_score=1.0,
                                )
                            )
                            fs_chunks.append(
                                RetrievedChunk(
                                    chunk_id=f.chunk_id,
                                    source_file=f.source_file,
                                    page=f.page,
                                    rrf_score=1.0,
                                    rerank_score=1.0,
                                    report_period_type=f.period_type or "unknown",
                                    report_year=int(f.period_end[:4]) if f.period_end else None,
                                    text=f.raw_line,
                                )
                            )
                        if f.value_vnd is not None:
                            nat, _ = native_value_from_fact(f)
                            val_s = format_vn_number(nat)
                            exact_nums.append(val_s)
                            details.append(
                                NumberMatchDetail(
                                    value=val_s,
                                    match_type="exact",
                                    detail=f"facts.db {f.statement} mã {f.line_code} ({f.source_file} p.{f.page})",
                                )
                            )
                    for calc in route_res.calculations:
                        derived_nums.append(calc.result_native)
                        details.append(
                            NumberMatchDetail(
                                value=calc.result_native,
                                match_type="derived",
                                detail=calc.formula,
                            )
                        )
                    latency_ms, timings_ms = _finish_timings()
                    return GeneratedAnswer(
                        query=cleaned_query,
                        answer=route_res.answer,
                        has_sufficient_context=True,
                        citations=fs_citations,
                        retrieved_chunks=fs_chunks,
                        provider="fact_store",
                        llm_model=None,
                        number_verification=NumberVerificationResult(
                            ok=True,
                            verified_numbers=[*exact_nums, *derived_nums],
                            exact_numbers=exact_nums,
                            derived_numbers=derived_nums,
                            details=details,
                        ),
                        guardrail_reason=None,
                        rerank_skipped=True,
                        latency_ms=latency_ms,
                        stage_timings_ms=timings_ms,
                        answer_mode="fact_store",
                        fact_provenance=route_res.fact_provenance,
                    )

                if route_res.action == "refuse":
                    latency_ms, timings_ms = _finish_timings()
                    return GeneratedAnswer(
                        query=cleaned_query,
                        answer=route_res.answer,
                        has_sufficient_context=False,
                        citations=[],
                        retrieved_chunks=[],
                        provider="fact_store",
                        llm_model=None,
                        number_verification=None,
                        guardrail_reason=route_res.guardrail_reason or "non_bctc_metric",
                        rerank_skipped=True,
                        latency_ms=latency_ms,
                        stage_timings_ms=timings_ms,
                        answer_mode="fact_store",
                        fact_provenance=route_res.fact_provenance,
                    )

            if active_provider == "facts":
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer="Chưa đủ dữ kiện đã kiểm chứng. Chế độ chỉ tra bảng không gọi LLM.",
                    has_sufficient_context=False, provider="fact_store", llm_model=None,
                    guardrail_reason="facts_only_no_evidence", rerank_skipped=True,
                    latency_ms=latency_ms, stage_timings_ms=timings_ms, answer_mode="fact_store",
                )

            # 1 & 2. Hybrid retrieval + entity/period scope isolation + Cross-Encoder reranking
            # Scope optional retrieval_lock strictly around local Qdrant/BM25/reranker work so
            # subsequent network LLM calls and guardrails can execute concurrently lock-free.
            lock_ctx: AbstractContextManager[Any] = (
                self.retrieval_lock if self.retrieval_lock is not None else nullcontext()
            )
            search_call_started = time.perf_counter()
            with lock_ctx:
                reranked_dicts = search(
                    query=cleaned_query,
                    top_k=self.rerank_top_k,
                    db_path=self.db_path,
                    use_rerank=True,
                    rerank_candidates=self.retrieve_top_k,
                    reranker_model=self.reranker_model,
                    filter_period=self.config.filter_period,
                    filter_entity=self.config.filter_entity,
                )
            # When search() is monkeypatched in offline tests, ensure retrieval duration is still recorded
            if stage_timings.get("retrieval") == 0.0 and stage_timings.get("rerank") == 0.0:
                stage_timings.set("retrieval", time.perf_counter() - search_call_started)

            if not reranked_dicts:
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer=INSUFFICIENT_CONTEXT_MESSAGE,
                    has_sufficient_context=False,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason="no_candidates",
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                )

            reranked = [
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    source_file=item["source_file"],
                    page=int(item.get("page", 1)),
                    rrf_score=round(float(item.get("rrf_score", item["score"])), 6),
                    rerank_score=round(
                        float(item["rerank_score"])
                        if item.get("rerank_score") is not None
                        else float(item["score"]),
                        6,
                    ),
                    report_period_type=str(item.get("report_period_type", "unknown")),
                    report_year=item.get("report_year"),
                    text=item["text"],
                )
                for item in reranked_dicts
            ]

            rerank_skipped = bool(reranked_dicts[0].get("rerank_skipped", False))
            rerank_degraded = bool(reranked_dicts[0].get("rerank_degraded", False))

            # 3. Guardrail Layer 1: Strict Entity / Reporting Period Match Gate
            if self.config.strict_scope_match and reranked_dicts[0].get("scope_mismatch"):
                reason = str(reranked_dicts[0].get("scope_mismatch_reason") or "")
                refusal = (
                    f"Không đủ dữ liệu khớp kỳ báo cáo hoặc đơn vị được yêu cầu. {reason} "
                    "Hệ thống từ chối trộn báo cáo khác kỳ/khác đơn vị hoặc suy đoán số liệu."
                )
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer=refusal,
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=reranked,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason="scope_or_period_mismatch",
                    rerank_skipped=rerank_skipped,
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                )

            # 3b. Fail-open safety gate when Cross-Encoder reranker degraded:
            # return a safe refusal (never HTTP 500 and never bypassing 0-False-Accept threshold)
            if rerank_degraded:
                logger.warning(
                    "Reranker đang ở chế độ degraded; từ chối an toàn để bảo đảm 0 False Accept.",
                    extra={
                        "error_category": "reranker_degraded",
                        "component": "reranker",
                        "degraded": True,
                    },
                )
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer=(
                        "Bộ xếp hạng Cross-Encoder tạm thời gián đoạn nên hệ thống từ chối xuất "
                        "câu trả lời tự động để tránh sai lệch số liệu. Vui lòng thử lại sau."
                    ),
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=reranked,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason="reranker_degraded",
                    rerank_skipped=True,
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                )

            # 4. Guardrail Layer 2: Configurable Rerank Relevance Gate
            best_score = reranked[0].rerank_score
            if best_score < self.config.min_rerank_score:
                logger.info(
                    "Guardrail từ chối sớm: rerank_score cao nhất (%.4f) < ngưỡng (%.4f).",
                    best_score,
                    self.config.min_rerank_score,
                )
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer=INSUFFICIENT_CONTEXT_MESSAGE,
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=reranked,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason="low_rerank_score",
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                )

            min_ctx = max(self.config.min_context_score, self.config.min_rerank_score * 0.4)
            context_chunks = [c for c in reranked if c.rerank_score >= min_ctx] or reranked[:1]

            # 5. Guardrail Layer 3: Grounded Generation via Gemini / OpenAI / Safe Mock Fallback
            logger.info(
                "Đang sinh câu trả lời bằng provider='%s' (model=%s)...",
                active_provider,
                active_model or "extractive-fallback",
            )
            context_text = _format_context_block(context_chunks)
            reset_last_llm_replay_meta()
            llm_started = time.perf_counter()
            try:
                if active_provider == "gemini":
                    assert active_model is not None
                    llm_payload = _call_gemini(cleaned_query, context_text, model_name=active_model)
                elif active_provider == "openai":
                    assert active_model is not None
                    llm_payload = _call_openai_compatible(cleaned_query, context_text, model_name=active_model)
                else:
                    llm_payload = _generate_mock_extractive_answer(cleaned_query, context_chunks)
            except LLMReplayMissError as exc:
                stage_timings.add("llm", time.perf_counter() - llm_started)
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer=(
                        "Thiếu bản ghi LLM replay cho khóa yêu cầu (trạng thái: needs_live). "
                        "Hệ thống không tự gọi mạng khi RAG_LLM_REPLAY=1."
                    ),
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=reranked,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason="needs_live",
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                    llm_replay_status="needs_live",
                    llm_cache_key=exc.cache_key,
                )
            stage_timings.add("llm", time.perf_counter() - llm_started)
            replay_status, cache_key = get_last_llm_replay_meta()

            # 6. Guardrail Layer 4: Post-generation Citation Verification
            verify_started = time.perf_counter()
            has_context, final_answer, verified_citations, cited_chunks = verify_and_extract_citations(
                answer_text=llm_payload.answer,
                has_sufficient_context=llm_payload.has_sufficient_context,
                allowed_chunks=context_chunks,
            )
            if not has_context:
                stage_timings.add("verify", time.perf_counter() - verify_started)
                reason = (
                    "llm_or_fallback_refused"
                    if not llm_payload.has_sufficient_context
                    else "missing_or_invalid_citations"
                )
                latency_ms, timings_ms = _finish_timings()
                return GeneratedAnswer(
                    query=cleaned_query,
                    answer=final_answer,
                    has_sufficient_context=False,
                    citations=[],
                    retrieved_chunks=reranked,
                    provider=active_provider,
                    llm_model=active_model,
                    number_verification=None,
                    guardrail_reason=reason,
                    latency_ms=latency_ms,
                    stage_timings_ms=timings_ms,
                    llm_replay_status=replay_status,
                    llm_cache_key=cache_key,
                )

            # 7. Guardrail Layer 5: Numeric Existence & Metric-Binding Verification
            num_check = verify_numbers(
                answer=final_answer,
                cited_chunk_texts=[chunk.text for chunk in cited_chunks],
                query=cleaned_query,
                cited_source_files=[chunk.source_file for chunk in cited_chunks],
            )

            # Optional LLM cross-check pass when using a real LLM
            if (
                num_check.ok
                and self.config.enable_llm_metric_check
                and active_provider in {"gemini", "openai"}
                and active_model is not None
            ):
                try:
                    llm_check = _run_llm_metric_verification(
                        provider=active_provider,
                        model_name=active_model,
                        answer=final_answer,
                        cited_chunks=cited_chunks,
                    )
                    if not llm_check.ok:
                        num_check = num_check.model_copy(
                            update={
                                "ok": False,
                                "misattributed_numbers": [
                                    *num_check.misattributed_numbers,
                                    *(llm_check.issues or ["LLM verifier phát hiện gán nhầm chỉ tiêu"]),
                                ],
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Bước kiểm chứng LLM phụ gặp lỗi (giữ kết quả rule-based): %s", exc)

            stage_timings.add("verify", time.perf_counter() - verify_started)

            if not num_check.ok:
                logger.warning(
                    "verify_numbers() không đạt: unverified=%s, misattributed=%s",
                    num_check.unverified_numbers,
                    num_check.misattributed_numbers,
                )
                if self.config.strict_number_verification:
                    issue_parts: list[str] = []
                    if num_check.unverified_numbers:
                        issue_parts.append(
                            f"số liệu không có trong nguồn trích ({', '.join(num_check.unverified_numbers)})"
                        )
                    if num_check.misattributed_numbers:
                        issue_parts.append(
                            f"nghi ngờ gán nhầm chỉ tiêu ({'; '.join(num_check.misattributed_numbers)})"
                        )
                    blocked_msg = (
                        "Cảnh báo kiểm chứng số liệu: phát hiện "
                        + " và ".join(issue_parts)
                        + ". Hệ thống từ chối xuất câu trả lời để tránh sai lệch hoặc gán nhầm chỉ tiêu."
                    )
                    latency_ms, timings_ms = _finish_timings()
                    return GeneratedAnswer(
                        query=cleaned_query,
                        answer=blocked_msg,
                        has_sufficient_context=False,
                        citations=verified_citations,
                        retrieved_chunks=reranked,
                        provider=active_provider,
                        llm_model=active_model,
                        number_verification=num_check,
                        guardrail_reason=(
                            "misattributed_numbers"
                            if num_check.misattributed_numbers and not num_check.unverified_numbers
                            else "unverified_numbers"
                        ),
                        latency_ms=latency_ms,
                        stage_timings_ms=timings_ms,
                        llm_replay_status=replay_status,
                        llm_cache_key=cache_key,
                    )

            latency_ms, timings_ms = _finish_timings()
            return GeneratedAnswer(
                query=cleaned_query,
                answer=final_answer,
                has_sufficient_context=True,
                citations=verified_citations,
                retrieved_chunks=reranked,
                provider=active_provider,
                llm_model=active_model,
                number_verification=num_check,
                guardrail_reason=None,
                latency_ms=latency_ms,
                stage_timings_ms=timings_ms,
                llm_replay_status=replay_status,
                llm_cache_key=cache_key,
            )


def generate_answer(
    query: str,
    db_path: str = DEFAULT_DB_PATH,
    retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K,
    rerank_top_k: int = DEFAULT_RERANK_TOP_K,
    min_rerank_score: float | None = None,
    guardrail_config: GuardrailConfig | None = None,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
    provider: str | None = None,
    llm_model: str | None = None,
    require_llm: bool = False,
) -> GeneratedAnswer:
    """Convenience functional interface for grounded RAG answer generation."""
    generator = RAGAnswerGenerator(
        db_path=db_path,
        reranker_model=reranker_model,
        retrieve_top_k=retrieve_top_k,
        rerank_top_k=rerank_top_k,
        min_rerank_score=min_rerank_score,
        guardrail_config=guardrail_config,
        provider=provider,
        llm_model=llm_model,
        require_llm=require_llm,
    )
    return generator.generate(query)


def _print_result(result: GeneratedAnswer, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        return

    divider = "=" * 78
    provider_label = (
        f"{result.provider} ({result.llm_model})"
        if result.llm_model
        else f"{result.provider} (extractive fallback)"
    )
    print(f"\n{divider}")
    print(f"CÂU HỎI                : {result.query}")
    print(f"provider               : {provider_label}")
    print(f"has_sufficient_context : {result.has_sufficient_context}")
    if result.number_verification is not None:
        nv = result.number_verification
        print(
            f"verify_numbers         : ok={nv.ok} "
            f"(exact={len(nv.exact_numbers)}, derived={len(nv.derived_numbers)}, "
            f"unverified={nv.unverified_numbers}, "
            f"misattributed={nv.misattributed_numbers})"
        )
    if result.guardrail_reason:
        print(f"guardrail_reason       : {result.guardrail_reason}")
    print(f"latency_ms             : {result.latency_ms:.1f} ms")
    print(divider)
    print("CÂU TRẢ LỜI:")
    print(result.answer)

    print(f"\nTRÍCH DẪN ĐÃ XÁC MINH ({len(result.citations)}):")
    if result.citations:
        for cite in result.citations:
            print(
                f"  • [{cite.source_file} | p.{cite.page} | {cite.chunk_id}] "
                f"(rerank_score={cite.rerank_score:.4f})"
            )
    else:
        print("  (Không có trích dẫn)")

    print(f"\nTOP CHUNKS SAU RERANK ({len(result.retrieved_chunks)}):")
    for idx, chunk in enumerate(result.retrieved_chunks, start=1):
        preview = chunk.text.replace("\n", " ").strip()[:115]
        print(
            f"  {idx}. {chunk.chunk_id} ({chunk.source_file}, p.{chunk.page}, "
            f"{chunk.report_period_type}/{chunk.report_year}) | "
            f"rerank={chunk.rerank_score:.4f} | {preview}..."
        )
    print(divider)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reranking Cross-Encoder + Sinh câu trả lời có trích dẫn & Guardrails chống bịa."
    )
    parser.add_argument("--query", action="append", dest="queries", required=True)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--retrieve-top-k", type=int, default=DEFAULT_RETRIEVE_TOP_K)
    parser.add_argument("--rerank-top-k", type=int, default=DEFAULT_RERANK_TOP_K)
    parser.add_argument("--min-rerank-score", type=float, default=None)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--provider", choices=["auto", "gemini", "openai", "mock"], default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Bắt buộc chạy bằng LLM thật (Gemini/OpenAI); báo lỗi nếu thiếu API key.",
    )
    parser.add_argument(
        "--llm-metric-check",
        action="store_true",
        help="Bật thêm bước đối chiếu chỉ tiêu-số liệu bằng LLM thật.",
    )
    parser.add_argument("--no-strict-numbers", action="store_true")
    parser.add_argument("--no-strict-scope", action="store_true")
    parser.add_argument("--json", action="store_true")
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

    config = GuardrailConfig.from_env()
    updates: dict[str, Any] = {}
    if args.min_rerank_score is not None:
        updates["min_rerank_score"] = args.min_rerank_score
    if args.no_strict_numbers:
        updates["strict_number_verification"] = False
    if args.no_strict_scope:
        updates["strict_scope_match"] = False
    if args.llm_metric_check:
        updates["enable_llm_metric_check"] = True
    if updates:
        config = config.model_copy(update=updates)

    generator = RAGAnswerGenerator(
        db_path=args.db_path,
        reranker_model=args.reranker_model,
        retrieve_top_k=args.retrieve_top_k,
        rerank_top_k=args.rerank_top_k,
        guardrail_config=config,
        provider=args.provider,
        llm_model=args.llm_model,
        require_llm=args.require_llm,
    )

    for query in args.queries:
        result = generator.generate(query)
        _print_result(result, as_json=args.json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
