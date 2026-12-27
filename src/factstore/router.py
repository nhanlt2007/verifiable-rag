"""Deterministic Fact Store router & answer composer behind ``RAG_FACT_STORE=on|off`` (Phase B2/B4).

Routing contract:
1. ``RAG_FACT_STORE != "on"`` -> bypass completely (zero behavior change vs pre-Phase-B RAG).
2. Non-BCTC metric (``config/metric_synonyms.yaml::non_bctc_metrics``) -> deterministic refusal
   with explicit reason (no LLM call).
3. Qualitative/note queries, separate-vs-consolidated queries, unknown entities, or
   out-of-scope (company, period, standard) -> fall back cleanly to existing RAG guardrails
   (preserves exact existing refusal behavior, 0 False Accept).
4. Company whose matched filing has ``fact_store_enabled=False`` (e.g., scan PDFs below 90%) ->
   fall back cleanly to RAG (NEVER refuse for missing fact_store parse).
5. Unmapped metric or flagged/null fact record -> fall back cleanly to RAG.
6. Unambiguous / multi-metric / ambiguous-with-disclosure / dual-standard (VAS+IFRS) /
   cross-period diff & percentage / multi-company comparison on unflagged facts ->
   deterministic Vietnamese answer with explicit provenance & formula, verified by B4
   ``verify_fact_answer_provenance``, ZERO LLM calls!
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.facts.schema import DEFAULT_FACTS_DB_PATH, FactRecord, FileStatusRecord
from src.facts.store import FactStore
from src.factstore.calculator import (
    CalculationProvenance,
    compute_company_comparison,
    compute_period_diff,
    format_fact_value,
)
from src.factstore.parser import ParsedFactQuery, parse_fact_query
from src.factstore.synonyms import (
    DEFAULT_METRIC_SYNONYMS_PATH,
    MetricSpec,
    MetricSynonymCatalog,
    load_metric_synonyms,
)
from src.factstore.verifier import FactProvenanceCheck, verify_fact_answer_provenance
from src.retrieval.entity_registry import EntityRegistry, get_default_registry

logger = logging.getLogger("verifiable_rag.factstore")


def is_fact_store_enabled() -> bool:
    """Return True iff ``RAG_FACT_STORE`` env flag is explicitly enabled (``on|1|true``)."""
    raw = os.getenv("RAG_FACT_STORE", "off")
    return raw.strip().lower() in {"on", "1", "true", "yes"}


@dataclass(slots=True)
class FactRouteResult:
    """Decision returned by ``FactStoreRouter.route(query)``."""

    action: Literal["answer", "refuse", "fallback_rag"]
    reason: str
    answer: str = ""
    guardrail_reason: str | None = None
    used_facts: list[FactRecord] = field(default_factory=list)
    calculations: list[CalculationProvenance] = field(default_factory=list)
    fact_provenance: dict[str, Any] | None = None
    provenance_check: FactProvenanceCheck | None = None
    parsed_query: ParsedFactQuery | None = None


def _file_standard(fs: FileStatusRecord, file_facts: Sequence[FactRecord], reg: EntityRegistry) -> str:
    tags = reg.detect_entity_tags(f"{fs.company} {fs.source_file}")
    if "ifrs" in tags or (file_facts and all(f.statement.startswith("IFRS_") for f in file_facts)):
        return "IFRS"
    return "VAS"


def _cite(rec: FactRecord) -> str:
    code = rec.line_code or "N/A"
    return f"[{rec.source_file} | p.{rec.page} | mã {code} | {rec.chunk_id}]"


def _period_label_vi(rec: FactRecord) -> str:
    if rec.statement in {"B01", "IFRS_BS"}:
        if rec.period_end:
            y, m, d = rec.period_end.split("-")
            return f"tại ngày {d}/{m}/{y}"
        return "kỳ báo cáo"
    if rec.period_end:
        y, m, d = rec.period_end.split("-")
        if rec.period_type == "quarter":
            q = {"03": "1", "06": "2", "09": "3", "12": "4"}.get(m, "")
            return f"quý {q} năm {y}" if q else f"kỳ kết thúc {d}/{m}/{y}"
        if rec.period_type == "cumulative":
            if m == "12":
                return f"lũy kế cả năm {y}"
            months = {"03": "3", "06": "6", "09": "9"}.get(m, m)
            return f"lũy kế {months} tháng năm {y}"
        return f"năm {y}"
    return "kỳ báo cáo"


def _fact_to_provenance_dict(rec: FactRecord, standard: str) -> dict[str, Any]:
    return {
        "fact_id": rec.fact_id,
        "company": rec.company,
        "standard": standard,
        "statement": rec.statement,
        "line_code": rec.line_code,
        "label_raw": rec.label_raw,
        "label_norm": rec.label_norm,
        "period_type": rec.period_type,
        "period_end": rec.period_end,
        "column_role": rec.column_role,
        "value_vnd": rec.value_vnd,
        "unit_raw": rec.unit_raw,
        "source_file": rec.source_file,
        "page": rec.page,
        "chunk_id": rec.chunk_id,
        "raw_line": rec.raw_line,
    }


def _find_fact(
    file_facts: Sequence[FactRecord],
    *,
    statement: str,
    line_code: str,
    fallback_codes: Sequence[str],
    period_end: str | None,
    role_prefs: Sequence[str],
    allow_opening_jan1: bool = False,
) -> tuple[Literal["ok", "flagged", "missing"], FactRecord | None]:
    """Find a matching fact for ``(statement, line_code, period_end, role)`` enforcing unflagged safety."""
    if not statement or not line_code:
        return "missing", None

    codes_to_try = [line_code, *fallback_codes]
    # Prepare acceptable period_ends (e.g. B01 opening balance 2024-01-01 == 2023-12-31)
    valid_pends: set[str] = set()
    if period_end:
        valid_pends.add(period_end)
        if allow_opening_jan1 and period_end.endswith("-12-31"):
            next_y = int(period_end[:4]) + 1
            valid_pends.add(f"{next_y:04d}-01-01")

    for target_code in codes_to_try:
        candidates = [
            f
            for f in file_facts
            if f.statement == statement
            and f.line_code == target_code
            and (not valid_pends or f.period_end in valid_pends)
        ]
        if not candidates:
            continue

        # Order candidates by preferred column_role
        role_rank = {r: idx for idx, r in enumerate(role_prefs)}
        filtered = [c for c in candidates if c.column_role in role_rank]
        if not filtered:
            continue
        filtered.sort(key=lambda c: (role_rank[c.column_role], c.page, c.fact_id or 0))
        chosen = filtered[0]

        # Strict B2 rule: flagged or null facts MUST NOT be answered deterministically -> fall back to RAG
        if chosen.flags or chosen.value_vnd is None:
            return "flagged", chosen
        return "ok", chosen

    return "missing", None


def _role_prefs_for_query(
    parsed: ParsedFactQuery,
    statement: str,
    *,
    is_prior: bool = False,
) -> tuple[str, ...]:
    if statement in {"B01", "IFRS_BS"}:
        if is_prior:
            return ("prior", "current")
        return ("current", "prior")
    if statement in {"B02", "IFRS_IS"}:
        if parsed.wants_quarter_only:
            return ("quarter_prior",) if is_prior else ("quarter_current", "quarter_prior")
        if parsed.wants_cumulative:
            return (
                ("cumulative_prior", "prior")
                if is_prior
                else ("cumulative_current", "current", "cumulative_prior", "prior")
            )
        # Annual / unspecified B02: prefer annual current/prior, then cumulative year-end (for Q4 reports)
        if is_prior:
            return ("prior", "cumulative_prior")
        return ("current", "cumulative_current", "prior", "cumulative_prior")
    # B03 / IFRS_CF
    if is_prior:
        return ("prior", "cumulative_prior", "quarter_prior")
    return ("current", "cumulative_current", "quarter_current", "prior", "cumulative_prior")


class FactStoreRouter:
    """Read-only deterministic router over SQLite ``data/facts.db``."""

    def __init__(
        self,
        *,
        db_path: Path | str = DEFAULT_FACTS_DB_PATH,
        synonyms_path: Path = DEFAULT_METRIC_SYNONYMS_PATH,
        registry: EntityRegistry | None = None,
    ) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        self.synonyms_path = synonyms_path
        self._registry = registry
        self._synonyms: MetricSynonymCatalog | None = None

    def _get_registry(self) -> EntityRegistry:
        if self._registry is None:
            self._registry = get_default_registry()
        return self._registry

    def _get_synonyms(self) -> MetricSynonymCatalog:
        if self._synonyms is None:
            self._synonyms = load_metric_synonyms(self.synonyms_path)
        return self._synonyms

    def _load_db_snapshot(
        self,
    ) -> tuple[list[FileStatusRecord], dict[str, list[FactRecord]]] | None:
        if str(self.db_path) != ":memory:" and not Path(self.db_path).exists():
            return None
        try:
            with FactStore(self.db_path, read_only=True) as store:
                statuses = store.query_file_statuses()
                all_facts = store.query_facts()
        except sqlite3.Error as exc:
            logger.warning("Không thể đọc facts.db (%s); fallback an toàn sang RAG.", exc)
            return None

        facts_by_file: dict[str, list[FactRecord]] = {}
        for f in all_facts:
            facts_by_file.setdefault(f.source_file, []).append(f)

        # Backfill synthetic enabled statuses if a unit-test DB didn't populate file_status
        if not statuses and facts_by_file:
            statuses = [
                FileStatusRecord(
                    source_file=sf,
                    company=fl[0].company,
                    is_scan_ocr=False,
                    data_rows=len(fl),
                    parsed_rows=len(fl),
                    parse_rate=1.0,
                    total_facts=len(fl),
                    facts_with_period_end=sum(1 for x in fl if x.period_end is not None),
                    period_end_rate=1.0,
                    identity_total=1,
                    identity_passed=1,
                    identity_pass_rate=1.0,
                    fact_store_enabled=True,
                    reason="test_db_default_enabled",
                )
                for sf, fl in sorted(facts_by_file.items())
            ]
        return statuses, facts_by_file

    def _resolve_company_files(
        self,
        company_tag: str,
        explicit_standard: str | None,
        statuses: Sequence[FileStatusRecord],
        facts_by_file: dict[str, list[FactRecord]],
        reg: EntityRegistry,
    ) -> tuple[str, list[tuple[FileStatusRecord, str]]]:
        """Return ``(status_code, [(FileStatusRecord, standard), ...])`` for one company tag."""
        matched: list[tuple[FileStatusRecord, str]] = []
        for fs in statuses:
            ftags = reg.detect_entity_tags(f"{fs.company} {fs.source_file}")
            if company_tag in ftags:
                std = _file_standard(fs, facts_by_file.get(fs.source_file, ()), reg)
                matched.append((fs, std))

        if not matched:
            return "company_not_in_db", []

        if explicit_standard is not None:
            std_matched = [(fs, std) for fs, std in matched if std == explicit_standard]
            if not std_matched:
                return "standard_not_in_db", []
            enabled = [(fs, std) for fs, std in std_matched if fs.fact_store_enabled]
            if not enabled:
                return "company_fact_store_disabled", []
            return "ok", enabled

        # No explicit standard requested -> inspect all files with BCTC tables for this company
        with_tables = [(fs, std) for fs, std in matched if fs.data_rows > 0]
        if not with_tables:
            return "company_fact_store_disabled", []
        enabled = [(fs, std) for fs, std in with_tables if fs.fact_store_enabled]
        if not enabled:
            return "company_fact_store_disabled", []
        return "ok", enabled

    def route(self, query: str) -> FactRouteResult:
        """Route a user query deterministically through ``data/facts.db`` or fall back to RAG."""
        reg = self._get_registry()
        syn_cat = self._get_synonyms()
        parsed = parse_fact_query(query, registry=reg, synonyms=syn_cat)

        # 1. Explicit non-BCTC metric -> deterministic refusal with clear reason
        if parsed.non_bctc_hit is not None:
            rule = parsed.non_bctc_hit
            msg = (
                f"Không đủ dữ liệu trong các báo cáo tài chính hiện có: {rule.reason} "
                "Hệ thống từ chối suy đoán hoặc cung cấp số liệu ngoài báo cáo tài chính."
            )
            return FactRouteResult(
                action="refuse",
                reason=f"non_bctc_metric:{rule.key}",
                answer=msg,
                guardrail_reason="non_bctc_metric",
                fact_provenance={
                    "mode": "fact_store_refusal",
                    "route_reason": f"non_bctc_metric:{rule.key}",
                    "non_bctc_key": rule.key,
                    "non_bctc_reason": rule.reason,
                    "facts": [],
                    "calculations": [],
                    "provenance_verified": True,
                },
                parsed_query=parsed,
            )

        # 2. Qualitative notes, separate-statement traps, FPT Corp trap, or missing company -> RAG
        if parsed.asks_qualitative:
            return FactRouteResult(action="fallback_rag", reason="qualitative_query", parsed_query=parsed)
        if parsed.asks_separate_statement:
            return FactRouteResult(action="fallback_rag", reason="separate_statement_query", parsed_query=parsed)
        if parsed.has_fpt_corp_trap:
            return FactRouteResult(action="fallback_rag", reason="parent_group_entity_trap", parsed_query=parsed)
        if not parsed.company_tags:
            return FactRouteResult(action="fallback_rag", reason="no_known_company_detected", parsed_query=parsed)
        if not parsed.metrics:
            return FactRouteResult(action="fallback_rag", reason="unmapped_metric", parsed_query=parsed)

        # Load read-only SQLite snapshot (fail-open to RAG on any SQLite error)
        snap = self._load_db_snapshot()
        if snap is None:
            return FactRouteResult(action="fallback_rag", reason="fact_store_unavailable", parsed_query=parsed)
        statuses, facts_by_file = snap

        # 3. Multi-company comparison branch
        if parsed.operation == "compare_companies" and len(parsed.company_tags) >= 2:
            return self._handle_company_comparison(parsed, statuses, facts_by_file, reg)

        # Must target exactly 1 company for single-company lookup / diff
        if len(parsed.company_tags) != 1:
            return FactRouteResult(action="fallback_rag", reason="multiple_companies_non_compare", parsed_query=parsed)

        company_tag = parsed.company_tags[0]
        status_code, enabled_files = self._resolve_company_files(
            company_tag,
            parsed.explicit_standard,
            statuses,
            facts_by_file,
            reg,
        )
        if status_code != "ok" or not enabled_files:
            return FactRouteResult(action="fallback_rag", reason=status_code, parsed_query=parsed)

        if parsed.period_end is None:
            return FactRouteResult(action="fallback_rag", reason="period_unspecified", parsed_query=parsed)

        # 4. Cross-period diff / percentage calculation branch
        if parsed.operation in {"diff", "pct_change"}:
            return self._handle_period_diff(parsed, enabled_files, facts_by_file)

        # 5. Single or multi-metric deterministic lookup (with ambiguity & dual VAS/IFRS handling)
        return self._handle_lookup(parsed, enabled_files, facts_by_file)

    def _collect_secondary_disclosures(
        self,
        metric: MetricSpec,
        primary_rec: FactRecord,
        std: str,
        file_facts: Sequence[FactRecord],
        parsed: ParsedFactQuery,
    ) -> tuple[list[str], list[FactRecord]]:
        if not metric.ambiguous:
            return [], []
        sec_codes = metric.secondary_codes_ifrs if std == "IFRS" else metric.secondary_codes_vas
        notes: list[str] = []
        extra_facts: list[FactRecord] = []
        role_prefs = _role_prefs_for_query(parsed, primary_rec.statement, is_prior=False)
        for sc in sec_codes:
            if sc == primary_rec.line_code:
                continue
            st, sec_rec = _find_fact(
                file_facts,
                statement=primary_rec.statement,
                line_code=sc,
                fallback_codes=(),
                period_end=primary_rec.period_end,
                role_prefs=role_prefs,
            )
            if st == "ok" and sec_rec is not None and sec_rec.value_vnd != primary_rec.value_vnd:
                clean_lbl = re.sub(r"^\s*(?:[0-9]+\.|[IVXLCDM]+\.|[A-Z]\.)\s*", "", sec_rec.label_raw).strip()
                notes.append(
                    f"{clean_lbl or sec_rec.label_raw} (mã {sec_rec.line_code}): {format_fact_value(sec_rec)} {_cite(sec_rec)}"
                )
                extra_facts.append(sec_rec)
        return notes, extra_facts

    def _finalize_answer(
        self,
        *,
        answer_text: str,
        route_reason: str,
        used_facts: list[FactRecord],
        standards_by_fact: dict[int, str],
        calculations: list[CalculationProvenance],
        ambiguity_disclosed: bool,
        parsed: ParsedFactQuery,
    ) -> FactRouteResult:
        # Phase B4: deterministic provenance verification BEFORE emitting answer
        prov_chk = verify_fact_answer_provenance(answer_text, used_facts, calculations)
        if not prov_chk.ok:
            logger.warning(
                "Fact Store provenance check failed (unverified=%s); falling back safely to RAG.",
                prov_chk.unverified_numbers,
            )
            return FactRouteResult(
                action="fallback_rag",
                reason="fact_provenance_check_failed",
                provenance_check=prov_chk,
                parsed_query=parsed,
            )

        provenance = {
            "mode": "fact_store",
            "route_reason": route_reason,
            "ambiguity_disclosed": ambiguity_disclosed,
            "provenance_verified": True,
            "facts": [
                _fact_to_provenance_dict(f, standards_by_fact.get(id(f), "VAS"))
                for f in used_facts
            ],
            "calculations": [c.to_dict() for c in calculations],
        }
        return FactRouteResult(
            action="answer",
            reason=route_reason,
            answer=answer_text,
            used_facts=used_facts,
            calculations=calculations,
            fact_provenance=provenance,
            provenance_check=prov_chk,
            parsed_query=parsed,
        )

    def _handle_lookup(
        self,
        parsed: ParsedFactQuery,
        enabled_files: Sequence[tuple[FileStatusRecord, str]],
        facts_by_file: dict[str, list[FactRecord]],
    ) -> FactRouteResult:
        # Check which enabled files have clean unflagged facts for ALL requested metrics
        matched_bundles: list[tuple[FileStatusRecord, str, list[tuple[MetricSpec, FactRecord, list[str], list[FactRecord]]]]] = []
        saw_flagged = False

        for fs, std in enabled_files:
            ff = facts_by_file.get(fs.source_file, [])
            metric_hits: list[tuple[MetricSpec, FactRecord, list[str], list[FactRecord]]] = []
            bundle_ok = True
            for metric in parsed.metrics:
                stmt = metric.statement_ifrs if std == "IFRS" else metric.statement_vas
                code = metric.line_code_ifrs if std == "IFRS" else metric.line_code_vas
                fb_codes = () if std == "IFRS" else metric.fallback_codes_vas
                role_prefs = _role_prefs_for_query(parsed, stmt, is_prior=False)
                st, rec = _find_fact(
                    ff,
                    statement=stmt,
                    line_code=code,
                    fallback_codes=fb_codes,
                    period_end=parsed.period_end,
                    role_prefs=role_prefs,
                )
                if st == "flagged":
                    saw_flagged = True
                    bundle_ok = False
                    break
                if st != "ok" or rec is None:
                    bundle_ok = False
                    break
                sec_notes, sec_facts = self._collect_secondary_disclosures(metric, rec, std, ff, parsed)
                metric_hits.append((metric, rec, sec_notes, sec_facts))

            if bundle_ok and metric_hits:
                matched_bundles.append((fs, std, metric_hits))

        if not matched_bundles:
            return FactRouteResult(
                action="fallback_rag",
                reason="flagged_fact_fallback" if saw_flagged else "period_or_metric_not_in_fact_store",
                parsed_query=parsed,
            )

        used_facts: list[FactRecord] = []
        standards_by_fact: dict[int, str] = {}
        sentences: list[str] = []
        ambiguity_disclosed = False
        is_dual_std = len({std for _, std, _ in matched_bundles}) >= 2

        for fs, std, metric_hits in matched_bundles:
            std_tag = f" [Chuẩn mực {std}]" if (is_dual_std or std == "IFRS") else ""
            for metric, rec, sec_notes, sec_facts in metric_hits:
                used_facts.append(rec)
                standards_by_fact[id(rec)] = std
                p_lbl = _period_label_vi(rec)
                line = (
                    f"{metric.display_vi} của {fs.company} {p_lbl}{std_tag} là "
                    f"**{format_fact_value(rec)}** {_cite(rec)}."
                )
                if sec_notes:
                    ambiguity_disclosed = True
                    for sf_rec in sec_facts:
                        used_facts.append(sf_rec)
                        standards_by_fact[id(sf_rec)] = std
                    line += " Lưu ý phân tách cấu phần: " + "; ".join(sec_notes) + "."
                sentences.append(line)

        if is_dual_std:
            route_reason = "dual_standard_vas_ifrs"
        elif ambiguity_disclosed:
            route_reason = "ambiguous_with_disclosure"
        elif len(parsed.metrics) > 1:
            route_reason = "multi_metric_lookup"
        else:
            route_reason = "exact_lookup"

        return self._finalize_answer(
            answer_text="\n".join(sentences),
            route_reason=route_reason,
            used_facts=used_facts,
            standards_by_fact=standards_by_fact,
            calculations=[],
            ambiguity_disclosed=ambiguity_disclosed,
            parsed=parsed,
        )

    def _handle_period_diff(
        self,
        parsed: ParsedFactQuery,
        enabled_files: Sequence[tuple[FileStatusRecord, str]],
        facts_by_file: dict[str, list[FactRecord]],
    ) -> FactRouteResult:
        if len(parsed.metrics) != 1 or parsed.prior_period_end is None:
            return FactRouteResult(action="fallback_rag", reason="unsupported_diff_shape", parsed_query=parsed)

        metric = parsed.metrics[0]
        matched: list[tuple[FileStatusRecord, str, FactRecord, FactRecord, list[str], list[FactRecord]]] = []
        saw_flagged = False

        for fs, std in enabled_files:
            ff = facts_by_file.get(fs.source_file, [])
            stmt = metric.statement_ifrs if std == "IFRS" else metric.statement_vas
            code = metric.line_code_ifrs if std == "IFRS" else metric.line_code_vas
            fb_codes = () if std == "IFRS" else metric.fallback_codes_vas

            cur_roles = _role_prefs_for_query(parsed, stmt, is_prior=False)
            pri_roles = _role_prefs_for_query(parsed, stmt, is_prior=True)

            st_cur, rec_cur = _find_fact(
                ff,
                statement=stmt,
                line_code=code,
                fallback_codes=fb_codes,
                period_end=parsed.period_end,
                role_prefs=cur_roles,
            )
            st_pri, rec_pri = _find_fact(
                ff,
                statement=stmt,
                line_code=code,
                fallback_codes=fb_codes,
                period_end=parsed.prior_period_end,
                role_prefs=pri_roles,
                allow_opening_jan1=(stmt in {"B01", "IFRS_BS"}),
            )
            if st_cur == "flagged" or st_pri == "flagged":
                saw_flagged = True
                continue
            if st_cur == "ok" and st_pri == "ok" and rec_cur is not None and rec_pri is not None:
                sec_notes, sec_facts = self._collect_secondary_disclosures(metric, rec_cur, std, ff, parsed)
                matched.append((fs, std, rec_cur, rec_pri, sec_notes, sec_facts))

        if not matched:
            return FactRouteResult(
                action="fallback_rag",
                reason="flagged_fact_fallback" if saw_flagged else "period_pair_not_in_fact_store",
                parsed_query=parsed,
            )

        used_facts: list[FactRecord] = []
        standards_by_fact: dict[int, str] = {}
        calcs: list[CalculationProvenance] = []
        sentences: list[str] = []
        ambiguity_disclosed = False
        is_dual_std = len({std for _, std, *_ in matched}) >= 2

        for fs, std, rec_cur, rec_pri, sec_notes, sec_facts in matched:
            calc = compute_period_diff(rec_cur, rec_pri, include_pct=True)
            calcs.append(calc)
            used_facts.extend([rec_cur, rec_pri])
            standards_by_fact[id(rec_cur)] = std
            standards_by_fact[id(rec_pri)] = std

            direction = "tăng" if calc.result_vnd > 0 else ("giảm" if calc.result_vnd < 0 else "không đổi")
            std_tag = f" [Chuẩn mực {std}]" if (is_dual_std or std == "IFRS") else ""
            cur_lbl = _period_label_vi(rec_cur)
            pri_lbl = _period_label_vi(rec_pri)
            line = (
                f"{metric.display_vi} của {fs.company}{std_tag} {cur_lbl} đạt **{format_fact_value(rec_cur)}** "
                f"{_cite(rec_cur)}, so với {pri_lbl} là **{format_fact_value(rec_pri)}** {_cite(rec_pri)}: "
                f"{direction} theo công thức `{calc.formula}`."
            )
            if sec_notes:
                ambiguity_disclosed = True
                for sf_rec in sec_facts:
                    used_facts.append(sf_rec)
                    standards_by_fact[id(sf_rec)] = std
                line += " Lưu ý phân tách cấu phần (kỳ hiện tại): " + "; ".join(sec_notes) + "."
            sentences.append(line)

        return self._finalize_answer(
            answer_text="\n".join(sentences),
            route_reason="period_pct_change" if parsed.wants_pct else "period_diff",
            used_facts=used_facts,
            standards_by_fact=standards_by_fact,
            calculations=calcs,
            ambiguity_disclosed=ambiguity_disclosed,
            parsed=parsed,
        )

    def _handle_company_comparison(
        self,
        parsed: ParsedFactQuery,
        statuses: Sequence[FileStatusRecord],
        facts_by_file: dict[str, list[FactRecord]],
        reg: EntityRegistry,
    ) -> FactRouteResult:
        if len(parsed.company_tags) != 2 or len(parsed.metrics) != 1 or parsed.period_end is None:
            return FactRouteResult(action="fallback_rag", reason="unsupported_company_compare_shape", parsed_query=parsed)

        metric = parsed.metrics[0]
        picked: list[tuple[FileStatusRecord, str, FactRecord]] = []
        for ctag in parsed.company_tags:
            sc, enabled = self._resolve_company_files(ctag, parsed.explicit_standard, statuses, facts_by_file, reg)
            if sc != "ok" or not enabled:
                return FactRouteResult(action="fallback_rag", reason=f"compare_{sc}", parsed_query=parsed)
            found_one: tuple[FileStatusRecord, str, FactRecord] | None = None
            for fs, std in enabled:
                ff = facts_by_file.get(fs.source_file, [])
                stmt = metric.statement_ifrs if std == "IFRS" else metric.statement_vas
                code = metric.line_code_ifrs if std == "IFRS" else metric.line_code_vas
                fb_codes = () if std == "IFRS" else metric.fallback_codes_vas
                role_prefs = _role_prefs_for_query(parsed, stmt, is_prior=False)
                st, rec = _find_fact(
                    ff,
                    statement=stmt,
                    line_code=code,
                    fallback_codes=fb_codes,
                    period_end=parsed.period_end,
                    role_prefs=role_prefs,
                )
                if st == "ok" and rec is not None:
                    found_one = (fs, std, rec)
                    break
            if found_one is None:
                return FactRouteResult(action="fallback_rag", reason="compare_fact_missing_or_flagged", parsed_query=parsed)
            picked.append(found_one)

        (fs_a, std_a, rec_a), (fs_b, std_b, rec_b) = picked[0], picked[1]
        calc = compute_company_comparison(rec_a, rec_b)
        answer = (
            f"So sánh {metric.display_vi} ({_period_label_vi(rec_a)}):\n"
            f"- {fs_a.company} [{std_a}]: **{format_fact_value(rec_a)}** {_cite(rec_a)}\n"
            f"- {fs_b.company} [{std_b}]: **{format_fact_value(rec_b)}** {_cite(rec_b)}\n"
            f"- Chênh lệch (công thức quy đổi đồng nhất): `{calc.formula}`."
        )
        return self._finalize_answer(
            answer_text=answer,
            route_reason="company_comparison",
            used_facts=[rec_a, rec_b],
            standards_by_fact={id(rec_a): std_a, id(rec_b): std_b},
            calculations=[calc],
            ambiguity_disclosed=False,
            parsed=parsed,
        )
