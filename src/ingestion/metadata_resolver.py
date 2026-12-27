"""Document metadata & reporting-period synchronization from ``config/entities.yaml``.

Keeps ``src/ingestion/parse_pdf.py`` and ``src/retrieval/*`` untouched while ensuring:
1. Administrative cover-letter mottos (e.g., ``CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM``)
   do not pollute inferred ``company`` names or auto-discovered ``doc_tags``.
2. Vietnamese accounting standard phrasing (e.g., ``chuẩn mực kế toán, chế độ kế toán
   doanh nghiệp Việt Nam``) resolves cleanly to ``VAS`` instead of ``Không rõ``.
3. Optional entity metadata declared in ``config/entities.yaml`` (``display_name``,
   ``company``, ``period``, ``standard``, ``unit``, ``report_period_type``,
   ``report_quarter``, ``report_year``) synchronizes cleanly into chunk metadata and
   Qdrant payloads, and drives targeted per-file updates in ``incremental_ingest``.
4. Annual audited reports prefixed with a March CBTT cover letter (e.g., signing date
   ``ngày 31 tháng 03 năm 2025``) are not misclassified as ``quarter / Q1``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ingestion.parse_pdf import DocumentMetadata
from src.retrieval.entity_registry import DEFAULT_ENTITIES_CONFIG_PATH, EntityRegistry
from src.retrieval.scope_parser import PeriodType, ReportPeriod, detect_document_period

logger = logging.getLogger("verifiable_rag.ingestion.metadata")

_MOTTO_POLLUTION_RE = re.compile(
    r"(?i)\s*(?:"
    r"cộng\s+hòa\s+xã\s+hội\s+chủ\s+nghĩa\s+việt\s+nam"
    r"|độc\s+lập\s*[-–]\s*tự\s+do\s*[-–]\s*hạnh\s+phúc"
    r").*$"
)
_VAS_PHRASE_RE = re.compile(
    r"(?i)(?:"
    r"\bvas\b"
    r"|chuẩn\s*mực\s*kế\s*toán\s*(?:,\s*chế\s*độ\s*kế\s*toán\s*(?:doanh\s*nghiệp\s*)?)?việt\s*nam"
    r"|chế\s*độ\s*kế\s*toán\s*doanh\s*nghiệp\s*việt\s*nam"
    r"|202/2014|200/2014"
    r"|mẫu\s*số\s*b\s*0[1-9][a-z]?\s*[-–]\s*dn"
    r")"
)
_FILENAME_QUARTER_RE = re.compile(r"(?i)(?:^|[^a-z0-9])(?:q|quy|quý)\s*([1-4])(?:[^a-z0-9]|$)")
_PERIOD_ANNUAL_RE = re.compile(r"(?i)^\s*năm\s*(20[1-3]\d)\s*$")
_PERIOD_QUARTER_RE = re.compile(r"(?i)^\s*(?:q|quý|quy)\s*([1-4])\s*[/\- ]\s*(20[1-3]\d)\s*$")
_ANNUAL_COVER_STRONG_RE = re.compile(
    r"(?i)(?:"
    r"cho\s+năm(?:\s+tài\s+chính)?\s+kết\s+thúc\s+(?:tại\s+)?ngày\s+31\s+tháng\s+12"
    r"|báo\s+cáo\s+tài\s+chính(?:\s+hợp\s+nhất)?(?:\s+đã\s+được)?\s+kiểm\s+toán\s+(?:cho\s+)?năm\s+20[1-3]\d"
    r"|kiểm\s+toán\s+năm\s+20[1-3]\d"
    r")"
)
_EXPLICIT_INTERIM_REPORT_RE = re.compile(
    r"(?i)(?:"
    r"\bquý\s*(?:[1-4]|i{1,3}|iv)\b"
    r"|\bbán\s+niên\b"
    r"|\b(?:ba|sáu|chín|3|6|9)\s+tháng\b"
    r"|kết\s+thúc\s+(?:tại\s+)?ngày\s+(?:31\s+tháng\s+0?3|30\s+tháng\s+0?6|30\s+tháng\s+0?9)"
    r")"
)
_YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")


@dataclass(frozen=True, slots=True)
class EntityMetadataOverride:
    """Optional document metadata attached to an entity entry in ``config/entities.yaml``."""

    canonical_id: str
    display_name: str
    aliases: tuple[str, ...]
    is_standard: bool = False
    company: str | None = None
    period: str | None = None
    standard: str | None = None
    unit: str | None = None
    report_period_type: PeriodType | None = None
    report_quarter: int | None = None
    report_year: int | None = None
    has_explicit_metadata: bool = False
    metadata_hash: str | None = None


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().lower()


def clean_company_name(company: str) -> str:
    """Strip Vietnamese cover-letter national mottos and excess whitespace from company names."""
    cleaned = _MOTTO_POLLUTION_RE.sub("", unicodedata.normalize("NFC", company or "")).strip()
    cleaned = re.sub(r"[\s\-–|:;,]+$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "Không rõ"


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _normalize_period_type(value: Any) -> PeriodType | None:
    raw = _normalize_optional_str(value)
    if raw is None:
        return None
    low = raw.lower()
    if low in {"annual", "year", "nam", "năm"}:
        return "annual"
    if low in {"quarter", "quarterly", "quy", "quý"}:
        return "quarter"
    if low == "unknown":
        return "unknown"
    return None


def load_entity_metadata_overrides(
    entities_config_path: Path | None = DEFAULT_ENTITIES_CONFIG_PATH,
) -> dict[str, EntityMetadataOverride]:
    """Load optional per-entity metadata fields from ``config/entities.yaml``."""
    if entities_config_path is None or not entities_config_path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}

    try:
        raw = yaml.safe_load(entities_config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Không thể đọc metadata từ '%s': %s", entities_config_path, exc)
        return {}

    entities_cfg = raw.get("entities", raw) if isinstance(raw, dict) else {}
    if not isinstance(entities_cfg, dict):
        return {}

    overrides: dict[str, EntityMetadataOverride] = {}
    for canonical_id, cfg in entities_cfg.items():
        if not isinstance(cfg, dict):
            continue
        canon = str(canonical_id).strip().lower()
        if not canon:
            continue
        display_name = str(cfg.get("display_name") or "").strip()
        is_standard = bool(cfg.get("is_standard", False))
        aliases_raw = cfg.get("aliases") or ()
        aliases = tuple(str(a).strip() for a in aliases_raw if str(a).strip())

        company = _normalize_optional_str(cfg.get("company"))
        period = _normalize_optional_str(cfg.get("period"))
        standard = _normalize_optional_str(cfg.get("standard"))
        unit = _normalize_optional_str(cfg.get("unit"))
        report_period_type = _normalize_period_type(cfg.get("report_period_type"))
        report_quarter = int(cfg["report_quarter"]) if cfg.get("report_quarter") is not None else None
        report_year = int(cfg["report_year"]) if cfg.get("report_year") is not None else None

        has_explicit = any(
            val is not None
            for val in (company, period, standard, unit, report_period_type, report_quarter, report_year)
        )
        metadata_hash: str | None = None
        if has_explicit:
            hash_payload = {
                "canonical_id": canon,
                "display_name": display_name,
                "company": company,
                "period": period,
                "standard": standard,
                "unit": unit,
                "report_period_type": report_period_type,
                "report_quarter": report_quarter,
                "report_year": report_year,
            }
            metadata_hash = hashlib.sha256(
                json.dumps(hash_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

        overrides[canon] = EntityMetadataOverride(
            canonical_id=canon,
            display_name=display_name,
            aliases=aliases,
            is_standard=is_standard,
            company=company,
            period=period,
            standard=standard,
            unit=unit,
            report_period_type=report_period_type,
            report_quarter=report_quarter,
            report_year=report_year,
            has_explicit_metadata=has_explicit,
            metadata_hash=metadata_hash,
        )

    return overrides


def _alias_matches_text(alias: str, norm_text: str) -> bool:
    norm_alias = _norm_text(alias).replace("_", " ").replace("-", " ")
    if len(norm_alias) < 2:
        return False
    pattern = rf"(?<![a-z0-9à-ỹ]){re.escape(norm_alias)}(?![a-z0-9à-ỹ])"
    return bool(re.search(pattern, norm_text))


def match_entity_override_for_file(
    source_file: str,
    overrides: Mapping[str, EntityMetadataOverride],
    *,
    opening_text: str = "",
) -> EntityMetadataOverride | None:
    """Match a PDF filename (and optional opening text) to a non-standard entity in YAML."""
    if not overrides:
        return None
    norm_stem = _norm_text(Path(source_file).stem).replace("_", " ").replace("-", " ")
    norm_open = _norm_text(opening_text[:3000]).replace("_", " ").replace("-", " ")

    # Pass 1: match on filename stem first (highest precision, avoids cross-mention noise)
    stem_hits: list[tuple[int, str, EntityMetadataOverride]] = []
    for canon, ov in overrides.items():
        if ov.is_standard:
            continue
        candidates = (canon, *ov.aliases)
        best_len = 0
        for alias in candidates:
            if _alias_matches_text(alias, norm_stem):
                best_len = max(best_len, len(alias))
        if best_len > 0:
            stem_hits.append((best_len, canon, ov))
    if stem_hits:
        stem_hits.sort(key=lambda item: (-item[0], item[1]))
        return stem_hits[0][2]

    # Pass 2: fallback to opening text when filename uses a generic slug (e.g. BCTC-hop-nhat-2024.pdf)
    if norm_open:
        text_hits: list[tuple[int, str, EntityMetadataOverride]] = []
        for canon, ov in overrides.items():
            if ov.is_standard:
                continue
            candidates = (ov.display_name, *ov.aliases)
            best_len = 0
            for alias in candidates:
                if len(alias) >= 3 and _alias_matches_text(alias, norm_open):
                    best_len = max(best_len, len(alias))
            if best_len > 0:
                text_hits.append((best_len, canon, ov))
        if text_hits:
            text_hits.sort(key=lambda item: (-item[0], item[1]))
            return text_hits[0][2]

    return None


def compute_file_metadata_hashes(
    source_files: Sequence[str],
    entities_config_path: Path | None = DEFAULT_ENTITIES_CONFIG_PATH,
) -> dict[str, str | None]:
    """Compute per-file metadata override hashes (``None`` when no YAML metadata override applies)."""
    overrides = load_entity_metadata_overrides(entities_config_path)
    result: dict[str, str | None] = {}
    for fname in source_files:
        matched = match_entity_override_for_file(fname, overrides)
        result[fname] = matched.metadata_hash if matched is not None else None
    return result


def _parse_period_label(
    label: str | None,
) -> tuple[PeriodType | None, int | None, int | None]:
    if not label:
        return None, None, None
    m_ann = _PERIOD_ANNUAL_RE.match(label)
    if m_ann:
        return "annual", None, int(m_ann.group(1))
    m_q = _PERIOD_QUARTER_RE.match(label)
    if m_q:
        return "quarter", int(m_q.group(1)), int(m_q.group(2))
    return None, None, None


def resolve_document_metadata_and_period(
    *,
    source_file: str,
    pages_markdown: Sequence[tuple[int, str]],
    base_meta: DocumentMetadata,
    entities_config_path: Path | None = DEFAULT_ENTITIES_CONFIG_PATH,
    registry: EntityRegistry | None = None,
) -> tuple[DocumentMetadata, ReportPeriod]:
    """Synchronize inferred ``DocumentMetadata`` & ``ReportPeriod`` with ``config/entities.yaml``."""
    opening_3 = "\n".join(md for _, md in pages_markdown[:3])
    opening_15 = "\n".join(md for _, md in pages_markdown[:15])
    norm_stem = _norm_text(Path(source_file).stem)
    file_quarter_match = _FILENAME_QUARTER_RE.search(norm_stem)

    company = clean_company_name(base_meta["company"])
    period = base_meta["period"]
    standard = base_meta["standard"]
    unit = base_meta["unit"]

    if standard in {"", "Không rõ"} and _VAS_PHRASE_RE.search(opening_15):
        standard = "VAS"

    overrides = load_entity_metadata_overrides(entities_config_path)
    matched_override = match_entity_override_for_file(
        source_file,
        overrides,
        opening_text=opening_3,
    )

    if matched_override is not None:
        if matched_override.company:
            company = matched_override.company
        elif matched_override.display_name and (
            matched_override.has_explicit_metadata
            or company == "Không rõ"
            or _norm_text(company) != _norm_text(base_meta["company"])
        ):
            company = matched_override.display_name

        if matched_override.standard:
            standard = matched_override.standard
        if matched_override.unit:
            unit = matched_override.unit
        if matched_override.period and file_quarter_match is None:
            period = matched_override.period

    resolved_meta = DocumentMetadata(
        company=company,
        period=period,
        standard=standard,
        unit=unit,
    )

    # Start from standard scope_parser detection (keeps retrieval code untouched)
    base_period = detect_document_period(source_file, opening_3)
    period_type: PeriodType = base_period.period_type
    quarter: int | None = base_period.quarter
    year: int | None = base_period.year

    # Apply explicit YAML period declarations (when filename has no conflicting Q1..Q4)
    if matched_override is not None and file_quarter_match is None:
        lbl_type, lbl_q, lbl_y = _parse_period_label(matched_override.period)
        if matched_override.report_period_type is not None:
            period_type = matched_override.report_period_type
            quarter = None if period_type == "annual" else matched_override.report_quarter
        elif lbl_type is not None:
            period_type = lbl_type
            quarter = lbl_q
        if matched_override.report_year is not None:
            year = matched_override.report_year
        elif lbl_y is not None:
            year = lbl_y

    # General cover-letter safeguard: if filename has no Q1..Q4, metadata period is "Năm YYYY",
    # and opening pages announce an annual audited report without explicit interim report cues
    # (preventing March CBTT signing dates like "ngày 31 tháng 03 năm 2025" from triggering Q1).
    if file_quarter_match is None and period_type == "quarter":
        lbl_type, _, lbl_y = _parse_period_label(period)
        if (
            lbl_type == "annual"
            and _ANNUAL_COVER_STRONG_RE.search(opening_3)
            and not _EXPLICIT_INTERIM_REPORT_RE.search(opening_3)
        ):
            period_type = "annual"
            quarter = None
            if lbl_y is not None:
                year = lbl_y

    # Collect comparative covered_years across the primary financial statements (pages 1..15)
    covered: set[int] = set(base_period.covered_years)
    if year is not None:
        covered.add(year)
        if str(year - 1) in opening_15:
            covered.add(year - 1)
    elif _YEAR_RE.search(norm_stem):
        stem_year = max(int(y) for y in _YEAR_RE.findall(norm_stem))
        year = stem_year
        covered.add(stem_year)

    resolved_period = ReportPeriod(
        period_type=period_type,
        quarter=None if period_type == "annual" else quarter,
        year=year,
        covered_years=tuple(sorted(covered)),
    )

    if registry is not None and matched_override is not None:
        registry.register_entity(
            matched_override.canonical_id,
            aliases=matched_override.aliases,
            display_name=company,
            is_standard=matched_override.is_standard,
        )

    return resolved_meta, resolved_period
