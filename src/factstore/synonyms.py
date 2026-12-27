"""Metric synonym catalog loader and longest-span Vietnamese matcher (Phase B1/B2)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.facts.statement_classifier import strip_diacritics

DEFAULT_METRIC_SYNONYMS_PATH = Path("config/metric_synonyms.yaml")


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Canonical financial metric specification loaded from ``config/metric_synonyms.yaml``."""

    key: str
    display_vi: str
    statement_vas: str
    line_code_vas: str
    statement_ifrs: str
    line_code_ifrs: str
    fallback_codes_vas: tuple[str, ...] = ()
    ambiguous: bool = False
    ambiguity_note: str = ""
    secondary_codes_vas: tuple[str, ...] = ()
    secondary_codes_ifrs: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NonBctcMetricRule:
    """Rule for indicators not disclosed on primary Vietnamese/IFRS financial statements."""

    key: str
    reason: str
    patterns: tuple[str, ...]


class MetricSynonymCatalog:
    """In-memory catalog matching Vietnamese (accented & ASCII) financial metric phrases."""

    def __init__(
        self,
        metrics: dict[str, MetricSpec],
        non_bctc_rules: list[NonBctcMetricRule],
    ) -> None:
        self.metrics = metrics
        self.non_bctc_rules = non_bctc_rules

        # Build longest-first compiled patterns (both NFC accented and ASCII-folded)
        accented_entries: list[tuple[int, str, re.Pattern[str], MetricSpec]] = []
        ascii_entries: list[tuple[int, str, re.Pattern[str], MetricSpec]] = []
        for spec in metrics.values():
            seen_nfc: set[str] = set()
            seen_asc: set[str] = set()
            for syn in spec.synonyms:
                nfc = re.sub(r"\s+", " ", unicodedata.normalize("NFC", syn).strip().lower())
                asc = strip_diacritics(syn)
                if nfc and nfc not in seen_nfc:
                    seen_nfc.add(nfc)
                    pat = re.compile(rf"(?<![0-9a-zà-ỹ]){re.escape(nfc)}(?![0-9a-zà-ỹ])")
                    accented_entries.append((len(nfc), nfc, pat, spec))
                if asc and asc not in seen_asc:
                    seen_asc.add(asc)
                    pat_a = re.compile(rf"(?<![0-9a-z]){re.escape(asc)}(?![0-9a-z])")
                    ascii_entries.append((len(asc), asc, pat_a, spec))

        accented_entries.sort(key=lambda item: (-item[0], item[1]))
        ascii_entries.sort(key=lambda item: (-item[0], item[1]))
        self._accented_patterns = accented_entries
        self._ascii_patterns = ascii_entries

        self._non_bctc_compiled: list[tuple[NonBctcMetricRule, list[tuple[bool, re.Pattern[str]]]]] = []
        for rule in non_bctc_rules:
            pats: list[tuple[bool, re.Pattern[str]]] = []
            for p in rule.patterns:
                nfc = re.sub(r"\s+", " ", unicodedata.normalize("NFC", p).strip().lower())
                if not nfc:
                    continue
                # If pattern carries Vietnamese diacritics, match on NFC accented text so
                # "dự phóng" (forecast) never collides with "dự phòng" (provisions).
                has_diacritics = strip_diacritics(nfc) != nfc
                if has_diacritics:
                    pats.append((True, re.compile(rf"(?<![0-9a-zà-ỹ]){re.escape(nfc)}(?![0-9a-zà-ỹ])")))
                else:
                    pats.append((False, re.compile(rf"(?<![0-9a-z]){re.escape(nfc)}(?![0-9a-z])")))
            self._non_bctc_compiled.append((rule, pats))

    def detect_non_bctc(self, query: str) -> NonBctcMetricRule | None:
        """Return matching ``NonBctcMetricRule`` if query asks for an out-of-BCTC metric."""
        nfc_q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", query).strip().lower())
        asc_q = strip_diacritics(query)
        for rule, pats in self._non_bctc_compiled:
            for use_nfc, regex in pats:
                target = nfc_q if use_nfc else asc_q
                if regex.search(target):
                    return rule
        return None

    def match_metrics(self, query: str) -> list[MetricSpec]:
        """Match non-overlapping financial metric phrases (longest match first, preserves query order)."""
        nfc_q = re.sub(r"\s+", " ", unicodedata.normalize("NFC", query).strip().lower())
        asc_q = strip_diacritics(query)
        # Prefer NFC accented matching when query contains Vietnamese diacritics; fall back to ASCII
        has_vi = asc_q != nfc_q
        target = nfc_q if has_vi else asc_q
        candidates = self._accented_patterns if has_vi else self._ascii_patterns

        occupied: list[tuple[int, int]] = []
        hits: list[tuple[int, MetricSpec]] = []

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in occupied)

        for _, _, pat, spec in candidates:
            for m in pat.finditer(target):
                if _overlaps(m.start(), m.end()):
                    continue
                occupied.append((m.start(), m.end()))
                hits.append((m.start(), spec))
                break

        # If accented search found nothing on a mixed query (e.g. unaccented metric + accented prose), try ASCII
        if not hits and has_vi:
            for _, _, pat, spec in self._ascii_patterns:
                for m in pat.finditer(asc_q):
                    if _overlaps(m.start(), m.end()):
                        continue
                    occupied.append((m.start(), m.end()))
                    hits.append((m.start(), spec))
                    break

        hits.sort(key=lambda pair: pair[0])
        deduped: list[MetricSpec] = []
        seen_keys: set[str] = set()
        for _, spec in hits:
            if spec.key not in seen_keys:
                seen_keys.add(spec.key)
                deduped.append(spec)
        return deduped


def load_metric_synonyms(path: Path = DEFAULT_METRIC_SYNONYMS_PATH) -> MetricSynonymCatalog:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    metrics: dict[str, MetricSpec] = {}
    for key, cfg in (raw.get("metrics") or {}).items():
        metrics[str(key)] = MetricSpec(
            key=str(key),
            display_vi=str(cfg.get("display_vi") or key),
            statement_vas=str(cfg.get("statement_vas") or ""),
            line_code_vas=str(cfg.get("line_code_vas") or ""),
            statement_ifrs=str(cfg.get("statement_ifrs") or ""),
            line_code_ifrs=str(cfg.get("line_code_ifrs") or ""),
            fallback_codes_vas=tuple(str(c) for c in (cfg.get("fallback_codes_vas") or [])),
            ambiguous=bool(cfg.get("ambiguous", False)),
            ambiguity_note=str(cfg.get("ambiguity_note") or ""),
            secondary_codes_vas=tuple(str(c) for c in (cfg.get("secondary_codes_vas") or [])),
            secondary_codes_ifrs=tuple(str(c) for c in (cfg.get("secondary_codes_ifrs") or [])),
            synonyms=tuple(str(s) for s in (cfg.get("synonyms") or [])),
        )

    non_bctc: list[NonBctcMetricRule] = []
    for item in raw.get("non_bctc_metrics") or []:
        non_bctc.append(
            NonBctcMetricRule(
                key=str(item["key"]),
                reason=str(item["reason"]),
                patterns=tuple(str(p) for p in (item.get("patterns") or [])),
            )
        )
    return MetricSynonymCatalog(metrics=metrics, non_bctc_rules=non_bctc)
