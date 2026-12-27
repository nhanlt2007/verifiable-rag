"""Deterministic structured Fact Store query router and provenance verifier (Phase B)."""

from src.factstore.calculator import (
    CalculationProvenance,
    compute_company_comparison,
    compute_period_diff,
    format_fact_value,
    format_vn_number,
)
from src.factstore.parser import ParsedFactQuery, parse_fact_query
from src.factstore.router import FactRouteResult, FactStoreRouter, is_fact_store_enabled
from src.factstore.synonyms import (
    DEFAULT_METRIC_SYNONYMS_PATH,
    MetricSpec,
    MetricSynonymCatalog,
    NonBctcMetricRule,
    load_metric_synonyms,
)
from src.factstore.verifier import FactProvenanceCheck, verify_fact_answer_provenance

__all__ = [
    "DEFAULT_METRIC_SYNONYMS_PATH",
    "CalculationProvenance",
    "FactProvenanceCheck",
    "FactRouteResult",
    "FactStoreRouter",
    "MetricSpec",
    "MetricSynonymCatalog",
    "NonBctcMetricRule",
    "ParsedFactQuery",
    "compute_company_comparison",
    "compute_period_diff",
    "format_fact_value",
    "format_vn_number",
    "is_fact_store_enabled",
    "load_metric_synonyms",
    "parse_fact_query",
    "verify_fact_answer_provenance",
]
