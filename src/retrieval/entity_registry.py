"""Dynamic Entity Registry for Vietnamese & IFRS Financial Statements.

Replaces hardcoded company regexes across retrieval and guardrails by:
1. Loading optional alias enrichments from ``config/entities.yaml``.
2. Auto-discovering companies and accounting standards directly from indexed chunk
   metadata (``data/processed/chunks.json`` or Qdrant ``company`` / ``standard`` /
   ``doc_tags`` payloads).
3. Compiling boundary-aware regex matchers on demand for:
   - Canonical entity tag detection (``detect_entity_tags``)
   - Full company phrase stripping during metric verification (``strip_company_phrases``)
   - Safe entity noise tokens (``entity_noise_tokens``) that exclude accounting terms.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("verifiable_rag.entity_registry")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENTITIES_CONFIG_PATH = Path(
    os.getenv("RAG_ENTITIES_CONFIG", str(_PROJECT_ROOT / "config" / "entities.yaml"))
)
DEFAULT_CHUNKS_METADATA_PATH = Path(
    os.getenv("RAG_CHUNKS_PATH", str(_PROJECT_ROOT / "data" / "processed" / "chunks.json"))
)
DEFAULT_QDRANT_DB_PATH = Path(
    os.getenv("RAG_DB_PATH", str(_PROJECT_ROOT / "data" / "qdrant_db"))
)
DEFAULT_QDRANT_COLLECTION = "financial_chunks"

_UNKNOWN_COMPANY_VALUES = frozenset({"", "không nêu rõ", "unknown", "n/a", "none"})

_LEGAL_PREFIX_RE = re.compile(
    r"^(?:"
    r"công\s+ty\s+cổ\s+phần|"
    r"ctcp|"
    r"công\s+ty\s+trách\s+nhiệm\s+hữu\s+hạn(?:\s+một\s+thành\s+viên)?|"
    r"công\s+ty\s+tnhh(?:\s+mtv)?|"
    r"ngân\s+hàng\s+thương\s+mại\s+cổ\s+phần|"
    r"ngân\s+hàng\s+tmcp|"
    r"tổng\s+công\s+ty(?:\s+cổ\s+phần)?"
    r")\s+",
    re.IGNORECASE,
)
_GROUP_PREFIX_RE = re.compile(r"^(?:tập\s+đoàn|group)\s+", re.IGNORECASE)
_PAREN_GROUP_RE = re.compile(r"\(([^()]+)\)")
_PAREN_SPLIT_RE = re.compile(r"\s*[-–—/,|]\s*")
_WORD_TOKEN_RE = re.compile(r"[0-9a-zà-ỹ]+", re.IGNORECASE)
_TICKER_LIKE_RE = re.compile(r"^[a-z0-9]{2,12}$")

# Financial/accounting tokens that must NEVER be dropped as entity noise during
# verify_numbers() metric-binding checks (e.g. "kinh doanh" in "Đầu tư - Kinh doanh Nhà"
# or "dịch vụ" in "Dịch vụ Tổng hợp Sài Gòn").
_PROTECTED_FINANCIAL_TOKENS = frozenset(
    {
        "tài",
        "sản",
        "chính",
        "ngắn",
        "dài",
        "hạn",
        "nợ",
        "phải",
        "trả",
        "thu",
        "vốn",
        "chủ",
        "sở",
        "hữu",
        "doanh",
        "kinh",
        "lợi",
        "nhuận",
        "gộp",
        "thuần",
        "trước",
        "sau",
        "thuế",
        "chi",
        "phí",
        "bán",
        "hàng",
        "giá",
        "tồn",
        "kho",
        "tiền",
        "lưu",
        "chuyển",
        "dòng",
        "cung",
        "cấp",
        "dịch",
        "vụ",
        "hoạt",
        "động",
        "quản",
        "lý",
        "công",
        "ty",
        "cổ",
        "phần",
        "tổng",
        "cộng",
        "hợp",
        "nhất",
        "con",
        "liên",
        "kết",
        "chuẩn",
        "mực",
        "báo",
        "cáo",
        "đầu",
        "tư",
        "nhà",
        "xưởng",
        "thiết",
        "bị",
        "khấu",
        "hao",
        "cổ",
        "đông",
        "tức",
        "ngân",
        "thương",
        "mại",
        "xây",
        "dựng",
        "xuất",
        "nhập",
        "khẩu",
        "asset",
        "assets",
        "liability",
        "liabilities",
        "equity",
        "revenue",
        "profit",
        "income",
        "cost",
        "expense",
        "cash",
        "flow",
        "tax",
        "investment",
        "trading",
        "service",
        "services",
        "general",
        "corporation",
        "real",
        "estate",
        "group",
        "holding",
        "holdings",
        "financial",
        "reporting",
        "standards",
        "international",
    }
)


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().lower()


def _collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _ascii_slug(text: str) -> str:
    """Convert Vietnamese/Unicode company name into a clean lowercase canonical tag ID."""
    decomposed = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only.lower()).strip("_")
    return slug


def _compile_alias_pattern(alias: str) -> str:
    """Build a boundary-aware regex pattern string for an entity alias.

    Treats spaces and dashes (``-``, ``–``, ``—``) flexibly so variants such as
    ``Đầu tư - Kinh doanh Nhà`` and ``Đầu tư Kinh doanh Nhà`` both match reliably.
    """
    normalized = _collapse_spaces(alias).lower()
    # Tokenize on runs of whitespace and dashes while preserving internal punctuation
    parts = [part for part in re.split(r"[\s\-–—]+", normalized) if part]
    if not parts:
        return ""
    if len(parts) == 1:
        body = re.escape(parts[0])
    else:
        body = r"[\s\-–—]+".join(re.escape(part) for part in parts)
    return rf"(?<![0-9a-zà-ỹ_]){body}(?![0-9a-zà-ỹ_])"


def extract_aliases_from_company_name(company: str) -> tuple[list[str], str | None]:
    """Extract candidate aliases and a suggested canonical ID from a company metadata string.

    Examples:
        - ``"Công ty Cổ phần Tập đoàn Hòa Phát (HPG)"``
          -> aliases include ``"Công ty Cổ phần Tập đoàn Hòa Phát"``, ``"Tập đoàn Hòa Phát"``,
             ``"Hòa Phát"``, ``"HPG"``; suggested canonical ID: ``"hpg"``.
        - ``"Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC)"``
          -> aliases include ``"Công ty Cổ phần Đầu tư - Kinh doanh Nhà"``,
             ``"Đầu tư - Kinh doanh Nhà"``, ``"INTRESCO"``, ``"ITC"``;
             suggested canonical ID: ``"itc"``.
    """
    cleaned = _collapse_spaces(company)
    if _normalize_text(cleaned) in _UNKNOWN_COMPANY_VALUES:
        return [], None

    aliases: list[str] = []
    seen_norm: set[str] = set()

    def _add(candidate: str) -> None:
        cand = _collapse_spaces(candidate).strip(" -–—,:;()")
        norm = cand.lower()
        if len(norm) < 2 or norm in _UNKNOWN_COMPANY_VALUES or norm in seen_norm:
            return
        seen_norm.add(norm)
        aliases.append(cand)

    # 1. Parenthetical tokens/brands/tickers (e.g. "(INTRESCO - ITC)", "(MWG)", "(Vinamilk)")
    paren_candidates: list[str] = []
    for group in _PAREN_GROUP_RE.findall(cleaned):
        for piece in _PAREN_SPLIT_RE.split(group):
            piece_clean = _collapse_spaces(piece)
            if len(piece_clean) >= 2:
                _add(piece_clean)
                paren_candidates.append(piece_clean)

    # 2. Company name outside parentheses
    outside = _collapse_spaces(_PAREN_GROUP_RE.sub(" ", cleaned))
    if outside:
        _add(outside)

        # Strip legal form prefix ("Công ty Cổ phần", "Công ty TNHH", "Ngân hàng TMCP"...)
        core = _collapse_spaces(_LEGAL_PREFIX_RE.sub("", outside))
        if core and core.lower() != outside.lower():
            _add(core)
            # Also strip "Tập đoàn" / "Group" if remaining brand name is still meaningful
            brand = _collapse_spaces(_GROUP_PREFIX_RE.sub("", core))
            if brand and len(brand) >= 3 and brand.lower() != core.lower():
                _add(brand)

    # 3. Full string (including parentheses) as an alias for phrase stripping
    _add(cleaned)

    # Derive canonical ID:
    # Prefer the shortest ticker-like parenthetical segment (e.g. ITC over INTRESCO,
    # SVC over SAVICO, VCB over Vietcombank, HPG, MWG, Vinamilk).
    suggested_id: str | None = None
    ticker_slugs = [
        _ascii_slug(p)
        for p in paren_candidates
        if _TICKER_LIKE_RE.match(_ascii_slug(p))
    ]
    if ticker_slugs:
        # Sort by length ascending; on ties keep the last one (often stock ticker after brand name)
        suggested_id = min(
            enumerate(ticker_slugs),
            key=lambda item: (len(item[1]), -item[0]),
        )[1]
    elif outside:
        core_for_slug = _collapse_spaces(_LEGAL_PREFIX_RE.sub("", outside))
        brand_for_slug = _collapse_spaces(_GROUP_PREFIX_RE.sub("", core_for_slug))
        suggested_id = _ascii_slug(brand_for_slug or core_for_slug or outside)

    return aliases, (suggested_id or None)


@dataclass(slots=True)
class EntityEntry:
    """Immutable view of a registered entity."""

    canonical_id: str
    display_name: str
    aliases: tuple[str, ...]
    is_standard: bool = False


@dataclass(slots=True)
class _MutableEntity:
    canonical_id: str
    display_name: str
    aliases: list[str] = field(default_factory=list)
    aliases_norm: set[str] = field(default_factory=set)
    is_standard: bool = False

    def add_alias(self, alias: str) -> bool:
        cleaned = _collapse_spaces(alias)
        norm = cleaned.lower()
        if len(norm) < 2 or norm in _UNKNOWN_COMPANY_VALUES or norm in self.aliases_norm:
            return False
        self.aliases_norm.add(norm)
        self.aliases.append(cleaned)
        return True


class EntityRegistry:
    """Thread-safe, dynamically populated registry of financial entities & standards."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, _MutableEntity] = {}
        self._alias_to_canonical: dict[str, str] = {}
        self._dirty: bool = True
        self._compiled_tag_patterns: dict[str, tuple[re.Pattern[str], ...]] = {}
        self._compiled_phrase_re: re.Pattern[str] | None = None
        self._cached_noise_tokens: frozenset[str] = frozenset()
        self._cached_standard_tags: frozenset[str] = frozenset()

    @classmethod
    def from_sources(
        cls,
        *,
        config_path: str | Path | None = DEFAULT_ENTITIES_CONFIG_PATH,
        chunks_path: str | Path | None = DEFAULT_CHUNKS_METADATA_PATH,
        db_path: str | Path | None = DEFAULT_QDRANT_DB_PATH,
        collection_name: str = DEFAULT_QDRANT_COLLECTION,
    ) -> EntityRegistry:
        """Build an ``EntityRegistry`` from optional YAML config + indexed chunk metadata.

        Prefers ``chunks.json`` when present to avoid opening the embedded Qdrant file lock;
        falls back to reading Qdrant payload metadata when ``chunks.json`` is unavailable
        (e.g. inside a Docker container mounting only ``data/qdrant_db``).
        """
        registry = cls()
        if config_path is not None:
            registry.load_yaml(Path(config_path))

        loaded_from_chunks = False
        if chunks_path is not None and Path(chunks_path).exists():
            loaded_from_chunks = registry.load_chunks_json(Path(chunks_path)) > 0

        qdrant_url = (os.getenv("QDRANT_URL") or "").strip() or None
        if not loaded_from_chunks and (
            qdrant_url is not None or (db_path is not None and Path(db_path).exists())
        ):
            registry.load_qdrant_metadata(
                Path(db_path) if db_path is not None else DEFAULT_QDRANT_DB_PATH,
                collection_name=os.getenv("QDRANT_COLLECTION") or collection_name,
                qdrant_url=qdrant_url,
            )

        return registry

    def register_entity(
        self,
        canonical_id: str,
        aliases: Sequence[str] = (),
        *,
        display_name: str = "",
        is_standard: bool = False,
    ) -> str:
        """Register or merge an entity and its aliases under ``canonical_id``."""
        canon = _ascii_slug(canonical_id)
        if not canon:
            raise ValueError(f"canonical_id không hợp lệ: {canonical_id!r}")

        with self._lock:
            entry = self._entries.get(canon)
            changed = False
            if entry is None:
                entry = _MutableEntity(
                    canonical_id=canon,
                    display_name=_collapse_spaces(display_name) or canon.upper(),
                    is_standard=is_standard,
                )
                self._entries[canon] = entry
                changed = True
            else:
                if display_name and entry.display_name == canon.upper():
                    entry.display_name = _collapse_spaces(display_name)
                if is_standard and not entry.is_standard:
                    entry.is_standard = True
                    changed = True

            # Ensure canonical ID itself (if >= 2 chars) is matchable when alphanumeric
            if len(canon) >= 2 and "_" not in canon:
                if entry.add_alias(canon):
                    self._alias_to_canonical[canon] = canon
                    changed = True

            for alias in aliases:
                if entry.add_alias(alias):
                    self._alias_to_canonical[_collapse_spaces(alias).lower()] = canon
                    changed = True

            if changed:
                self._dirty = True
            return canon

    def register_company_metadata(
        self,
        company: str,
        *,
        standard: str = "",
        doc_tags: Sequence[str] = (),
        source_file: str = "",
    ) -> str | None:
        """Auto-discover and register a company (and IFRS standard if applicable) from metadata."""
        registered_canon: str | None = None

        with self._lock:
            # 1. Standard tag discovery (e.g. IFRS)
            std_norm = _normalize_text(standard)
            tags_norm = [_ascii_slug(str(t)) for t in doc_tags if str(t).strip()]
            if std_norm == "ifrs" or "ifrs" in tags_norm:
                self.register_entity("ifrs", aliases=("IFRS",), display_name="IFRS", is_standard=True)

            # 2. Extract candidate aliases from company metadata
            extracted_aliases, suggested_id = extract_aliases_from_company_name(company)
            if not extracted_aliases:
                return None

            # 3. Resolve canonical ID:
            #    a) Prefer existing non-standard doc_tag from indexed Qdrant payload
            #    b) Else match any extracted alias against already-registered entities
            #    c) Else use the newly derived suggested_id
            standard_set = {
                cid for cid, entry in self._entries.items() if entry.is_standard
            } | {"ifrs"}

            non_std_tags = [t for t in tags_norm if t and t not in standard_set]
            matched_canon: str | None = None
            if non_std_tags:
                matched_canon = non_std_tags[0]
            else:
                for alias in extracted_aliases:
                    existing = self._alias_to_canonical.get(alias.lower())
                    if existing is not None and existing not in standard_set:
                        matched_canon = existing
                        break

            canonical_id = matched_canon or suggested_id
            if not canonical_id:
                return None

            registered_canon = self.register_entity(
                canonical_id,
                aliases=extracted_aliases,
                display_name=_collapse_spaces(company),
                is_standard=False,
            )

        if source_file:
            logger.debug(
                "EntityRegistry registered '%s' -> canonical='%s' (source=%s)",
                company,
                registered_canon,
                source_file,
            )
        return registered_canon

    def register_from_chunks(self, chunks: Sequence[Mapping[str, Any]]) -> int:
        """Register all unique companies & standards found in chunk metadata records."""
        seen_docs: set[tuple[str, str, str, tuple[str, ...]]] = set()
        registered = 0
        for chunk in chunks:
            company = str(chunk.get("company", "") or "")
            standard = str(chunk.get("standard", "") or "")
            source_file = str(chunk.get("source_file", "") or "")
            raw_tags = chunk.get("doc_tags") or ()
            doc_tags = tuple(str(t) for t in raw_tags)
            key = (source_file, company, standard, doc_tags)
            if key in seen_docs:
                continue
            seen_docs.add(key)
            if self.register_company_metadata(
                company,
                standard=standard,
                doc_tags=doc_tags,
                source_file=source_file,
            ):
                registered += 1
        return registered

    def load_yaml(self, config_path: Path) -> int:
        """Load optional entity definitions from a YAML file."""
        if not config_path.exists():
            return 0
        try:
            import yaml
        except ImportError:
            logger.warning(
                "PyYAML chưa được cài đặt; bỏ qua file cấu hình '%s'.", config_path
            )
            return 0

        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không thể đọc '%s': %s", config_path, exc)
            return 0

        entities_cfg = raw.get("entities", raw) if isinstance(raw, dict) else {}
        if not isinstance(entities_cfg, dict):
            return 0

        count = 0
        for canonical_id, cfg in entities_cfg.items():
            if isinstance(cfg, dict):
                aliases = cfg.get("aliases") or ()
                display_name = str(cfg.get("display_name") or "")
                is_standard = bool(cfg.get("is_standard", False))
            elif isinstance(cfg, list):
                aliases = cfg
                display_name = ""
                is_standard = False
            else:
                continue
            self.register_entity(
                str(canonical_id),
                aliases=[str(a) for a in aliases],
                display_name=display_name,
                is_standard=is_standard,
            )
            count += 1
        return count

    def load_chunks_json(self, chunks_path: Path) -> int:
        """Load unique company/standard metadata from ``data/processed/chunks.json``."""
        if not chunks_path.exists():
            return 0
        try:
            with chunks_path.open("r", encoding="utf-8") as fh:
                raw_chunks = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Không thể đọc metadata từ '%s': %s", chunks_path, exc)
            return 0

        if not isinstance(raw_chunks, list):
            return 0
        return self.register_from_chunks(raw_chunks)

    def load_qdrant_metadata(
        self,
        db_path: Path,
        *,
        collection_name: str = DEFAULT_QDRANT_COLLECTION,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
    ) -> int:
        """Fallback loader reading ``company`` / ``standard`` / ``doc_tags`` directly from Qdrant."""
        resolved_url = (
            qdrant_url if qdrant_url is not None else os.getenv("QDRANT_URL") or ""
        ).strip() or None
        if resolved_url is None and not db_path.exists():
            return 0
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            return 0

        if resolved_url is None:
            meta_file = db_path / "index_meta.json"
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    collection_name = str(meta.get("collection_name", collection_name))
                except Exception:  # noqa: BLE001
                    pass

        client: Any = None
        try:
            if resolved_url is not None:
                resolved_key = (
                    qdrant_api_key
                    if qdrant_api_key is not None
                    else os.getenv("QDRANT_API_KEY") or ""
                ).strip() or None
                client = QdrantClient(url=resolved_url, api_key=resolved_key, timeout=15)
            else:
                client = QdrantClient(path=str(db_path))
            if not client.collection_exists(collection_name):
                return 0
            payloads: list[dict[str, Any]] = []
            offset: Any = None
            while True:
                records, next_offset = client.scroll(
                    collection_name=collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for rec in records:
                    if rec.payload:
                        payloads.append(dict(rec.payload))
                if next_offset is None:
                    break
                offset = next_offset
            return self.register_from_chunks(payloads)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Bỏ qua đọc metadata trực tiếp từ Qdrant '%s' (%s); sẽ đồng bộ khi truy vấn.",
                db_path,
                exc,
            )
            return 0
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass

    def _ensure_compiled(self) -> None:
        """Compile regex matchers and noise-token sets lazily after any mutation."""
        if not self._dirty:
            return

        tag_patterns: dict[str, tuple[re.Pattern[str], ...]] = {}
        company_aliases: list[str] = []
        noise_tokens: set[str] = set()
        standard_tags: set[str] = set()

        for canon, entry in self._entries.items():
            if entry.is_standard:
                standard_tags.add(canon)

            compiled_for_canon: list[re.Pattern[str]] = []
            for alias in entry.aliases:
                pat_str = _compile_alias_pattern(alias)
                if not pat_str:
                    continue
                compiled_for_canon.append(re.compile(pat_str))
                if not entry.is_standard:
                    company_aliases.append(alias)

            if compiled_for_canon:
                tag_patterns[canon] = tuple(compiled_for_canon)

            # Build safe noise tokens:
            # 1. Canonical IDs and single-token aliases (tickers/brand names like ITC, SVC, VNM, SAVICO)
            # 2. Brand tokens from aliases that are NOT protected financial/accounting terms
            for tok in _WORD_TOKEN_RE.findall(canon):
                if len(tok) >= 2 and tok not in _PROTECTED_FINANCIAL_TOKENS:
                    noise_tokens.add(tok)

            for alias in entry.aliases:
                alias_tokens = _WORD_TOKEN_RE.findall(_normalize_text(alias))
                # For accounting standard tags (e.g. IFRS), only add single-token abbreviations
                # as noise tokens; ignore long descriptive phrases.
                if entry.is_standard and len(alias_tokens) > 1:
                    continue
                for tok in alias_tokens:
                    if len(tok) < 2 or tok in _PROTECTED_FINANCIAL_TOKENS:
                        continue
                    noise_tokens.add(tok)

        # Sort longest aliases first so full company names match before short tickers
        unique_company_aliases = sorted(
            {_collapse_spaces(a).lower() for a in company_aliases if a.strip()},
            key=len,
            reverse=True,
        )
        phrase_patterns = [
            pat for pat in (_compile_alias_pattern(a) for a in unique_company_aliases) if pat
        ]
        self._compiled_phrase_re = (
            re.compile("|".join(phrase_patterns), re.IGNORECASE)
            if phrase_patterns
            else None
        )
        self._compiled_tag_patterns = tag_patterns
        self._cached_noise_tokens = frozenset(noise_tokens)
        self._cached_standard_tags = frozenset(standard_tags)
        self._dirty = False

    def detect_entity_tags(self, text: str) -> tuple[str, ...]:
        """Detect canonical company/standard tags mentioned in ``text``."""
        normalized = _normalize_text(text)
        if not normalized:
            return ()
        with self._lock:
            self._ensure_compiled()
            found = [
                canon
                for canon, patterns in self._compiled_tag_patterns.items()
                if any(pattern.search(normalized) for pattern in patterns)
            ]
        return tuple(sorted(found))

    def strip_company_phrases(self, text: str) -> str:
        """Strip registered company names and aliases from ``text`` for clean metric extraction."""
        if not text:
            return text
        normalized = unicodedata.normalize("NFC", text)
        with self._lock:
            self._ensure_compiled()
            phrase_re = self._compiled_phrase_re
        if phrase_re is None:
            return normalized
        return phrase_re.sub(" ", normalized)

    def entity_noise_tokens(self) -> frozenset[str]:
        """Return safe entity/brand tokens to ignore when comparing financial metric labels."""
        with self._lock:
            self._ensure_compiled()
            return self._cached_noise_tokens

    def standard_tags(self) -> frozenset[str]:
        """Return canonical tags representing accounting standards (e.g. ``{'ifrs'}``)."""
        with self._lock:
            self._ensure_compiled()
            return self._cached_standard_tags

    def list_entities(self) -> dict[str, EntityEntry]:
        """Return an immutable snapshot of all registered entities."""
        with self._lock:
            return {
                canon: EntityEntry(
                    canonical_id=entry.canonical_id,
                    display_name=entry.display_name,
                    aliases=tuple(entry.aliases),
                    is_standard=entry.is_standard,
                )
                for canon, entry in self._entries.items()
            }


_DEFAULT_REGISTRY_LOCK = threading.Lock()
_DEFAULT_REGISTRY: EntityRegistry | None = None


def get_default_registry() -> EntityRegistry:
    """Return the process-wide default ``EntityRegistry``, lazily initialized on first use."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is not None:
        return _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = EntityRegistry.from_sources()
        return _DEFAULT_REGISTRY


def set_default_registry(registry: EntityRegistry) -> None:
    """Override the process-wide default ``EntityRegistry`` (useful in tests or custom apps)."""
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        _DEFAULT_REGISTRY = registry


def reset_default_registry() -> None:
    """Clear the cached default ``EntityRegistry`` so the next call re-initializes from sources."""
    global _DEFAULT_REGISTRY
    with _DEFAULT_REGISTRY_LOCK:
        _DEFAULT_REGISTRY = None
