"""General-purpose OCR numeric repair and table row-merge post-processor for scanned PDFs.

Addresses two reproducible Docling + Apple Vision (``vi-VT``) extraction artifacts on
Vietnamese scanned financial statements without hardcoding any document figures:

1. **Split table rows**: TableFormer occasionally emits a row with a line-item label and
   code (e.g., ``| Nợ dài hạn | 330 | | | |``) followed by a continuation row with empty
   label columns and populated numeric columns (``| | | | 170.093.168.248 | 172.293.168.248 |``).
   ``merge_split_table_rows()`` reunites these two rows so downstream row-label attribution
   sees label and numbers on the same Markdown row.

2. **Trailing-digit OCR corruption**: On macOS, Apple Vision with ``vi-VT`` language
   correction enabled sometimes appends Central European diacritics or drops the final
   digit of dot-separated financial numbers and dates (e.g., ``318.266.412.49ąź`` instead of
   ``318.266.412.492``, ``125.000.000.00`` instead of ``125.000.000.000``,
   ``31/12/202ął`` instead of ``31/12/2024``).
   For pages containing suspect tokens, ``postprocess_scanned_pages()`` runs a targeted
   second-pass pure-ASCII Vision OCR (``lang=["en-US"]``, ``usesLanguageCorrection=False``)
   on only those pages and repairs a token **only** when a unique, unambiguous clean token
   on the exact same page matches its prefix and structure.
"""

from __future__ import annotations

import io
import logging
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("verifiable_rag.ingestion.ocr_postprocess")

OCRPageFn = Callable[[Path, int], list[str]]

_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")

# 1. Corrupted thousand-grouped number with non-ASCII / trailing letters:
#    e.g., 318.266.412.49ąź, 57.702.869.33ł, 457.822.392ź, 251.736.59sł, (23.669.012.759łł
_CORRUPTED_GROUPED_NUM_RE = re.compile(
    r"(?<!\d)(\(?_?\d{1,3}(?:\.\d{3})+\.\d{1,3}[^\s|)\d.,][^\s|]*\)?)"
)

# 2. Truncated thousand-grouped integer inside a table cell (final group has only 1-2 digits,
#    at least two dot separators so note refs like 5.6.1 or small decimals are untouched):
#    e.g., 125.000.000.00
_TRUNCATED_GROUPED_NUM_RE = re.compile(
    r"(?<!\d)(\(?\d{1,3}(?:\.\d{3})+\.\d{1,2}\)?)(?=\s*(?:\||$))"
)

# 3. Underscore-prefixed clean grouped number: e.g., _551.264.095
_UNDERSCORE_NUM_RE = re.compile(r"(?<![\w.])(_\d{1,3}(?:\.\d{3})+)(?=[\s|)]|$)")

# 4. Corrupted date token: e.g., 31/12/202ął, 01/01/202ąłźł, 31/12202ęŚł
_CORRUPTED_DATE_RE = re.compile(
    r"(?<!\d)(\d{2}/\d{2}/?20\d[^\s|/\d][^\s|]*)"
)

# Clean tokens extracted from pure-ASCII second-pass OCR
_CLEAN_GROUPED_NUM_RE = re.compile(r"(?<!\d)(\(?\d{1,3}(?:\.\d{3})+\)?)(?!\d)")
_CLEAN_DATE_RE = re.compile(r"(?<!\d)(\d{2}/\d{2}/20\d{2})(?!\d)")

_HAS_LETTER_RE = re.compile(r"[A-Za-zÀ-ỹ]")
_HAS_VALUE_DIGIT_RE = re.compile(r"\d{1,3}(?:\.\d{3})+|\(\d{1,3}(?:\.\d{3})+\)|\b\d{3,}\b")


@dataclass(slots=True)
class OCRPostprocessStats:
    """Summary counters returned by ``postprocess_scanned_pages``."""

    pages_scanned: int = 0
    pages_with_suspect_tokens: int = 0
    merged_split_rows: int = 0
    repaired_tokens: int = 0
    unresolved_tokens: int = 0
    repairs_by_page: dict[int, list[tuple[str, str]]] = field(default_factory=dict)


def _split_md_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3):
        return None
    if _TABLE_SEP_RE.match(stripped):
        return None
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _format_md_cells(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def merge_split_table_rows(markdown_text: str) -> tuple[str, int]:
    """Merge Markdown table rows split across a label-only row and a numbers-only row.

    Only merges adjacent body rows of the same table with identical column counts when:
    - Row ``i`` has a non-empty text label in column 0 (and optional code/note in cols 1..2)
      while **all** right-hand value columns (last 2+ numeric slots) are empty.
    - Row ``i + 1`` has empty label/code columns (col 0 empty, col 1 empty) while at least
      one right-hand column contains a financial number, and no cell collides with a
      non-empty cell in row ``i``.
    """
    lines = markdown_text.splitlines()
    if len(lines) < 3:
        return markdown_text, 0

    out: list[str] = []
    merged_count = 0
    in_table_body = False
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        if _TABLE_SEP_RE.match(stripped):
            in_table_body = True
            out.append(line)
            idx += 1
            continue

        cells = _split_md_cells(line)
        if cells is None:
            in_table_body = False
            out.append(line)
            idx += 1
            continue

        if in_table_body and idx + 1 < len(lines) and len(cells) >= 4:
            next_cells = _split_md_cells(lines[idx + 1])
            if next_cells is not None and len(next_cells) == len(cells):
                # Determine value columns (at least last 2 columns in B01/B02/B03 tables)
                label_col = cells[0]
                next_label = next_cells[0]
                next_code = next_cells[1]
                has_label_text = bool(label_col and _HAS_LETTER_RE.search(label_col))
                # Do not merge section heading rows (e.g. "TÀI SẢN", "NGUỒN VỐN") without a code
                # unless the next row actually has numbers and row i has a row code in col 1.
                has_row_code = bool(re.fullmatch(r"\d{2,3}[a-zA-Z]?", cells[1]))
                value_start = 2
                row_values_empty = all(not c for c in cells[value_start:])
                next_prefix_empty = (not next_label) and (not next_code)
                next_has_values = any(
                    _HAS_VALUE_DIGIT_RE.search(c) for c in next_cells[value_start:]
                )
                no_collision = all(
                    not (a and b) for a, b in zip(cells, next_cells, strict=True)
                )

                if (
                    has_label_text
                    and has_row_code
                    and row_values_empty
                    and next_prefix_empty
                    and next_has_values
                    and no_collision
                ):
                    combined = [a or b for a, b in zip(cells, next_cells, strict=True)]
                    out.append(_format_md_cells(combined))
                    merged_count += 1
                    idx += 2
                    continue

        out.append(line)
        idx += 1

    return "\n".join(out), merged_count


def find_corrupted_numeric_tokens(text: str) -> list[str]:
    """Return suspect OCR-corrupted numeric or date tokens found in ``text``."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok not in seen:
            seen.add(tok)
            found.append(tok)

    for match in _CORRUPTED_GROUPED_NUM_RE.finditer(text):
        _add(match.group(1))
    for match in _TRUNCATED_GROUPED_NUM_RE.finditer(text):
        _add(match.group(1))
    for match in _UNDERSCORE_NUM_RE.finditer(text):
        _add(match.group(1))
    for match in _CORRUPTED_DATE_RE.finditer(text):
        _add(match.group(1))
    return found


def extract_clean_ascii_tokens(ocr_lines: Sequence[str]) -> tuple[set[str], set[str]]:
    """Extract clean grouped financial numbers and ``dd/mm/yyyy`` dates from ASCII OCR lines."""
    clean_nums: set[str] = set()
    clean_dates: set[str] = set()
    for line in ocr_lines:
        for m in _CLEAN_GROUPED_NUM_RE.finditer(line):
            clean_nums.add(m.group(1))
        for m in _CLEAN_DATE_RE.finditer(line):
            clean_dates.add(m.group(1))
    return clean_nums, clean_dates


def _strip_outer_parens(token: str) -> tuple[bool, str]:
    has_open = token.startswith("(")
    has_close = token.endswith(")")
    core = token.lstrip("(").rstrip(")")
    return (has_open or has_close), core


def _resolve_corrupted_number(token: str, clean_nums: set[str]) -> str | None:
    """Resolve a corrupted numeric token strictly via unique match in ``clean_nums``."""
    is_neg, core = _strip_outer_parens(token)
    core = core.lstrip("_")

    # Extract maximal leading digit+dot prefix (e.g. "318.266.412.49ąź" -> "318.266.412.49")
    prefix_match = re.match(r"^(\d{1,3}(?:\.\d{3})*(?:\.\d{1,3})?)", core)
    if not prefix_match:
        return None
    prefix = prefix_match.group(1)

    # Check if prefix is already a complete grouped number (e.g., "457.822.392ź" -> "457.822.392")
    complete_groups = bool(re.fullmatch(r"\d{1,3}(?:\.\d{3})+", prefix))

    # Build normalized lookup: bare_num -> set of formatted variants in clean_nums
    bare_candidates: set[str] = set()
    formatted_by_bare: dict[str, set[str]] = {}
    for cand in clean_nums:
        cand_neg, cand_bare = _strip_outer_parens(cand)
        if not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cand_bare):
            continue
        if complete_groups:
            if cand_bare == prefix:
                bare_candidates.add(cand_bare)
                formatted_by_bare.setdefault(cand_bare, set()).add(
                    f"({cand_bare})" if (is_neg or cand_neg) else cand_bare
                )
        else:
            # Truncated last group (1-2 digits): must share exact prefix & same dot-group count
            if cand_bare.startswith(prefix) and cand_bare.count(".") == prefix.count("."):
                bare_candidates.add(cand_bare)
                formatted_by_bare.setdefault(cand_bare, set()).add(
                    f"({cand_bare})" if (is_neg or cand_neg) else cand_bare
                )

    if len(bare_candidates) != 1:
        return None

    sole_bare = next(iter(bare_candidates))
    variants = formatted_by_bare[sole_bare]
    if is_neg:
        return f"({sole_bare})"
    if len(variants) == 1:
        return next(iter(variants))
    return sole_bare


def _resolve_corrupted_date(token: str, clean_dates: set[str]) -> str | None:
    """Resolve a corrupted date token (e.g. ``31/12/202ął``) via unique match in ``clean_dates``."""
    m = re.match(r"^(\d{2})/(\d{2})/?(20\d)", token)
    if not m:
        return None
    prefix = f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
    matches = {d for d in clean_dates if d.startswith(prefix)}
    if len(matches) != 1:
        return None
    return next(iter(matches))


def repair_page_numeric_ocr(
    page_md: str,
    clean_ocr_lines: Sequence[str],
) -> tuple[str, list[tuple[str, str]], int]:
    """Repair OCR-corrupted numbers and dates in ``page_md`` using ``clean_ocr_lines``.

    Returns ``(repaired_markdown, applied_repairs, unresolved_count)``.
    Never guesses: repairs only when a unique unambiguous match exists in ``clean_ocr_lines``.
    """
    suspects = find_corrupted_numeric_tokens(page_md)
    if not suspects:
        return page_md, [], 0

    clean_nums, clean_dates = extract_clean_ascii_tokens(clean_ocr_lines)
    repaired = page_md
    applied: list[tuple[str, str]] = []
    unresolved = 0

    # Replace longer tokens first to prevent partial substring collisions
    for token in sorted(suspects, key=len, reverse=True):
        if "/" in token:
            replacement = _resolve_corrupted_date(token, clean_dates)
        else:
            replacement = _resolve_corrupted_number(token, clean_nums)

        if replacement is not None and replacement != token:
            # Use token boundaries so truncated numbers (e.g. 125.000.000.00) never
            # corrupt an adjacent already-complete number (e.g. 125.000.000.000).
            bounded_pattern = re.compile(
                rf"(?<!\d){re.escape(token)}(?=[\s|)]|$)"
            )
            updated, sub_count = bounded_pattern.subn(replacement, repaired)
            if sub_count > 0:
                repaired = updated
                applied.append((token, replacement))
            else:
                unresolved += 1
        else:
            unresolved += 1

    return repaired, applied, unresolved


def ocr_pdf_page_ascii(pdf_path: Path, page_no: int, scale: float = 2.5) -> list[str]:
    """Run second-pass pure-ASCII Apple Vision OCR (``en-US``, no language correction) on one page.

    Fails open returning ``[]`` on non-macOS systems or if Vision/pypdfium2 is unavailable.
    """
    if sys.platform != "darwin":
        return []
    try:
        import objc
        import pypdfium2 as pdfium
        import Vision
    except ImportError:
        return []

    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        if page_no < 1 or page_no > len(doc):
            return []
        img = doc[page_no - 1].render(scale=scale).to_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        with objc.autorelease_pool():
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(0)  # VNRequestTextRecognitionLevelAccurate
            req.setUsesLanguageCorrection_(False)
            req.setRecognitionLanguages_(["en-US"])
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
                buf.getvalue(), None
            )
            ret = handler.performRequests_error_([req], None)
            if isinstance(ret, tuple):
                ok, err = ret
            else:
                ok, err = bool(ret), None
            if not ok or err is not None:
                return []
            return [str(obs.text()) for obs in (req.results() or [])]
    except Exception as exc:  # noqa: BLE001 - fail-open secondary OCR repair
        logger.warning(
            "Không thể chạy second-pass ASCII OCR cho '%s' trang %d: %s",
            pdf_path.name,
            page_no,
            exc,
        )
        return []


def postprocess_scanned_pages(
    pdf_path: Path,
    pages_markdown: list[tuple[int, str]],
    *,
    ocr_page_fn: OCRPageFn | None = None,
) -> tuple[list[tuple[int, str]], OCRPostprocessStats]:
    """Clean split table rows and repair corrupted OCR numeric cells on scanned PDF pages."""
    active_ocr_fn = ocr_page_fn or ocr_pdf_page_ascii
    stats = OCRPostprocessStats(pages_scanned=len(pages_markdown))
    cleaned_pages: list[tuple[int, str]] = []

    for page_no, page_md in pages_markdown:
        merged_md, merged_rows = merge_split_table_rows(page_md)
        stats.merged_split_rows += merged_rows

        suspects = find_corrupted_numeric_tokens(merged_md)
        if suspects:
            stats.pages_with_suspect_tokens += 1
            ascii_lines = active_ocr_fn(pdf_path, page_no)
            repaired_md, applied, unresolved = repair_page_numeric_ocr(merged_md, ascii_lines)
            stats.repaired_tokens += len(applied)
            stats.unresolved_tokens += unresolved
            if applied:
                stats.repairs_by_page[page_no] = applied
            cleaned_pages.append((page_no, repaired_md))
        else:
            cleaned_pages.append((page_no, merged_md))

    if stats.merged_split_rows or stats.repaired_tokens or stats.unresolved_tokens:
        logger.info(
            "OCR postprocess '%s': merged_rows=%d | repaired=%d | unresolved=%d | suspect_pages=%d/%d",
            pdf_path.name,
            stats.merged_split_rows,
            stats.repaired_tokens,
            stats.unresolved_tokens,
            stats.pages_with_suspect_tokens,
            stats.pages_scanned,
        )

    return cleaned_pages, stats
