"""Verified, non-silent scan table repair strategies (Phase A2b).

Implements exactly three disciplined, verifiable repair mechanisms:
1. ``ocr_corrupted_number`` -> ``repair_corrupted_numbers_by_identity``:
   Only accepts a candidate integer when accounting identities uniquely force ONE value
   AND the readable digits in the corrupted raw cell match the candidate digits.
   Marks repaired records with ``repaired_by_identity`` and NEVER modifies ``raw_line``.
2. ``merged_multi_code_row`` / ``merged_multi_value_cell`` -> ``repair_merged_rows_by_identity``:
   Only splits when ``len(codes) == len(values)`` in every populated column AND all
   related accounting identities PASS; otherwise keeps the original error flags.
3. ``transposed_table_ocr`` (MWG Q2 p.7-8) -> ``build_repaired_mwg_q2_b02_chunks``:
   Uses upright-rotated (270 deg) OCR saved under ``data/facts_repair/`` (NEVER editing
   ``chunks.json``, ``qdrant_db``, or any RAG index), parses via the standard extractor,
   and accepts ONLY when all accounting identities on the repaired pages PASS.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.facts.extractor import (
    _VAS_CODE_MULTI_RE,
    LineCodeCatalog,
    _split_md_cells,
    extract_facts_from_document_pages,
    parse_money_cell,
)
from src.facts.identities import evaluate_identities
from src.facts.schema import FactRecord, ParseLineAudit
from src.facts.statement_classifier import strip_diacritics

DEFAULT_REPAIR_DIR = Path("data/facts_repair")
MWG_Q2_SOURCE_FILE = "MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf"
MWG_Q2_OCR_JSON = DEFAULT_REPAIR_DIR / "mwg_q2_p7_p8_rot270_ocr.json"
MWG_Q2_REPAIRED_MD = DEFAULT_REPAIR_DIR / "mwg_q2_b02_p7_p8_repaired.md"

_CORRUPT_CELL_CHARS_RE = re.compile(r"[^\d.,()\-\s]")
_LEADING_ROW_NUM_RE = re.compile(r"^\d{1,2}\s+")


def _extract_code_list(cell: str) -> list[str]:
    return [m.group(1) for m in _VAS_CODE_MULTI_RE.finditer(cell.strip())]


@dataclass(slots=True)
class RepairSummary:
    """Audit summary of verified A2b repairs (no silent mutations)."""

    ocr_repaired_count: int = 0
    ocr_repaired_details: list[dict[str, Any]] = None  # type: ignore[assignment]
    merged_rows_repaired: int = 0
    transposed_pages_accepted: bool = False
    transposed_facts_added: int = 0
    transposed_identities_passed: int = 0
    transposed_identities_total: int = 0

    def __post_init__(self) -> None:
        if self.ocr_repaired_details is None:
            self.ocr_repaired_details = []


# ---------------------------------------------------------------------------
# Helper: extract the raw corrupted cell for a specific fact & check digit match
# ---------------------------------------------------------------------------


_CANONICAL_ROLE_RANK: dict[str, int] = {
    "current": 0,
    "prior": 1,
    "quarter_current": 0,
    "quarter_prior": 1,
    "cumulative_current": 2,
    "cumulative_prior": 3,
}


def _extract_corrupted_cell_from_raw_line(rec: FactRecord, group_roles: Sequence[str]) -> str:
    """Locate the raw numeric cell corresponding to ``rec.column_role`` inside ``rec.raw_line``."""
    cells = _split_md_cells(rec.raw_line)
    if not cells:
        return ""
    n_val_cols = max(1, len(group_roles))
    role_order = sorted(group_roles, key=lambda r: _CANONICAL_ROLE_RANK.get(r, 99))
    if rec.column_role in role_order and len(cells) >= n_val_cols:
        idx_from_right = n_val_cols - role_order.index(rec.column_role)
        val_cell = cells[-idx_from_right]
        if val_cell and _CORRUPT_CELL_CHARS_RE.search(val_cell):
            return val_cell
    # Fallback: pick the rightmost cell containing digits and corruption characters
    for cell in reversed(cells):
        if _CORRUPT_CELL_CHARS_RE.search(cell) and re.search(r"\d{3,}", cell):
            return cell
    return ""


def corrupted_cell_matches_candidate(raw_cell: str, candidate_vnd: int) -> bool:
    """Return True iff every readable digit & sign in ``raw_cell`` agrees with ``candidate_vnd``.

    Example: ``"1.649.003.432.66ćł"`` -> readable digits ``"164900343266"`` (12 digits),
    candidate ``1649003432666`` (13 digits) -> exact prefix match -> True.
    Example: ``"6.881.598.771:220"`` -> readable digits ``"6881598771220"`` -> exact match -> True.
    Example: ``"(1.095.702.481) EOD. IS"`` -> negative sign + digits ``"1095702481"`` -> match -> True.
    """
    s = raw_cell.strip()
    if not s:
        return False

    # Reject multi-value cells (e.g. "225.938.746.851 (302.664.445.477)") — those belong to merged strategy
    money_runs = re.findall(r"\d{1,3}(?:\.\d{3}){2,}", s)
    if len(money_runs) >= 2:
        return False

    is_raw_neg = s.startswith("(") or s.startswith("-")
    if is_raw_neg and candidate_vnd > 0:
        return False
    if (not is_raw_neg) and candidate_vnd < 0:
        return False

    # Keep only ASCII digits from the numeric token portion (strip trailing non-digit text like "EOD. IS")
    first_tok = s.split()[0] if len(s.split()) > 1 and not re.search(r"\d", " ".join(s.split()[1:])) else s
    readable_digits = "".join(ch for ch in first_tok if ch.isdigit())
    cand_digits = str(abs(candidate_vnd))

    if len(readable_digits) < 4:
        return False
    if len(readable_digits) > len(cand_digits):
        return False
    # Allow at most 3 unreadable/corrupted digits lost at the corrupted positions
    if len(cand_digits) - len(readable_digits) > 3:
        return False

    # Must match as an exact prefix OR ordered subsequence with strong prefix agreement (>= 6 leading digits)
    if cand_digits.startswith(readable_digits):
        return True
    min_prefix = min(6, len(readable_digits))
    if cand_digits[:min_prefix] != readable_digits[:min_prefix]:
        return False
    # Verify remaining readable digits appear in exact order inside cand_digits
    pos = 0
    for ch in readable_digits:
        idx = cand_digits.find(ch, pos)
        if idx < 0:
            return False
        pos = idx + 1
    return True


# ---------------------------------------------------------------------------
# Strategy 1: Repair ocr_corrupted_number strictly via unique accounting identities
# ---------------------------------------------------------------------------


def _solve_group_ocr_repairs(
    statement: str,
    group_facts: list[FactRecord],
    group_roles: Sequence[str],
) -> list[tuple[FactRecord, int, str]]:
    """Find uniquely forced repairs inside one ``(file, statement, period, column_role)`` group."""
    by_code: dict[str, FactRecord] = {}
    for rec in group_facts:
        if rec.line_code and rec.line_code not in by_code:
            by_code[rec.line_code] = rec

    def _val(code: str) -> int | None:
        r = by_code.get(code)
        return r.value_vnd if r is not None else None

    # Candidate constraints per code: list of (forced_value_vnd, equation_label)
    constraints: dict[str, list[tuple[int, str]]] = defaultdict(list)

    def _add_sum_eq(total_c: str, term_codes: Sequence[str], eq_name: str, signs: Sequence[int] | None = None) -> None:
        """Equation: total_c = sum(sign_i * term_i). Solves if exactly ONE variable is None & corrupted."""
        s_vec = list(signs) if signs is not None else [1] * len(term_codes)
        # All variables in equation: (code, coeff_on_rhs) where LHS - RHS = 0 -> total - sum(s_i * term_i) = 0
        vars_in_eq: list[tuple[str, int]] = [(total_c, 1)] + [(c, -s) for c, s in zip(term_codes, s_vec, strict=True)]
        missing: list[tuple[str, int]] = []
        known_sum = 0
        for code, coeff in vars_in_eq:
            v = _val(code)
            if v is None:
                missing.append((code, coeff))
            else:
                known_sum += coeff * v
        if len(missing) != 1:
            return
        miss_code, miss_coeff = missing[0]
        rec = by_code.get(miss_code)
        if rec is None or "ocr_corrupted_number" not in rec.flags:
            return
        # Solve: known_sum + miss_coeff * x = 0  =>  x = -known_sum / miss_coeff
        forced = -known_sum // miss_coeff
        constraints[miss_code].append((forced, eq_name))

    if statement == "B01":
        if "270" in by_code and "100" in by_code and "200" in by_code:
            _add_sum_eq("270", ["100", "200"], "b01_270_eq_100_plus_200")
        if "270" in by_code and "440" in by_code:
            _add_sum_eq("270", ["440"], "b01_270_eq_440")
        if "440" in by_code and "300" in by_code and "400" in by_code:
            _add_sum_eq("440", ["300", "400"], "b01_440_eq_300_plus_400")
        if "300" in by_code and "310" in by_code and "330" in by_code:
            _add_sum_eq("300", ["310", "330"], "b01_300_eq_310_plus_330")
        if "400" in by_code and "410" in by_code:
            if "430" in by_code:
                _add_sum_eq("400", ["410", "430"], "b01_400_eq_410_plus_430")
            else:
                _add_sum_eq("400", ["410"], "b01_400_eq_410")

    elif statement == "B02":
        # 10 = 01 - 02 (or 01 + 02 if template prints 02 as negative)
        if "10" in by_code and "01" in by_code and "02" in by_code:
            r02 = by_code["02"]
            r11 = by_code.get("11")
            neg_tpl = (r02.value_vnd is not None and r02.value_vnd < 0) or (
                r02.value_vnd is None and _extract_corrupted_cell_from_raw_line(r02, group_roles).startswith("(")
            ) or (r11 is not None and r11.value_vnd is not None and r11.value_vnd < 0)
            _add_sum_eq("10", ["01", "02"], "b02_10_eq_01_minus_02", signs=[1, 1 if neg_tpl else -1])

        # 20 = 10 - 11 (sign-aware)
        if "20" in by_code and "10" in by_code and "11" in by_code:
            r11 = by_code["11"]
            neg_11 = (r11.value_vnd is not None and r11.value_vnd < 0) or (
                r11.value_vnd is None and _extract_corrupted_cell_from_raw_line(r11, group_roles).startswith("(")
            )
            _add_sum_eq("20", ["10", "11"], "b02_20_eq_10_minus_11", signs=[1, 1 if neg_11 else -1])

        # 50 = 30 + 40 (+ 45 if present)
        if "50" in by_code and "30" in by_code and "40" in by_code:
            terms = ["30", "40", *(["45"] if "45" in by_code else [])]
            _add_sum_eq("50", terms, "b02_50_eq_30_plus_40")

        # 60 = 50 - 51 - 52 (sign-aware from 11 and 51)
        if "60" in by_code and "50" in by_code and ("51" in by_code or "52" in by_code):
            r11 = by_code.get("11")
            r51 = by_code.get("51")
            r50 = by_code["50"]
            neg_tax = (r11 is not None and r11.value_vnd is not None and r11.value_vnd < 0) or (
                r51 is not None
                and r51.value_vnd is not None
                and r51.value_vnd < 0
                and r50.value_vnd is not None
                and r50.value_vnd > 0
            )
            tax_terms = [*([ "51"] if "51" in by_code else []), *(["52"] if "52" in by_code else [])]
            tax_signs = [1] + ([1] * len(tax_terms) if neg_tax else [-1] * len(tax_terms))
            _add_sum_eq("60", ["50", *tax_terms], "b02_60_eq_50_minus_51_minus_52", signs=tax_signs)

        # 60 = 61 + 62
        if "60" in by_code and "61" in by_code and "62" in by_code:
            _add_sum_eq("60", ["61", "62"], "b02_60_eq_61_plus_62")

    accepted: list[tuple[FactRecord, int, str]] = []
    for code, cands in constraints.items():
        unique_vals = {val for val, _ in cands}
        if len(unique_vals) != 1:
            # Conflicting equations -> refuse repair!
            continue
        forced_val = next(iter(unique_vals))
        rec = by_code[code]
        raw_cell = _extract_corrupted_cell_from_raw_line(rec, group_roles)
        if corrupted_cell_matches_candidate(raw_cell, forced_val):
            eq_names = "+".join(sorted({eq for _, eq in cands}))
            accepted.append((rec, forced_val, eq_names))
    return accepted


def repair_corrupted_numbers_by_identity(
    facts: list[FactRecord],
    audits: list[ParseLineAudit] | None = None,
) -> list[dict[str, Any]]:
    """Repair ``ocr_corrupted_number`` records strictly when uniquely forced by accounting identities.

    Every repaired record receives the ``repaired_by_identity`` flag; ``raw_line`` is NEVER altered.
    """
    repairs: list[dict[str, Any]] = []
    # Determine column_role ordering per (source_file, statement) for accurate cell extraction
    roles_by_fs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rec in facts:
        key_fs = (rec.source_file, rec.statement)
        if rec.column_role not in roles_by_fs[key_fs]:
            roles_by_fs[key_fs].append(rec.column_role)

    # Up to 2 passes (e.g., repairing 400 unlocks 440=300+400)
    for _pass in range(2):
        grouped: dict[tuple[str, str, str | None, str], list[FactRecord]] = defaultdict(list)
        for rec in facts:
            if rec.unit_raw not in {None, "VND"}:
                # Only exact-0-tolerance VND equations allow unique exact-integer repair
                continue
            grouped[(rec.source_file, rec.statement, rec.period_end, rec.column_role)].append(rec)

        pass_count = 0
        for (sf, stmt, pend, col_role), grp in grouped.items():
            found = _solve_group_ocr_repairs(stmt, grp, roles_by_fs[(sf, stmt)])
            for rec, forced_val, eq_names in found:
                rec.value_vnd = forced_val
                rec.flags = sorted(
                    (set(rec.flags) - {"ocr_corrupted_number"}) | {"repaired_by_identity"}
                )
                repairs.append(
                    {
                        "source_file": sf,
                        "page": rec.page,
                        "statement": stmt,
                        "line_code": rec.line_code,
                        "period_end": pend,
                        "column_role": col_role,
                        "repaired_value_vnd": forced_val,
                        "equation": eq_names,
                        "raw_line": rec.raw_line,
                    }
                )
                pass_count += 1
        if pass_count == 0:
            break

    # Update corresponding parse_audit rows ONLY when ALL facts sharing that raw_line are now non-null
    if audits and repairs:
        repaired_lines = {(r["source_file"], r["page"], r["raw_line"]) for r in repairs}
        facts_by_line: dict[tuple[str, int, str], list[FactRecord]] = defaultdict(list)
        for rec in facts:
            key = (rec.source_file, rec.page, rec.raw_line)
            if key in repaired_lines:
                facts_by_line[key].append(rec)

        for aud in audits:
            key = (aud.source_file, aud.page, aud.raw_line)
            if key not in repaired_lines:
                continue
            line_facts = facts_by_line.get(key, [])
            if any(f.value_vnd is not None for f in line_facts):
                all_ok = all(f.value_vnd is not None for f in line_facts)
                aud.status = "flagged"
                if all_ok:
                    aud.error_type = None
                aud.detail = (
                    (aud.detail + " | " if aud.detail else "") + "repaired_by_identity"
                )

    return repairs


# ---------------------------------------------------------------------------
# Strategy 2: Strict count-matched split for merged_multi_code_row verified by identities
# ---------------------------------------------------------------------------


def repair_merged_rows_by_identity(
    facts: list[FactRecord],
    audits: list[ParseLineAudit],
    catalog: LineCodeCatalog,
) -> int:
    """Attempt 1-to-1 split of ``merged_multi_code_row`` ONLY when counts match AND identities PASS."""
    # Index existing facts by (source_file, statement) to know column roles/periods/company
    template_by_fs: dict[tuple[str, str], list[tuple[str, str | None, str | None, str, str | None]]] = {}
    for rec in facts:
        k = (rec.source_file, rec.statement)
        entry = (rec.column_role, rec.period_type, rec.period_end, rec.company, rec.unit_raw)
        lst = template_by_fs.setdefault(k, [])
        if entry[0] not in {x[0] for x in lst}:
            lst.append(entry)

    repaired_rows = 0
    for aud in audits:
        if aud.status != "parse_error" or aud.error_type != "merged_multi_code_row" or not aud.statement:
            continue
        col_specs = template_by_fs.get((aud.source_file, aud.statement))
        if not col_specs:
            continue
        cells = _split_md_cells(aud.raw_line)
        n_vals = len(col_specs)
        if len(cells) < n_vals + 1:
            continue

        # Locate the cell with multiple VAS codes
        codes: list[str] = []
        for c in cells[:-n_vals]:
            found_c = _extract_code_list(c)
            if len(found_c) >= 2:
                codes = found_c
                break
        if len(codes) < 2:
            continue

        val_cells = cells[-n_vals:]
        # Every non-empty value cell MUST contain EXACTLY len(codes) valid money tokens
        per_col_vals: list[list[int | None]] = []
        counts_match = True
        any_non_empty = False
        for vc in val_cells:
            s = vc.strip()
            if not s or s in {"-", "–", "—"}:
                per_col_vals.append([None] * len(codes))
                continue
            any_non_empty = True
            toks = s.split()
            if len(toks) != len(codes):
                counts_match = False
                break
            parsed_col: list[int | None] = []
            for t in toks:
                pm = parse_money_cell(t, unit_raw=col_specs[0][4])
                if pm.status == "value":
                    parsed_col.append(pm.value_vnd)
                elif pm.status == "empty":
                    parsed_col.append(None)
                else:
                    counts_match = False
                    break
            if not counts_match:
                break
            per_col_vals.append(parsed_col)

        if not counts_match or not any_non_empty:
            continue

        # Construct tentative facts and test ALL related accounting identities
        tentative: list[FactRecord] = []
        for idx_c, code in enumerate(codes):
            label_norm = catalog.resolve_vas(aud.statement, code)
            for col_i, (col_role, ptype, pend, comp, unit_raw) in enumerate(col_specs):
                val = per_col_vals[col_i][idx_c]
                if val is None:
                    continue
                tentative.append(
                    FactRecord(
                        company=comp,
                        period_type=ptype,
                        period_end=pend,
                        statement=aud.statement,
                        line_code=code,
                        label_raw=f"[split:{code}]",
                        label_norm=label_norm,
                        value_vnd=val,
                        column_role=col_role,
                        unit_raw=unit_raw,
                        source_file=aud.source_file,
                        page=aud.page,
                        chunk_id=aud.chunk_id,
                        raw_line=aud.raw_line,
                        flags=["repaired_by_identity", "repaired_merged_row"],
                    )
                )

        if not tentative:
            continue

        # Verify identities on combined (existing facts for this file+statement + tentative)
        same_fs_existing = [
            FactRecord(
                company=f.company,
                period_type=f.period_type,
                period_end=f.period_end,
                statement=f.statement,
                line_code=f.line_code,
                label_raw=f.label_raw,
                label_norm=f.label_norm,
                value_vnd=f.value_vnd,
                column_role=f.column_role,
                unit_raw=f.unit_raw,
                source_file=f.source_file,
                page=f.page,
                chunk_id=f.chunk_id,
                raw_line=f.raw_line,
                flags=list(f.flags),
                fact_id=f.fact_id,
            )
            for f in facts
            if f.source_file == aud.source_file and f.statement == aud.statement
        ]
        # Give tentative records negative sentinel fact_ids so we know which checks touch them
        for ti, tf in enumerate(tentative, start=1):
            tf.fact_id = -ti
        checks = evaluate_identities([*same_fs_existing, *tentative])
        touching = [c for c in checks if any(fid < 0 for fid in c.involved_fact_ids)]
        if touching and all(c.passed for c in touching):
            for tf in tentative:
                tf.fact_id = None
            facts.extend(tentative)
            aud.status = "flagged"
            aud.error_type = None
            aud.detail = f"repaired_by_identity: split {len(codes)} codes verified by {len(touching)} identities"
            repaired_rows += 1

    return repaired_rows


# ---------------------------------------------------------------------------
# Strategy 3: Upright rotated OCR repair for MWG Q2 B02 (p.7-8) -> data/facts_repair/
# ---------------------------------------------------------------------------


def _reconstruct_mwg_q2_b02_page_markdown(
    page_num: int,
    ocr_items: Sequence[Mapping[str, Any]],
) -> str:
    """Reconstruct an upright 4-column B02 Markdown table from Apple Vision bbox JSON."""
    # Column anchor x-positions from the four "VNĐ" sub-headers (or standard upright defaults)
    vnd_xs = sorted(
        float(it["bbox"][0])
        for it in ocr_items
        if strip_diacritics(str(it["text"])).strip() == "vnd" and float(it["bbox"][1]) > 0.65 and float(it["bbox"][0]) > 0.30
    )
    if len(vnd_xs) == 4:
        # Midpoints between consecutive numeric columns
        col_bounds = [
            vnd_xs[0] - 0.06,
            (vnd_xs[0] + vnd_xs[1]) / 2 - 0.015,
            (vnd_xs[1] + vnd_xs[2]) / 2 - 0.015,
            (vnd_xs[2] + vnd_xs[3]) / 2 - 0.015,
        ]
    else:
        col_bounds = [0.37, 0.50, 0.63, 0.77]

    # Locate the "Mã" / "số" column x-center
    code_xs = [
        float(it["bbox"][0])
        for it in ocr_items
        if strip_diacritics(str(it["text"])).strip() in {"ma", "so"} and float(it["bbox"][1]) > 0.70 and 0.22 <= float(it["bbox"][0]) <= 0.36
    ]
    code_x = min(code_xs) if code_xs else (0.28 if page_num == 7 else 0.32)
    note_x = code_x + 0.045

    # Stop below the bottom of the B02 table (signature block / "(Tiếp theo)")
    data_items: list[dict[str, Any]] = []
    # Find the lowest y of the header ("VNĐ" row)
    header_y = min(
        (float(it["bbox"][1]) for it in ocr_items if strip_diacritics(str(it["text"])).strip() == "vnd" and float(it["bbox"][1]) > 0.65),
        default=0.73,
    )
    stop_y = 0.0
    for it in ocr_items:
        norm_t = strip_diacritics(str(it["text"]))
        if any(kw in norm_t for kw in ("nguoi lap", "giam doc tai chinh", "tong giam doc", "tiep theo", "30/74")):
            stop_y = max(stop_y, float(it["bbox"][1]) + float(it["bbox"][3]))

    for it in ocr_items:
        y = float(it["bbox"][1])
        txt_norm = strip_diacritics(str(it["text"])).strip()
        if txt_norm == "vnd" or y >= header_y - 0.004 or y <= stop_y + 0.005:
            continue
        data_items.append(dict(it))

    # Build row anchors strictly from VAS line codes in the code column (plus rows 01/02 if code OCR missed "01")
    code_anchors: list[dict[str, Any]] = []
    for it in data_items:
        bx = float(it["bbox"][0])
        cy = float(it["bbox"][1]) + float(it["bbox"][3]) / 2.0
        txt = str(it["text"]).strip()
        if abs(bx - code_x) <= 0.025 and re.fullmatch(r"\d{1,2}", txt):
            code = txt.zfill(2)
            code_anchors.append({"code": code, "cy": cy, "labels": [], "note": "", "vals": ["", "", "", ""]})

    # If row 01 ("Doanh thu bán hàng và cung cấp dịch vụ") had its code "01" clipped, add anchor from its label
    if page_num == 7 and not any(a["code"] == "01" for a in code_anchors):
        for it in data_items:
            if float(it["bbox"][0]) < code_x - 0.05 and "doanh thu ban hang" in strip_diacritics(str(it["text"])):
                cy = float(it["bbox"][1]) + float(it["bbox"][3]) / 2.0
                code_anchors.append({"code": "01", "cy": cy, "labels": [], "note": "", "vals": ["", "", "", ""]})
                break

    code_anchors.sort(key=lambda a: -a["cy"])
    if not code_anchors:
        return ""

    # Estimate subtle horizontal page tilt dy/dx using rows that have BOTH code and rightmost value
    # (for MWG Q2 p.7/p.8 scan, the right edge sits slightly higher/lower by ~0.008)
    for it in data_items:
        bx = float(it["bbox"][0])
        cy = float(it["bbox"][1]) + float(it["bbox"][3]) / 2.0
        txt = str(it["text"]).strip()
        if not txt:
            continue
        # Skip the code token itself
        if abs(bx - code_x) <= 0.025 and re.fullmatch(r"\d{1,2}", txt):
            continue

        # Assign to nearest row anchor in y (with gentle tilt allowance for right-side numeric cols)
        # Note: for wrapped label lines (below the code line), prefer the anchor directly above if within 0.028
        if bx < code_x - 0.03:
            # Label column: match nearest anchor (or anchor just above for wrapped continuation text)
            best = min(code_anchors, key=lambda a: abs(a["cy"] - cy))
            if abs(best["cy"] - cy) <= 0.032:
                # Skip standalone row index digits like "4", "7", "12"
                if not re.fullmatch(r"\d{1,2}", txt):
                    best["labels"].append((-cy, bx, _LEADING_ROW_NUM_RE.sub("", txt)))
        elif abs(bx - note_x) <= 0.035 and bx < col_bounds[0]:
            best = min(code_anchors, key=lambda a: abs(a["cy"] - cy))
            if abs(best["cy"] - cy) <= 0.022:
                best["note"] = (best["note"] + " " + txt).strip()
        elif bx >= col_bounds[0] - 0.01:
            # Determine which of the 4 value columns this token belongs to
            col_idx = 3
            for ci in range(3):
                if bx < col_bounds[ci + 1]:
                    col_idx = ci
                    break
            # Find closest anchor in y whose target column is still empty
            candidates = sorted(
                (a for a in code_anchors if not a["vals"][col_idx]),
                key=lambda a: abs(a["cy"] - cy),
            )
            if candidates and abs(candidates[0]["cy"] - cy) <= 0.032:
                candidates[0]["vals"][col_idx] = txt

    # Emit clean Markdown matching standard VAS B02 4-column header (derived directly from the page's OCR header)
    md_lines = [
        "## Công ty Cổ phần Đầu tư Thế Giới Di Động",
        "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT GIỮA NIÊN ĐỘ",
        "cho kỳ kế toán sáu tháng kết thúc ngày 30 tháng 6 năm 2024",
        "Đơn vị tính: VND",
        "",
        "| CHỈ TIÊU | Mã số | Thuyết minh | Quý 2/2024 | Lũy kế 6 tháng kết thúc ngày 30/06/2024 | Quý 2/2023 | Lũy kế 6 tháng kết thúc ngày 30/06/2023 |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for a in code_anchors:
        lbl = " ".join(part for _, _, part in sorted(a["labels"])).strip()
        v0, v1, v2, v3 = a["vals"]
        md_lines.append(f"| {lbl} | {a['code']} | {a['note']} | {v0} | {v1} | {v2} | {v3} |")
    return "\n".join(md_lines)


def build_repaired_mwg_q2_b02(
    *,
    catalog: LineCodeCatalog,
    ocr_json_path: Path = MWG_Q2_OCR_JSON,
    out_md_path: Path = MWG_Q2_REPAIRED_MD,
) -> tuple[list[FactRecord], list[ParseLineAudit], int, int]:
    """Parse rotated-OCR MWG Q2 B02 (p.7-8) and return facts ONLY if all page identities PASS.

    Reads ``data/facts_repair/mwg_q2_p7_p8_rot270_ocr.json`` (generated via ``pypdfium2`` +
    ``ocrmac``) so normal builds and offline tests never need live Vision XPC.
    Returns ``(accepted_facts, accepted_audits, identities_passed, identities_total)``.
    """
    if not ocr_json_path.exists():
        return [], [], 0, 0

    raw_pages = json.loads(ocr_json_path.read_text(encoding="utf-8"))
    chunks_by_page: dict[int, list[dict[str, Any]]] = {}
    md_sections: list[str] = [
        f"# Repaired Rotated OCR Tables — `{MWG_Q2_SOURCE_FILE}` (pages 7–8)",
        "",
        "> Generated via `pypdfium2` (250 DPI, rotate 270°) + `ocrmac` (`vi-VT`).",
        "> Stored solely in `data/facts_repair/`; NEVER modifies `chunks.json` or `qdrant_db`.",
        "",
    ]

    for pg in (7, 8):
        items = raw_pages.get(str(pg), [])
        if not items:
            continue
        page_md = _reconstruct_mwg_q2_b02_page_markdown(pg, items)
        if not page_md:
            continue
        md_sections.append(f"## Trang {pg}")
        md_sections.append("")
        md_sections.append(page_md)
        md_sections.append("")
        chunks_by_page[pg] = [
            {
                "chunk_id": f"MWG_Baocaotaichinh_Q2_2024_Hopnhat_repair_p{pg}",
                "source_file": MWG_Q2_SOURCE_FILE,
                "company": "Công ty Cổ phần Đầu tư Thế Giới Di Động",
                "standard": "VAS",
                "unit": "VND",
                "page": pg,
                "text": page_md,
            }
        ]

    if not chunks_by_page:
        return [], [], 0, 0

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(md_sections), encoding="utf-8")

    extracted = extract_facts_from_document_pages(
        source_file=MWG_Q2_SOURCE_FILE,
        company="Công ty Cổ phần Đầu tư Thế Giới Di Động",
        standard="VAS",
        unit_default="VND",
        is_scan_ocr=True,
        chunks_by_page=chunks_by_page,
        catalog=catalog,
    )

    # Allow verified identity repair for any single-digit OCR artifact on the rotated pages too
    repair_corrupted_numbers_by_identity(extracted.facts, extracted.parse_audits)

    # Evaluate accounting identities on the repaired B02 pages (p.7 + p.8 together)
    checks = evaluate_identities(extracted.facts)
    total_chk = len(checks)
    passed_chk = sum(1 for c in checks if c.passed)

    # STRICT A2b ACCEPTANCE GATE: accept ONLY when identities exist AND 100% PASS!
    if total_chk == 0 or passed_chk != total_chk:
        return [], [], passed_chk, total_chk

    # Mark every repaired fact transparently with repaired_by_identity (Gate A2d)
    for rec in extracted.facts:
        if rec.value_vnd is not None and "repaired_by_identity" not in rec.flags:
            rec.flags = sorted(set(rec.flags) | {"repaired_by_identity", "repaired_transposed_ocr"})

    return extracted.facts, extracted.parse_audits, passed_chk, total_chk


def apply_verified_repairs(
    facts: list[FactRecord],
    audits: list[ParseLineAudit],
    *,
    catalog: LineCodeCatalog,
    mwg_q2_ocr_json: Path = MWG_Q2_OCR_JSON,
    mwg_q2_out_md: Path = MWG_Q2_REPAIRED_MD,
) -> RepairSummary:
    """Run all three verified A2b repair strategies and return a structured audit summary."""
    summary = RepairSummary()

    # 1. Transposed table repair (MWG Q2 p.7-8) — accept ONLY if all page identities PASS
    has_mwg_q2_transposed = any(
        a.source_file == MWG_Q2_SOURCE_FILE and a.error_type == "transposed_table_ocr"
        for a in audits
    )
    if has_mwg_q2_transposed and mwg_q2_ocr_json.exists():
        rep_facts, rep_audits, p_ok, p_tot = build_repaired_mwg_q2_b02(
            catalog=catalog,
            ocr_json_path=mwg_q2_ocr_json,
            out_md_path=mwg_q2_out_md,
        )
        summary.transposed_identities_passed = p_ok
        summary.transposed_identities_total = p_tot
        if rep_facts:
            summary.transposed_pages_accepted = True
            summary.transposed_facts_added = len(rep_facts)
            # Replace failed transposed_table_ocr audit entries on MWG Q2 p.7-8 with verified repaired audits
            audits[:] = [
                a
                for a in audits
                if not (a.source_file == MWG_Q2_SOURCE_FILE and a.page in {7, 8} and a.error_type == "transposed_table_ocr")
            ]
            audits.extend(rep_audits)
            facts.extend(rep_facts)

    # 2. Identity-verified OCR single-number repair across all files
    ocr_repairs = repair_corrupted_numbers_by_identity(facts, audits)
    summary.ocr_repaired_count = len(ocr_repairs)
    summary.ocr_repaired_details = ocr_repairs

    # 3. Identity-verified merged_multi_code_row split
    summary.merged_rows_repaired = repair_merged_rows_by_identity(facts, audits, catalog)

    return summary
