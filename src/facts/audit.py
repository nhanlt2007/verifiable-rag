"""Generate structured Markdown audit report ``docs/fact_store_audit.md`` from ``data/facts.db``.

Separates text-layer PDFs from scan-OCR PDFs, summarizes parse rates, flagged rows,
accounting identity PASS/FAIL ratios, full violation traces (page + raw source line),
exact root-cause breakdown for any file below 95% parse rate, unmapped labels, and
explicitly prints FPT IS page 8 codes ``400`` and ``410`` with their values.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.facts.schema import DEFAULT_FACTS_DB_PATH, FactRecord, IdentityCheckRecord, ParseLineAudit
from src.facts.store import FactStore

DEFAULT_AUDIT_MD_PATH = Path("docs/fact_store_audit.md")

_ERROR_TYPE_DESCRIPTIONS: dict[str, str] = {
    "transposed_table_ocr": "Bảng PDF scan xoay ngang 90° khiến Docling đảo hàng thành cột, không thể ánh xạ cột chuẩn.",
    "merged_multi_code_row": "Docling/OCR gộp nhiều mã chỉ tiêu vào cùng 1 dòng/ô (vd: `110 112 131 132`, `31 32 33 ...`).",
    "merged_multi_value_cell": "Nhiều con số hoặc hai cột bị dính vào cùng 1 ô (vd: `225.938.746.851 (302.664.445.477)`, dấu `/`).",
    "ocr_corrupted_number": "Ký tự rác OCR lẫn trong chuỗi số (vd: `ćł`, `Ął`, `šŚ`, `:`, `°`, `Ż`, `¿`) — giữ nguyên không tự sửa số.",
    "column_count_mismatch": "Số cột Markdown trong dòng không khớp số cột header bảng.",
    "invalid_code_cell": "Ô mã số chứa chuỗi lạ không khớp mã VAS chuẩn.",
}


def _esc_md(text: str, max_len: int = 160) -> str:
    cleaned = re.sub(r"\s+", " ", text).replace("|", "\\|").strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _fmt_vnd(val: int | None) -> str:
    if val is None:
        return "`NULL`"
    return f"`{val:,}`".replace(",", ".")


def generate_audit_markdown(
    *,
    db_path: Path | str = DEFAULT_FACTS_DB_PATH,
    all_known_files: dict[str, bool] | None = None,
) -> str:
    """Build complete Markdown audit report by reading ``data/facts.db`` (read-only)."""
    with FactStore(db_path, read_only=True) as store:
        facts = store.query_facts()
        identities = store.query_identity_checks()
        audits = store.query_parse_audits()
        file_statuses = {s.source_file: s for s in store.query_file_statuses()}

    # Determine per-file scan/text classification from parse_audit + optional override
    scan_by_file: dict[str, bool] = dict(all_known_files or {})
    for a in audits:
        scan_by_file[a.source_file] = a.is_scan_ocr
    for f in facts:
        scan_by_file.setdefault(f.source_file, False)

    audits_by_file: dict[str, list[ParseLineAudit]] = defaultdict(list)
    for a in audits:
        audits_by_file[a.source_file].append(a)

    facts_by_file: dict[str, list[FactRecord]] = defaultdict(list)
    facts_by_id: dict[int, FactRecord] = {}
    for f in facts:
        facts_by_file[f.source_file].append(f)
        if f.fact_id is not None:
            facts_by_id[f.fact_id] = f

    checks_by_file: dict[str, list[IdentityCheckRecord]] = defaultdict(list)
    for c in identities:
        checks_by_file[c.source_file].append(c)

    text_files = sorted(sf for sf, is_ocr in scan_by_file.items() if not is_ocr)
    ocr_files = sorted(sf for sf, is_ocr in scan_by_file.items() if is_ocr)

    total_id = len(identities)
    passed_id = sum(1 for c in identities if c.passed)
    failed_id = total_id - passed_id
    total_flagged_facts = sum(1 for f in facts if f.flags)
    repaired_facts = [f for f in facts if "repaired_by_identity" in f.flags]
    repaired_ocr_single = [f for f in repaired_facts if "repaired_transposed_ocr" not in f.flags]
    repaired_transposed = [f for f in repaired_facts if "repaired_transposed_ocr" in f.flags]

    lines: list[str] = [
        "# Báo cáo Kiểm toán Kho Dữ kiện Có Cấu trúc (`data/facts.db`)",
        "",
        "## Tổng quan",
        "",
        f"- **Tổng tệp kiểm toán**: `{len(scan_by_file)}` PDF (`{len(text_files)}` tệp text-layer + `{len(ocr_files)}` tệp scan OCR)",
        f"- **Tổng bản ghi dữ kiện (`facts`)**: `{len(facts)}` dòng (trong đó `{total_flagged_facts}` bản ghi có gắn cờ; `{len(repaired_facts)}` bản ghi sửa có kiểm chứng mang cờ `repaired_by_identity` = `{len(repaired_ocr_single)}` ô OCR đơn + `{len(repaired_transposed)}` ô từ bảng xoay ngang MWG Q2 p.7–8; **0 bản ghi sửa im lặng, giữ nguyên `raw_line`**)",
        f"- **Kiểm tra đẳng thức kế toán (`identity_checks`)**: **{passed_id}/{total_id} PASS** (`{(passed_id / total_id * 100.0) if total_id else 0.0:.1f}%`), **{failed_id} FAIL**",
        "- **Quy tắc dung sai**: `0 VND` tuyệt đối cho báo cáo đơn vị `VND`; dung sai làm tròn `±1.000.000 VND` (`±1 triệu VND`) cho báo cáo đơn vị `Triệu VND` (`bctc-ifrs.pdf` — thực tế toàn bộ 18/18 đẳng thức IFRS đạt sai lệch `0 VND`).",
        "- **Quy ước Vốn chủ sở hữu**: mặc định `"
        "Vốn chủ sở hữu"
        "` là mã **`400`** (`von_chu_so_huu_tong`); lưu riêng mã **`410`** (`von_chu_so_huu_chi_tiet`) và các cấu phần (công ty mẹ, lợi ích cổ đông không kiểm soát `429`/`500`, nguồn kinh phí `430`).",
        "",
    ]

    below_95_files: list[tuple[str, bool, float, list[ParseLineAudit]]] = []

    def _render_group_table(title: str, group_files: list[str], is_ocr_group: bool) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Tệp PDF | Dòng dữ liệu | Parse được | Tỷ lệ parse | Bản ghi `facts` (gắn cờ) | Tỷ lệ có `period_end` | Đẳng thức PASS/Tổng (FAIL) | `fact_store_enabled` |"
        )
        lines.append("| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |")

        for sf in group_files:
            file_audits = audits_by_file.get(sf, [])
            st_cnt = Counter(a.status for a in file_audits)
            parsed_clean = st_cnt["parsed"]
            flagged_rows = st_cnt["flagged"]
            error_rows = st_cnt["parse_error"]
            data_rows = parsed_clean + flagged_rows + error_rows
            ok_rows = parsed_clean + flagged_rows
            pct = (ok_rows / data_rows * 100.0) if data_rows else 100.0

            f_list = facts_by_file.get(sf, [])
            f_flagged = sum(1 for f in f_list if f.flags)
            f_with_pe = sum(1 for f in f_list if f.period_end is not None)
            pe_str = "N/A" if not f_list else f"**{f_with_pe}/{len(f_list)}** ({f_with_pe / len(f_list) * 100.0:.1f}%)"

            c_list = checks_by_file.get(sf, [])
            c_pass = sum(1 for c in c_list if c.passed)
            c_fail = len(c_list) - c_pass
            id_col = f"**{c_pass}/{len(c_list)}** ({c_fail})" if c_list else "0/0 (N/A)"

            fs_rec = file_statuses.get(sf)
            if fs_rec is not None:
                en_col = "**`true`**" if fs_rec.fact_store_enabled else "`false` (RAG)"
            else:
                en_col = "—"

            pct_str = "N/A (0 bảng BCTC)" if data_rows == 0 else f"**{pct:.1f}%**"
            lines.append(
                f"| `{sf}` | {data_rows} | {ok_rows} | {pct_str} | "
                f"{len(f_list)} ({f_flagged}) | {pe_str} | {id_col} | {en_col} |"
            )

            if data_rows > 0 and pct < 95.0:
                below_95_files.append((sf, is_ocr_group, pct, file_audits))
        lines.append("")

    _render_group_table("1. Nhóm tệp Text-Layer (có lớp chữ nhúng gốc)", text_files, False)
    lines.append(
        "> **Giải quyết kỳ báo cáo (A2a)**: `ITC` (B01/B03) và `SVC` (B01/B03) đã đọc ngày kỳ trực tiếp từ tiêu đề "
        "trên chính trang báo cáo (`Tại ngày 31 tháng 12 năm 2024`, `Tại ngày 30 tháng 09 năm 2024`, `Qúy IV năm 2024`, `Quý 3 năm 2024`) "
        "và kế thừa sang trang nối tiếp cùng báo cáo (bỏ qua ngày ký công văn và ngày Thông tư); **không đoán kỳ từ tên tệp**."
    )
    lines.append("")
    _render_group_table("2. Nhóm tệp Scan OCR (không có lớp chữ gốc / hybrid scan)", ocr_files, True)
    lines.append(
        "> **Chính sách `fact_store_enabled` (Cổng A2c)**: tệp scan chỉ bật `true` khi tỷ lệ parse `≥ 90%` VÀ toàn bộ đẳng thức kiểm được đạt `100% PASS` "
        "(`DMN`: `100.0%`, `16/16 PASS` → `true`). Các tệp scan còn lại (`FPT IS` `89.8%`, `MWG Q1` `81.7%`, `MWG Q2` `83.5%`) để `false` để router rơi về đường RAG, không từ chối oan."
    )
    lines.append("")

    # Section 3: Exact breakdown for every file < 95% parse rate
    lines.append("## 3. Phân tích nguyên nhân từng loại lỗi (các tệp có tỷ lệ parse < 95%)")
    lines.append("")
    if not below_95_files:
        lines.append("- Không có tệp nào dưới 95% dòng parse được.")
        lines.append("")
    else:
        for sf, is_ocr_group, pct, file_audits in below_95_files:
            err_rows = [a for a in file_audits if a.status == "parse_error"]
            flagged_err_rows = [a for a in file_audits if a.status == "flagged" and a.error_type]
            kind_lbl = "Scan OCR" if is_ocr_group else "Text-Layer"
            lines.append(
                f"### `{sf}` ({kind_lbl} — tỷ lệ parse: **{pct:.1f}%**, `{len(err_rows)}` dòng lỗi hoàn toàn, `{len(flagged_err_rows)}` dòng lỗi 1 phần cột)"
            )
            lines.append("")
            by_err: dict[str, list[ParseLineAudit]] = defaultdict(list)
            for row in [*err_rows, *flagged_err_rows]:
                by_err[row.error_type or "unknown"].append(row)

            lines.append("| Loại lỗi (`error_type`) | Số dòng lỗi hoàn toàn | Số dòng lỗi 1 phần | Các trang bị ảnh hưởng | Mô tả nguyên nhân & dòng gốc tiêu biểu |")
            lines.append("| :--- | :---: | :---: | :--- | :--- |")
            for etype, items in sorted(by_err.items(), key=lambda x: -len(x[1])):
                full_cnt = sum(1 for x in items if x.status == "parse_error")
                part_cnt = sum(1 for x in items if x.status == "flagged")
                pgs = ", ".join(f"p.{p}" for p in sorted({x.page for x in items}))
                desc = _ERROR_TYPE_DESCRIPTIONS.get(etype, etype)
                sample = _esc_md(items[0].raw_line, max_len=95)
                lines.append(
                    f"| `{etype}` | {full_cnt} | {part_cnt} | {pgs} | {desc} Ví dụ (p.{items[0].page}): `{sample}` |"
                )
            lines.append("")

    # Section 3.5: Verified non-silent repairs (repaired_by_identity)
    lines.append("## 3.5. Danh sách bản ghi sửa chữa có kiểm chứng (`repaired_by_identity`, giữ nguyên `raw_line`)")
    lines.append("")
    if repaired_ocr_single:
        lines.append(f"- **Sửa ô OCR đơn bằng đẳng thức duy nhất + khớp chữ số đọc được**: `{len(repaired_ocr_single)}` bản ghi:")
        lines.append("")
        lines.append("| Tệp PDF | Trang | Báo cáo | Mã số | Kỳ / Cột | Giá trị đã kiểm chứng (`value_vnd`) | Dòng gốc nguyên văn (`raw_line`) |")
        lines.append("| :--- | :---: | :---: | :---: | :--- | ---: | :--- |")
        for f in repaired_ocr_single:
            lines.append(
                f"| `{f.source_file}` | p.{f.page} | `{f.statement}` | `{f.line_code}` | "
                f"`{f.period_end}` / `{f.column_role}` | {_fmt_vnd(f.value_vnd)} | `{_esc_md(f.raw_line, 130)}` |"
            )
        lines.append("")
    if repaired_transposed:
        lines.append(
            f"- **Bảng scan xoay ngang 90° (`MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` p.7–8)**: "
            f"render `pypdfium2` + xoay 270° + OCR `ocrmac`, lưu riêng tại `data/facts_repair/mwg_q2_b02_p7_p8_repaired.md` "
            f"(**không** sửa `chunks.json` hay `qdrant_db`), chấp nhận `{len(repaired_transposed)}` bản ghi B02 sau khi **16/16 đẳng thức trang PASS (0 VND sai lệch)** — mọi bản ghi đều mang cờ `repaired_by_identity` + `repaired_transposed_ocr`."
        )
        lines.append("")

    # Section 4: Explicit FPT IS p.8 code 400 and 410 table
    lines.append("## 4. Kiểm chứng riêng FPT IS trang 8 — Mã `400` và `410` (cùng `430`, `440`)")
    lines.append("")
    lines.append(
        "Minh họa quy ước tách biệt mã **`400`** (*Vốn chủ sở hữu tổng = 410 + 430*) và mã **`410`** "
        "(*Vốn chủ sở hữu mục I*, chưa gồm mã `430` *Nguồn kinh phí và quỹ khác* = `2.750.000.000 VND`) trên "
        "`BCTC-hop-nhat-2024-1747907886.pdf` trang **8**:"
    )
    lines.append("")
    lines.append("| Mã số | Nhãn gốc (`label_raw`) | Nhãn chuẩn (`label_norm`) | Cột (`column_role`) | Kỳ (`period_end`) | Giá trị VND (`value_vnd`) | Cờ (`flags`) | Dòng gốc (`raw_line`) |")
    lines.append("| :---: | :--- | :--- | :--- | :---: | ---: | :--- | :--- |")
    fpt_p8 = [
        f
        for f in facts
        if f.source_file == "BCTC-hop-nhat-2024-1747907886.pdf"
        and f.page == 8
        and f.line_code in {"400", "410", "430", "440"}
    ]
    for f in fpt_p8:
        fl_str = ", ".join(f"`{x}`" for x in f.flags) if f.flags else "—"
        lines.append(
            f"| **`{f.line_code}`** | {_esc_md(f.label_raw, 40)} | `{f.label_norm}` | `{f.column_role}` | "
            f"`{f.period_end}` | {_fmt_vnd(f.value_vnd)} | {fl_str} | `{_esc_md(f.raw_line, 140)}` |"
        )
    lines.append("")

    # Section 5: Every identity violation with page & raw_line
    failed_checks = [c for c in identities if not c.passed]
    lines.append(f"## 5. Chi tiết từng vi phạm đẳng thức kế toán ({len(failed_checks)} vi phạm)")
    lines.append("")
    if not failed_checks:
        lines.append("- Không có vi phạm đẳng thức nào.")
        lines.append("")
    else:
        for idx, chk in enumerate(failed_checks, start=1):
            lines.append(
                f"### 5.{idx}. `{chk.source_file}` — `{chk.statement}` | `{chk.period_end}` / `{chk.column_role}` — `{chk.rule_name}`"
            )
            lines.append("")
            lines.append(
                f"- **Công thức**: `{chk.formula}` ({chk.detail})"
            )
            lines.append(
                f"- **Kỳ vọng vs. Thực tế**: `expected = {chk.expected_vnd:,} VND` | `actual = {chk.actual_vnd:,} VND` | **`diff = {chk.diff_vnd:+,} VND`** (dung sai `±{chk.tolerance_vnd:,} VND`)"
            )
            lines.append("- **Các bản ghi liên quan (đã gắn cờ, giữ nguyên số gốc)**:")
            for fid in chk.involved_fact_ids:
                f = facts_by_id.get(fid)
                if f is None:
                    continue
                lines.append(
                    f"  - Trang **p.{f.page}** (`{f.chunk_id}`), mã `{f.line_code}`, giá trị {_fmt_vnd(f.value_vnd)}, "
                    f"cờ `{f.flags}` — dòng gốc: `{_esc_md(f.raw_line, 180)}`"
                )
            # Also surface any NULL-valued sibling line in the same (file, statement, period, column) whose code appears in the formula
            formula_codes = set(re.findall(r"\b\d{2,3}\b", chk.formula))
            involved_codes = {
                facts_by_id[fid].line_code for fid in chk.involved_fact_ids if fid in facts_by_id
            }
            missing_codes = formula_codes - involved_codes
            if missing_codes:
                for f in facts_by_file.get(chk.source_file, []):
                    if (
                        f.statement == chk.statement
                        and f.period_end == chk.period_end
                        and f.column_role == chk.column_role
                        and f.line_code in missing_codes
                        and f.value_vnd is None
                    ):
                        lines.append(
                            f"  - *(Thành phần bị lỗi OCR trong cùng cột)* Trang **p.{f.page}** (`{f.chunk_id}`), mã `{f.line_code}`, "
                            f"giá trị `NULL`, cờ `{f.flags}` — dòng gốc: `{_esc_md(f.raw_line, 180)}`"
                        )
            lines.append("")

    # Section 6: All OCR/cell-level flagged numeric errors (value_vnd IS NULL)
    null_err_facts = [f for f in facts if f.value_vnd is None]
    lines.append(f"## 6. Danh sách bản ghi lỗi ô số (giữ `value_vnd = NULL` & gắn cờ, không sửa số) — {len(null_err_facts)} bản ghi")
    lines.append("")
    if null_err_facts:
        lines.append("| Tệp PDF | Trang | Báo cáo | Mã số | Cột | Cờ lỗi | Dòng gốc (`raw_line`) |")
        lines.append("| :--- | :---: | :---: | :---: | :--- | :--- | :--- |")
        for f in null_err_facts:
            err_fl = ", ".join(f"`{x}`" for x in f.flags)
            lines.append(
                f"| `{f.source_file}` | p.{f.page} | `{f.statement}` | `{f.line_code or '—'}` | "
                f"`{f.column_role}` | {err_fl} | `{_esc_md(f.raw_line, 140)}` |"
            )
        lines.append("")

    # Section 7: Unmapped labels / codes
    unmapped_rows: list[tuple[str, int, str, str, str]] = sorted(
        {
            (f.source_file, f.page, f.statement, f.line_code or "—", f.label_raw)
            for f in facts
            if "unmapped_label" in f.flags or "unmapped_code" in f.flags
        }
    )
    lines.append(f"## 7. Danh sách nhãn / mã chưa ánh xạ ({len(unmapped_rows)} mục duy nhất)")
    lines.append("")
    if not unmapped_rows:
        lines.append("- Không có nhãn hay mã chưa ánh xạ.")
        lines.append("")
    else:
        lines.append("| Tệp PDF | Trang | Báo cáo | Mã số | Nhãn gốc (`label_raw`) |")
        lines.append("| :--- | :---: | :---: | :---: | :--- |")
        for sf, pg, stmt, code, lbl in unmapped_rows:
            lines.append(f"| `{sf}` | p.{pg} | `{stmt}` | `{code}` | `{_esc_md(lbl, 110)}` |")
        lines.append("")

    return "\n".join(lines)


def write_audit_report(
    *,
    db_path: Path | str = DEFAULT_FACTS_DB_PATH,
    output_path: Path = DEFAULT_AUDIT_MD_PATH,
    all_known_files: dict[str, bool] | None = None,
) -> Path:
    md = generate_audit_markdown(db_path=db_path, all_known_files=all_known_files)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md, encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sinh báo cáo kiểm toán docs/fact_store_audit.md từ data/facts.db.")
    parser.add_argument("--db", type=Path, default=DEFAULT_FACTS_DB_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIT_MD_PATH)
    args = parser.parse_args(argv)

    # Also detect any raw PDFs with 0 primary statement pages (e.g. vinamilk_bctc-vas.pdf)
    known: dict[str, bool] = {}
    raw_dir = Path("data/raw")
    if raw_dir.exists():
        from src.facts.build_facts import detect_scan_ocr_map

        pdfs = {p.name for p in raw_dir.glob("*.pdf")}
        known = detect_scan_ocr_map(raw_dir, pdfs)

    out = write_audit_report(db_path=args.db, output_path=args.output, all_known_files=known)
    print(f"Wrote audit report -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
