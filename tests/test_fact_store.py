"""Offline unit tests for the Phase A structured financial fact store (``src/facts/``).

Strictly obeys B2: NEVER writes to or mutates ``data/facts.db``, ``data/qdrant_db/``,
or ``data/ingest_manifest.json``. All persistence tests use ``tmp_path`` or ``:memory:``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.facts.audit import generate_audit_markdown
from src.facts.extractor import (
    extract_facts_from_chunks,
    load_line_code_catalog,
    parse_money_cell,
)
from src.facts.header_parser import parse_table_header, parse_unit_from_text
from src.facts.identities import evaluate_identities
from src.facts.schema import DEFAULT_FACTS_DB_PATH, FactRecord
from src.facts.statement_classifier import classify_document_pages, classify_page_statement
from src.facts.store import FactStore


# ---------------------------------------------------------------------------
# 1. Negative numbers in accounting parentheses & strict OCR error rejection
# ---------------------------------------------------------------------------


def test_negative_numbers_in_parentheses_and_ocr_rejection() -> None:
    p1 = parse_money_cell("(238.779.728)", unit_raw="VND")
    assert p1.status == "value"
    assert p1.value_vnd == -238_779_728

    p2 = parse_money_cell("(37.410.722)", unit_raw="Triệu VND")
    assert p2.status == "value"
    assert p2.value_vnd == -37_410_722_000_000

    p3 = parse_money_cell("-45.000.000", unit_raw="VND")
    assert p3.status == "value"
    assert p3.value_vnd == -45_000_000

    p_zero = parse_money_cell("(0)", unit_raw="VND")
    assert p_zero.status == "value"
    assert p_zero.value_vnd == 0

    assert parse_money_cell("-", unit_raw="VND").status == "empty"
    assert parse_money_cell("(-)", unit_raw="VND").status == "empty"

    # Unbalanced parenthesis or OCR garbage must NEVER be guessed/repaired
    for bad in ("(171.825.000.000łą", "1.649.003.432.66ćł", "6.881.598.771:220", "(123.456"):
        res = parse_money_cell(bad, unit_raw="VND")
        assert res.status == "error"
        assert res.value_vnd is None
        assert res.error_type == "ocr_corrupted_number"

    merged = parse_money_cell("225.938.746.851 (302.664.445.477)", unit_raw="VND")
    assert merged.status == "error"
    assert merged.value_vnd is None
    assert merged.error_type == "merged_multi_value_cell"


# ---------------------------------------------------------------------------
# 2. Unit conversions & EPS unit override
# ---------------------------------------------------------------------------


def test_unit_conversion_and_eps_override() -> None:
    assert parse_money_cell("1.250.000", unit_raw="VND").value_vnd == 1_250_000
    assert parse_money_cell("1.250", unit_raw="Nghìn VND").value_vnd == 1_250_000
    assert parse_money_cell("42.735", unit_raw="Triệu VND").value_vnd == 42_735_000_000
    assert parse_money_cell("12", unit_raw="Tỷ VND").value_vnd == 12_000_000_000

    # Decimal scaling in Triệu VND & Nghìn VND
    assert parse_money_cell("1.234,5", unit_raw="Triệu VND").value_vnd == 1_234_500_000
    assert parse_money_cell("12,345.5", unit_raw="Nghìn VND").value_vnd == 12_345_500

    # EPS stays in VND/share even when the statement header says Triệu VND
    eps = parse_money_cell("4.408", unit_raw="Triệu VND", is_eps=True)
    assert eps.status == "value"
    assert eps.value_vnd == 4_408
    assert "eps_unit_override_vnd" in eps.flags

    # Diacritic safety: "hoạt động" must NOT trigger VND unit
    assert parse_unit_from_text("BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH") is None
    assert parse_unit_from_text("Đơn vị tính: Triệu VND") == "Triệu VND"
    assert parse_unit_from_text("Đơn vị tính: Đồng") == "VND"
    assert parse_unit_from_text("Đơn vị tính: Nghìn đồng") == "Nghìn VND"


# ---------------------------------------------------------------------------
# 3. Quarter & cumulative columns + strict no-guessing header rule
# ---------------------------------------------------------------------------


def test_quarter_and_cumulative_columns_and_no_guessing() -> None:
    # 4-column quarterly + cumulative B02 table (explicit periods in headers)
    header = [
        "CHỈ TIÊU",
        "Mã số",
        "Thuyết minh",
        "Quý 3/2024",
        "Quý 3/2023",
        "Lũy kế từ đầu năm đến cuối quý 3 năm 2024",
        "Lũy kế từ đầu năm đến cuối quý 3 năm 2023",
    ]
    layout = parse_table_header(header, [], statement="B02")
    assert layout.code_col == 1
    assert len(layout.value_columns) == 4

    roles = [c.column_role for c in layout.value_columns]
    ptypes = [c.period_type for c in layout.value_columns]
    pends = [c.period_end for c in layout.value_columns]
    assert roles == ["quarter_current", "quarter_prior", "cumulative_current", "cumulative_prior"]
    assert ptypes == ["quarter", "quarter", "cumulative", "cumulative"]
    assert pends == ["2024-09-30", "2023-09-30", "2024-09-30", "2023-09-30"]
    assert all("period_unresolved_from_header" not in c.flags for c in layout.value_columns)

    # Relative header WITHOUT dates -> period_end MUST be None + flagged (NEVER guessed)
    rel_header = ["CHỈ TIÊU", "Mã số", "Thuyết minh", "Số cuối kỳ", "Số đầu năm"]
    rel_layout = parse_table_header(rel_header, [], statement="B01")
    assert len(rel_layout.value_columns) == 2
    for col in rel_layout.value_columns:
        assert col.period_end is None
        assert "period_unresolved_from_header" in col.flags
    assert [c.column_role for c in rel_layout.value_columns] == ["current", "prior"]


# ---------------------------------------------------------------------------
# 4. Heading-less continuation page inheritance & stop boundary at footnotes
# ---------------------------------------------------------------------------


def test_continuation_page_inherits_statement_and_stops_at_notes() -> None:
    pages = {
        1: "CÔNG TY CỔ PHẦN ABC\nBÁO CÁO TÀI CHÍNH HỢP NHẤT\nMỤC LỤC\n| Nội dung | Trang |\n|---|---|\n| Bảng cân đối kế toán | 2 |",
        2: (
            "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
            "| Chỉ tiêu | Mã số | 31/12/2024 | 31/12/2023 |\n"
            "|---|---|---|---|\n"
            "| A. TÀI SẢN NGẮN HẠN | 100 | 1.000.000 | 900.000 |\n"
            "| B. TÀI SẢN DÀI HẠN | 200 | 2.000.000 | 1.800.000 |\n"
            "| TỔNG CỘNG TÀI SẢN | 270 | 3.000.000 | 2.700.000 |"
        ),
        # Page 3: NO heading AND no anchor codes — pure table continuation must inherit B01
        3: (
            "| Chỉ tiêu | Mã số | 31/12/2024 | 31/12/2023 |\n"
            "|---|---|---|---|\n"
            "| Chi phí xây dựng cơ bản dở dang | 242 | 500.000 | 450.000 |\n"
            "| Tài sản cố định vô hình | 227 | 120.000 | 110.000 |"
        ),
        # Page 4: Notes section starts -> MUST stop inheritance
        4: (
            "THUYẾT MINH BÁO CÁO TÀI CHÍNH HỢP NHẤT (Mẫu số B 09 - DN/HN)\n"
            "| Tiền mặt | 111 | 50.000 | 40.000 |"
        ),
        # Page 5: Subsequent footnote mentioning Bảng cân đối kế toán -> MUST stay None
        5: (
            "5. Các khoản mục được trình bày trong Bảng cân đối kế toán hợp nhất\n"
            "| Khoản mục | 31/12/2024 | 31/12/2023 |\n"
            "|---|---|---|\n"
            "| Chi tiết khác | 10.000 | 9.000 |"
        ),
    }
    res = classify_document_pages(pages)
    assert res[1].statement is None
    assert res[2].statement == "B01"
    assert res[3].statement == "B01"
    assert res[3].method == "inherited"
    assert res[4].statement is None
    assert res[5].statement is None


# ---------------------------------------------------------------------------
# 5. OCR-corrupted statement titles & code-set / IFRS body-label priority
# ---------------------------------------------------------------------------


def test_ocr_corrupted_titles_and_code_set_priority() -> None:
    b01_ocr = classify_page_statement(
        "BẢNG CÂN ĐÓI KỂ TOÁN HỢP NHẤT\n"
        "| Mã số | Chỉ tiêu | 31/12/2024 |\n|---|---|---|\n"
        "| 100 | Tài sản ngắn hạn | 500.000 |\n"
        "| 270 | Tổng cộng tài sản | 1.500.000 |\n"
        "| 400 | Vốn chủ sở hữu | 800.000 |\n"
        "| 440 | Tổng cộng nguồn vốn | 1.500.000 |"
    )
    assert b01_ocr.statement == "B01"

    b01_ocr_title_only = classify_page_statement(
        "BẢNG CÂN ĐÓI KẾ TOÁN\n| Chỉ tiêu | 31/12/2024 |\n|---|---|\n| Tài sản | 100 |"
    )
    assert b01_ocr_title_only.statement == "B01"

    b02_ocr = classify_page_statement(
        "BÁO CÁO KẾT QUÁ HOẠT ĐỘNG KINH DOANH\n"
        "| Mã số | Chỉ tiêu | Năm 2024 |\n|---|---|---|\n"
        "| 01 | Doanh thu bán hàng | 10.000 |\n"
        "| 10 | Doanh thu thuần | 9.800 |\n"
        "| 20 | Lợi nhuận gộp | 3.000 |\n"
        "| 60 | Lợi nhuận sau thuế | 1.200 |"
    )
    assert b02_ocr.statement == "B02"

    b03_ocr = classify_page_statement(
        "BÁO CÁO LƯU CHUYỀN TIỀN TỆ HỢP NHẤT\n"
        "| Mã số | Chỉ tiêu | Năm 2024 |\n|---|---|---|\n"
        "| 01 | Lợi nhuận kế toán trước thuế | 1.500 |\n"
        "| 20 | Lưu chuyển tiền thuần từ hoạt động kinh doanh | 2.000 |\n"
        "| 34 | Tiền chi trả nợ gốc vay | (500) |"
    )
    assert b03_ocr.statement == "B03"

    # IFRS Cash Flow page with misprinted Balance Sheet heading (like real bctc-ifrs.pdf p.3)
    ifrs_cf_misprinted = classify_page_statement(
        "BÁO CÁO TÌNH HÌNH TÀI CHÍNH HỢP NHẤT (TÓM LƯỢC)\n"
        "| Chỉ tiêu | Năm 2024 | Năm 2023 |\n|---|---|---|\n"
        "| LƯU CHUYỂN TIỀN TỪ HOẠT ĐỘNG KINH DOANH | | |\n"
        "| Lợi nhuận trước thuế | 11.500 | 10.900 |\n"
        "| Lưu chuyển tiền thuần từ hoạt động kinh doanh | 9.000 | 8.500 |\n"
        "| Lưu chuyển tiền thuần sử dụng cho hoạt động đầu tư | (3.000) | (2.500) |\n"
        "| Tiền và các khoản tương đương tiền vào cuối năm | 4.000 | 3.000 |",
        standard="IFRS",
    )
    assert ifrs_cf_misprinted.statement == "IFRS_CF"


# ---------------------------------------------------------------------------
# 6. Same-label / distinct-code rows (VAS 400 vs 410 & IFRS duplicate labels)
# ---------------------------------------------------------------------------


def test_same_label_different_codes_vas_400_410_and_ifrs_sections() -> None:
    catalog = load_line_code_catalog()
    assert catalog.default_equity_code == "400"

    vas_chunks = [
        {
            "chunk_id": "synth_fpt_p8_001",
            "source_file": "SYNTH_FPT_2024.pdf",
            "company": "FPT IS",
            "standard": "VAS",
            "unit": "VND",
            "page": 8,
            "text": (
                "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
                "| Mã số | NGUỒN VỐN | Thuyết minh | Tại ngày 31/12/2024 (VND) | Tại ngày 31/12/2023 (VND) |\n"
                "|---|---|---|---|---|\n"
                "| 300 | NỢ PHẢI TRẢ | | 5.006.628.107.819 | 4.743.252.573.614 |\n"
                "| 310 | Nợ ngắn hạn | | 4.900.000.000.000 | 4.643.252.573.614 |\n"
                "| 330 | Nợ dài hạn | | 106.628.107.819 | 100.000.000.000 |\n"
                "| 400 | Vốn chủ sở hữu | | 1.874.970.663.401 | 1.649.003.432.666 |\n"
                "| 410 | Vốn chủ sở hữu | | 1.872.220.663.401 | 1.646.253.432.666 |\n"
                "| 421 | Lợi nhuận sau thuế chưa phân phối | | 400.000.000.000 | 350.000.000.000 |\n"
                "| 429 | Lợi ích cổ đông không kiểm soát | | 12.000.000.000 | 10.000.000.000 |\n"
                "| 430 | Nguồn kinh phí và quỹ khác | | 2.750.000.000 | 2.750.000.000 |\n"
                "| 440 | TỔNG NGUỒN VỐN | | 6.881.598.771.220 | 6.392.256.006.280 |"
            ),
        }
    ]
    out = extract_facts_from_chunks(vas_chunks, scan_ocr_by_file={"SYNTH_FPT_2024.pdf": False}, catalog=catalog)
    curr_by_code = {f.line_code: f for f in out.facts if f.column_role == "current"}

    # Both 400 and 410 share identical raw label "Vốn chủ sở hữu", yet remain separate distinct facts
    assert "400" in curr_by_code and "410" in curr_by_code and "430" in curr_by_code and "429" in curr_by_code
    assert curr_by_code["400"].label_norm == "von_chu_so_huu_tong"
    assert curr_by_code["410"].label_norm == "von_chu_so_huu_chi_tiet"
    assert curr_by_code["400"].value_vnd == 1_874_970_663_401
    assert curr_by_code["410"].value_vnd == 1_872_220_663_401
    assert curr_by_code["430"].value_vnd == 2_750_000_000

    # Accounting identities on 440=300+400, 300=310+330, 400=410+430 must all PASS at 0 VND
    checks = evaluate_identities(out.facts)
    assert len(checks) >= 6
    assert all(c.passed and c.diff_vnd == 0 for c in checks)

    # Duplicate IFRS labels in different balance-sheet sections map to distinct line codes
    ifrs_chunks = [
        {
            "chunk_id": "synth_ifrs_p1_001",
            "source_file": "SYNTH_IFRS.pdf",
            "company": "Vinamilk IFRS",
            "standard": "IFRS",
            "unit": "Triệu VND",
            "page": 1,
            "text": (
                "BÁO CÁO TÌNH HÌNH TÀI CHÍNH HỢP NHẤT\n"
                "| Chỉ tiêu | 31/12/2024 (Triệu VND) | 31/12/2023 (Triệu VND) |\n"
                "|---|---|---|\n"
                "| Tài sản dài hạn | | |\n"
                "| Các khoản đầu tư khác | 100 | 90 |\n"
                "| Tổng tài sản dài hạn | 100 | 90 |\n"
                "| Tài sản ngắn hạn | | |\n"
                "| Các khoản đầu tư khác | 500 | 400 |\n"
                "| Tổng tài sản ngắn hạn | 500 | 400 |\n"
                "| TỔNG TÀI SẢN | 600 | 490 |"
            ),
        }
    ]
    ifrs_out = extract_facts_from_chunks(ifrs_chunks, scan_ocr_by_file={"SYNTH_IFRS.pdf": False}, catalog=catalog)
    curr_ifrs = {f.line_code: f for f in ifrs_out.facts if f.column_role == "current"}
    assert "IFRS_BS_250" in curr_ifrs
    assert "IFRS_BS_120" in curr_ifrs
    assert curr_ifrs["IFRS_BS_250"].label_norm == "dau_tu_tai_chinh_dai_han"
    assert curr_ifrs["IFRS_BS_120"].label_norm == "dau_tu_tai_chinh_ngan_han"
    assert curr_ifrs["IFRS_BS_250"].value_vnd == 100_000_000
    assert curr_ifrs["IFRS_BS_120"].value_vnd == 500_000_000


# ---------------------------------------------------------------------------
# 7. Accounting identity violation flagging (NO delete / NO mutate) & rounding tolerance
# ---------------------------------------------------------------------------


def test_accounting_identities_flag_violations_without_mutation_and_rounding_tolerance() -> None:
    def _mk(code: str, val: int, unit: str = "VND", stmt: str = "B01", fid: int = 1) -> FactRecord:
        return FactRecord(
            fact_id=fid,
            company="TestCo",
            period_type="annual",
            period_end="2024-12-31",
            statement=stmt,
            line_code=code,
            label_raw=f"Item {code}",
            label_norm=f"item_{code}",
            value_vnd=val,
            column_role="current",
            unit_raw=unit,
            source_file="TEST.pdf",
            page=2,
            chunk_id="test_c1",
            raw_line=f"| {code} | Item | {val} |",
        )

    # VND strict 0-diff violation: 100 + 200 = 300_000, but 270 says 300_100 -> FAIL
    f100 = _mk("100", 100_000, fid=1)
    f200 = _mk("200", 200_000, fid=2)
    f270 = _mk("270", 300_100, fid=3)
    checks = evaluate_identities([f100, f200, f270])
    assert len(checks) == 1
    assert checks[0].passed is False
    assert checks[0].diff_vnd == 100
    assert checks[0].tolerance_vnd == 0
    # Value MUST NOT be altered; all involved rows MUST be flagged
    assert f270.value_vnd == 300_100
    for rec in (f100, f200, f270):
        assert "identity_violation:b01_270_eq_100_plus_200" in rec.flags

    # Triệu VND rounding tolerance (±1,000,000 VND): diff=+1,000,000 PASS; diff=+2,000,000 FAIL
    ifrs_ok = [
        _mk("IFRS_BS_100", 100_000_000, unit="Triệu VND", stmt="IFRS_BS", fid=10),
        _mk("IFRS_BS_200", 200_000_000, unit="Triệu VND", stmt="IFRS_BS", fid=11),
        _mk("IFRS_BS_270", 301_000_000, unit="Triệu VND", stmt="IFRS_BS", fid=12),
    ]
    chk_ok = evaluate_identities(ifrs_ok)
    assert len(chk_ok) == 1 and chk_ok[0].passed is True and chk_ok[0].tolerance_vnd == 1_000_000

    ifrs_bad = [
        _mk("IFRS_BS_100", 100_000_000, unit="Triệu VND", stmt="IFRS_BS", fid=20),
        _mk("IFRS_BS_200", 200_000_000, unit="Triệu VND", stmt="IFRS_BS", fid=21),
        _mk("IFRS_BS_270", 302_000_000, unit="Triệu VND", stmt="IFRS_BS", fid=22),
    ]
    chk_bad = evaluate_identities(ifrs_bad)
    assert len(chk_bad) == 1 and chk_bad[0].passed is False and chk_bad[0].diff_vnd == 2_000_000

    # B02 template sign conventions: negative expense vs positive expense both PASS
    b02_neg = [
        _mk("10", 1_000, stmt="B02", fid=30),
        _mk("11", -600, stmt="B02", fid=31),
        _mk("20", 400, stmt="B02", fid=32),
        _mk("50", 300, stmt="B02", fid=33),
        _mk("51", -60, stmt="B02", fid=34),
        _mk("52", 10, stmt="B02", fid=35),
        _mk("60", 250, stmt="B02", fid=36),
    ]
    chk_b02_neg = evaluate_identities(b02_neg)
    assert len(chk_b02_neg) == 2 and all(c.passed for c in chk_b02_neg)

    b02_pos = [
        _mk("10", 1_000, stmt="B02", fid=40),
        _mk("11", 600, stmt="B02", fid=41),
        _mk("20", 400, stmt="B02", fid=42),
        _mk("50", 300, stmt="B02", fid=43),
        _mk("51", 60, stmt="B02", fid=44),
        _mk("52", -10, stmt="B02", fid=45),
        _mk("60", 250, stmt="B02", fid=46),
    ]
    chk_b02_pos = evaluate_identities(b02_pos)
    assert len(chk_b02_pos) == 2 and all(c.passed for c in chk_b02_pos)


# ---------------------------------------------------------------------------
# 8. SQLite FactStore persistence & audit report generation in tmp_path
# ---------------------------------------------------------------------------


def test_fact_store_sqlite_and_audit_report_in_tmp_path(tmp_path: Path) -> None:
    db_file = tmp_path / "facts_test.db"
    chunks = [
        {
            "chunk_id": "t_p2_001",
            "source_file": "CLEAN_TEXT.pdf",
            "company": "CleanCo",
            "standard": "VAS",
            "unit": "VND",
            "page": 2,
            "text": (
                "BẢNG CÂN ĐỐI KẾ TOÁN\n"
                "| Chỉ tiêu | Mã số | 31/12/2024 | 31/12/2023 |\n"
                "|---|---|---|---|\n"
                "| Tài sản ngắn hạn | 100 | 100.000 | 80.000 |\n"
                "| Tài sản dài hạn | 200 | 200.000 | 170.000 |\n"
                "| Tổng cộng tài sản | 270 | 300.000 | 250.000 |"
            ),
        },
        {
            "chunk_id": "o_p2_001",
            "source_file": "SCAN_OCR.pdf",
            "company": "ScanCo",
            "standard": "VAS",
            "unit": "VND",
            "page": 2,
            "text": (
                "BẢNG CÂN ĐÓI KẾ TOÁN\n"
                "| Mã số | Chỉ tiêu | 31/12/2024 |\n"
                "|---|---|---|\n"
                "| 100 | Tài sản ngắn hạn | 100.000 |\n"
                "| 200 | Tài sản dài hạn | 200.000 |\n"
                "| 270 | Tổng cộng tài sản | 300.500 |\n"
                "| 440 | Tổng nguồn vốn | 300.50ćł |"
            ),
        },
    ]
    scan_map = {"CLEAN_TEXT.pdf": False, "SCAN_OCR.pdf": True}
    out = extract_facts_from_chunks(chunks, scan_ocr_by_file=scan_map)

    with FactStore(db_file) as store:
        store.insert_facts(out.facts)
        checks = evaluate_identities(out.facts)
        for rec in out.facts:
            if rec.fact_id is not None and rec.flags:
                store.append_flags([rec.fact_id], rec.flags)
        store.insert_identity_checks(checks)
        store.insert_parse_audits(out.parse_audits)

        # Verify required schema columns on SQLite `facts` table
        cols = {
            row["name"]
            for row in store.conn.execute("PRAGMA table_info(facts)").fetchall()
        }
        required_cols = {
            "company",
            "period_type",
            "period_end",
            "statement",
            "line_code",
            "label_raw",
            "label_norm",
            "value_vnd",
            "column_role",
            "unit_raw",
            "source_file",
            "page",
            "chunk_id",
            "raw_line",
            "flags",
        }
        assert required_cols.issubset(cols)

        # Violating fact in SCAN_OCR.pdf must still be present with unaltered value + violation flag
        scan_270 = store.query_facts(source_file="SCAN_OCR.pdf", line_code="270")
        assert len(scan_270) == 1
        assert scan_270[0].value_vnd == 300_500
        assert "identity_violation:b01_270_eq_100_plus_200" in scan_270[0].flags

    md = generate_audit_markdown(db_path=db_file, all_known_files=scan_map)
    assert "Nhóm tệp Text-Layer" in md
    assert "Nhóm tệp Scan OCR" in md
    assert "CLEAN_TEXT.pdf" in md
    assert "SCAN_OCR.pdf" in md
    assert "b01_270_eq_100_plus_200" in md
    assert "ocr_corrupted_number" in md


# ---------------------------------------------------------------------------
# 9. Read-only verification of built data/facts.db & docs/fact_store_audit.md
# ---------------------------------------------------------------------------


def test_built_facts_db_schema_and_fpt_p8_readonly() -> None:
    if not DEFAULT_FACTS_DB_PATH.exists():
        return
    uri = f"file:{DEFAULT_FACTS_DB_PATH.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT line_code, label_norm, period_end, column_role, value_vnd, flags
            FROM facts
            WHERE source_file = 'BCTC-hop-nhat-2024-1747907886.pdf'
              AND page = 8
              AND line_code IN ('400', '410', '430')
              AND column_role = 'current'
            ORDER BY line_code
            """
        ).fetchall()
        by_code = {r["line_code"]: r for r in rows}
        assert by_code["400"]["value_vnd"] == 1_874_970_663_401
        assert by_code["410"]["value_vnd"] == 1_872_220_663_401
        assert by_code["430"]["value_vnd"] == 2_750_000_000
        assert by_code["400"]["value_vnd"] == by_code["410"]["value_vnd"] + by_code["430"]["value_vnd"]
    finally:
        conn.close()

    audit_md = Path("docs/fact_store_audit.md")
    assert audit_md.exists()
    content = audit_md.read_text(encoding="utf-8")
    assert "Nhóm tệp Text-Layer" in content
    assert "Nhóm tệp Scan OCR" in content
    assert "1.874.970.663.401" in content
    assert "1.872.220.663.401" in content
