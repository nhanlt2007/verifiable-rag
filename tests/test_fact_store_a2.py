"""Offline unit tests for Phase A2 (page-level period resolution, verified scan repair, max_length)."""

from __future__ import annotations

from src.facts.extractor import extract_facts_from_chunks
from src.facts.header_parser import extract_page_period_context, parse_table_header


def test_a2a_page_period_extraction_and_ignore_signature_circular_dates() -> None:
    svc_p4 = (
        "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
        "Tại ngày 30 tháng 09 năm 2024\n"
        "(Ban hành theo Thông tư số 202/2014/TT-BTC\n"
        "Ngày 22/12/2014 của Bộ Tài chính)\n"
        "TP. HCM, ngày 30 tháng 10 năm 2024\n"
    )
    ctx = extract_page_period_context(svc_p4)
    assert ctx is not None
    assert ctx.period_end == "2024-09-30"
    assert ctx.period_type == "quarter"
    assert ctx.quarter == 3

    cum_9m = "Cho kỳ kế toán 9 tháng kết thúc ngày 30 tháng 9 năm 2024\n"
    ctx_9m = extract_page_period_context(cum_9m)
    assert ctx_9m is not None
    assert ctx_9m.period_end == "2024-09-30"
    assert ctx_9m.period_type == "cumulative"

    q3_roman = "## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH\nQuý III năm 2024\n"
    ctx_q3 = extract_page_period_context(q3_roman)
    assert ctx_q3 is not None
    assert ctx_q3.period_end == "2024-09-30"
    assert ctx_q3.period_type == "quarter"

    # Signature-only / circular-only page MUST return None (not mistake signing date for report date)
    sig_only = (
        "Lập biểu Kế toán trưởng\n"
        "[người ký] Giám đốc Ngày 24. tháng 01 năm 2025\n"
        "(Ban hành theo Thông tư số 202/2014/TT-BTC Ngày 22/12/2014 của Bộ Tài chính)\n"
    )
    assert extract_page_period_context(sig_only) is None


def test_a2a_relative_headers_resolved_from_page_and_inherited_across_pages() -> None:
    chunks = [
        {
            "chunk_id": "itc_p2",
            "source_file": "SYNTH_NO_DATE_IN_NAME.pdf",
            "company": "ITC",
            "standard": "VAS",
            "unit": "VND",
            "page": 2,
            "text": (
                "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
                "Tại ngày 30 tháng 09 năm 2024\n"
                "| Chỉ tiêu | Mã số | Thuyết minh | Số cuối kỳ | Số đầu năm |\n"
                "|---|---|---|---|---|\n"
                "| Tài sản ngắn hạn | 100 | | 1.000.000 | 800.000 |\n"
                "| Tài sản dài hạn | 200 | | 2.000.000 | 1.700.000 |\n"
                "| Tổng cộng tài sản | 270 | | 3.000.000 | 2.500.000 |"
            ),
        },
        # Continuation page: NO report date, only signing date -> must inherit 2024-09-30 from p.2
        {
            "chunk_id": "itc_p3",
            "source_file": "SYNTH_NO_DATE_IN_NAME.pdf",
            "company": "ITC",
            "standard": "VAS",
            "unit": "VND",
            "page": 3,
            "text": (
                "| Chỉ tiêu | Mã số | Thuyết minh | Số cuối kỳ | Số đầu năm |\n"
                "|---|---|---|---|---|\n"
                "| Nợ phải trả | 300 | | 1.200.000 | 1.000.000 |\n"
                "| Vốn chủ sở hữu | 400 | | 1.800.000 | 1.500.000 |\n"
                "| Tổng cộng nguồn vốn | 440 | | 3.000.000 | 2.500.000 |\n"
                "Giám đốc Ngày 24. tháng 01 năm 2025\n"
            ),
        },
    ]
    out = extract_facts_from_chunks(chunks, scan_ocr_by_file={"SYNTH_NO_DATE_IN_NAME.pdf": False})
    p3_cur = [f for f in out.facts if f.page == 3 and f.column_role == "current"]
    p3_pri = [f for f in out.facts if f.page == 3 and f.column_role == "prior"]
    assert len(p3_cur) == 3 and all(f.period_end == "2024-09-30" for f in p3_cur)
    assert len(p3_pri) == 3 and all(f.period_end == "2023-12-31" and f.period_type == "annual" for f in p3_pri)
    assert all("period_unresolved_from_header" not in f.flags for f in out.facts)


def test_a2a_quarterly_b02_relative_4_cols_and_no_filename_guessing() -> None:
    ctx = extract_page_period_context("## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH\nQuý III năm 2024\n")
    layout = parse_table_header(
        [
            "Chỉ tiêu",
            "Mã số",
            "Quý này",
            "Quý cùng kỳ năm trước",
            "Lũy kế năm nay",
            "Lũy kế cùng kỳ năm trước",
        ],
        [],
        statement="B02",
        page_period=ctx,
    )
    assert [c.column_role for c in layout.value_columns] == [
        "quarter_current",
        "quarter_prior",
        "cumulative_current",
        "cumulative_prior",
    ]
    assert [c.period_end for c in layout.value_columns] == [
        "2024-09-30",
        "2023-09-30",
        "2024-09-30",
        "2023-09-30",
    ]
    assert all("period_unresolved_from_header" not in c.flags for c in layout.value_columns)

    # STRICT NO-GUESSING: filename says Q4_2024, but page & table have NO date -> MUST stay None + flagged!
    no_date_chunks = [
        {
            "chunk_id": "nd_p2",
            "source_file": "FAKE_CO_Q4_2024_Hopnhat.pdf",
            "company": "FakeCo",
            "standard": "VAS",
            "unit": "VND",
            "page": 2,
            "text": (
                "## BẢNG CÂN ĐỐI KẾ TOÁN\n"
                "| Chỉ tiêu | Mã số | Số cuối kỳ | Số đầu năm |\n"
                "|---|---|---|---|\n"
                "| Tài sản ngắn hạn | 100 | 100.000 | 90.000 |\n"
                "| Tài sản dài hạn | 200 | 200.000 | 180.000 |\n"
                "| Tổng cộng tài sản | 270 | 300.000 | 270.000 |"
            ),
        }
    ]
    out_nd = extract_facts_from_chunks(
        no_date_chunks, scan_ocr_by_file={"FAKE_CO_Q4_2024_Hopnhat.pdf": False}
    )
    assert len(out_nd.facts) == 6
    assert all(f.period_end is None for f in out_nd.facts)
    assert all("period_unresolved_from_header" in f.flags for f in out_nd.facts)


# ---------------------------------------------------------------------------
# Phase A2b: Verified non-silent scan repairs & Gate A2 file_status policy
# ---------------------------------------------------------------------------


def test_a2b_ocr_identity_repair_accepts_digit_match_and_rejects_mismatch() -> None:
    from src.facts.repair import repair_corrupted_numbers_by_identity
    from src.facts.schema import FactRecord

    def _mk(code: str, val: int | None, raw_line: str, flags: list[str] | None = None, col: str = "prior") -> FactRecord:
        return FactRecord(
            company="FPT IS",
            period_type="annual",
            period_end="2023-12-31",
            statement="B01",
            line_code=code,
            label_raw=f"Item {code}",
            label_norm=f"item_{code}",
            value_vnd=val,
            column_role=col,
            unit_raw="VND",
            source_file="FPT.pdf",
            page=8,
            chunk_id="fpt_c1",
            raw_line=raw_line,
            flags=list(flags or []),
        )

    # Case 1: FPT IS 400 prior = 410 + 430 = 1.649.003.432.666 matches "1.649.003.432.66ćł" -> ACCEPT
    raw_400 = "| 400 | VÓN CHỦ SỞ HỮU | | 1.874.970.663.401 | 1.649.003.432.66ćł |"
    f400 = _mk("400", None, raw_400, ["ocr_corrupted_number"], col="prior")
    f410 = _mk("410", 1_646_253_432_666, "| 410 | Vốn chủ sở hữu | | 1.872.220.663.401 | 1.646.253.432.666 |", col="prior")
    f430 = _mk("430", 2_750_000_000, "| 430 | Nguồn kinh phí | | 2.750.000.000 | 2.750.000.000 |", col="prior")

    # Case 2: Readable digit mismatch ("6.881.598.771:220" vs forced 6.881.598.773.220) -> MUST REJECT
    raw_440 = "| 440 | TỔNG NGUỒN VÓN | | 6.881.598.771:220 | 6.392.256.006.280 |"
    f300_cur = _mk("300", 5_006_628_109_819, "| 300 | Nợ phải trả | | 5.006.628.109.819 | 4.743.252.573.614 |", col="current")
    f400_cur = _mk("400", 1_874_970_663_401, raw_400, col="current")
    f440_cur = _mk("440", None, raw_440, ["ocr_corrupted_number"], col="current")

    repairs = repair_corrupted_numbers_by_identity([f400, f410, f430, f300_cur, f400_cur, f440_cur])
    assert len(repairs) == 1
    assert f400.value_vnd == 1_649_003_432_666
    assert "repaired_by_identity" in f400.flags
    assert f400.raw_line == raw_400  # NEVER mutate raw_line

    # Mismatched digit row MUST stay NULL and keep ocr_corrupted_number
    assert f440_cur.value_vnd is None
    assert "ocr_corrupted_number" in f440_cur.flags
    assert "repaired_by_identity" not in f440_cur.flags


def test_a2b_merged_row_split_only_when_counts_match_and_identity_passes() -> None:
    from src.facts.extractor import load_line_code_catalog
    from src.facts.repair import repair_merged_rows_by_identity
    from src.facts.schema import FactRecord, ParseLineAudit

    cat = load_line_code_catalog()
    existing = [
        FactRecord(
            company="TestCo",
            period_type="annual",
            period_end="2024-12-31",
            statement="B01",
            line_code="270",
            label_raw="Tổng tài sản",
            label_norm="tong_cong_tai_san",
            value_vnd=300_000,
            column_role="current",
            unit_raw="VND",
            source_file="MERGE.pdf",
            page=2,
            chunk_id="m_c1",
            raw_line="| 270 | Tổng tài sản | 300.000 |",
        )
    ]
    # Valid split: 100 + 200 == 300_000 -> PASS -> accepted with repaired_by_identity
    aud_ok = ParseLineAudit(
        source_file="MERGE.pdf",
        is_scan_ocr=True,
        page=2,
        statement="B01",
        chunk_id="m_c1",
        raw_line="| 100 200 | Tài sản ngắn hạn dài hạn | 100.000 200.000 |",
        status="parse_error",
        error_type="merged_multi_code_row",
    )
    # Invalid split: 300 + 400 != 270 (100_000 + 150_000 = 250_000 != 300_000) -> MUST REJECT
    aud_bad = ParseLineAudit(
        source_file="MERGE.pdf",
        is_scan_ocr=True,
        page=2,
        statement="B01",
        chunk_id="m_c2",
        raw_line="| 300 400 | Nợ VCSH | 100.000 150.000 |",
        status="parse_error",
        error_type="merged_multi_code_row",
    )
    facts = list(existing)
    n_rep = repair_merged_rows_by_identity(facts, [aud_ok, aud_bad], cat)
    assert n_rep == 1
    assert aud_ok.status == "flagged" and aud_ok.error_type is None
    assert aud_bad.status == "parse_error" and aud_bad.error_type == "merged_multi_code_row"
    repaired_codes = {f.line_code for f in facts if "repaired_by_identity" in f.flags}
    assert repaired_codes == {"100", "200"}


def test_a2_gate_file_status_policy_and_built_db_invariants() -> None:
    import sqlite3

    from src.facts.schema import DEFAULT_FACTS_DB_PATH
    from src.facts.store import FactStore

    if not DEFAULT_FACTS_DB_PATH.exists():
        return

    with FactStore(DEFAULT_FACTS_DB_PATH, read_only=True) as store:
        statuses = {s.source_file: s for s in store.query_file_statuses()}
        # Gate A2(a): all text-layer files with BCTC tables >= 95% parse AND >= 95% period_end
        for sf in (
            "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf",
            "SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf",
            "bctc-ifrs.pdf",
        ):
            assert statuses[sf].parse_rate >= 0.95
            assert statuses[sf].period_end_rate >= 0.95
            assert statuses[sf].fact_store_enabled is True

        # Gate A2(c): DMN >= 90% & identities PASS -> True; scan files < 90% -> False (RAG fallback)
        assert statuses["DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"].fact_store_enabled is True
        assert statuses["BCTC-hop-nhat-2024-1747907886.pdf"].fact_store_enabled is False
        assert statuses["MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf"].fact_store_enabled is False
        assert statuses["MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf"].fact_store_enabled is False

        # Gate A2(b): overall identities >= 95% PASS
        checks = store.query_identity_checks()
        pass_rate = sum(1 for c in checks if c.passed) / len(checks)
        assert pass_rate >= 0.95

        # Gate A2(d): every fact from repaired chunk_id or with repaired value MUST carry repaired_by_identity
        facts = store.query_facts()
        for f in facts:
            if "_repair_" in f.chunk_id and f.value_vnd is not None:
                assert "repaired_by_identity" in f.flags

    # Also verify read-only mode didn't fail sqlite URI open
    conn = sqlite3.connect(f"file:{DEFAULT_FACTS_DB_PATH.resolve()}?mode=ro", uri=True)
    conn.close()

