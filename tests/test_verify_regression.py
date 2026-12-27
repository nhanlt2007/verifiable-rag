"""Regression test suite for ``verify_numbers()`` metric-binding & time-stopword handling.

Ensures:
- All 10 synthetic misattributed-metric answers (exact number from the source chunk,
  but bound to the wrong financial line item) are strictly rejected (``ok is False``
  and ``misattributed_numbers`` non-empty).
- The ``H16`` answer phrasing containing time stopwords (``thời điểm``, ``đầu``, ``cuối``,
  ``kỳ``, ``năm``) alongside valid exact + derived figures is accepted (``ok is True``).
"""

from __future__ import annotations

import pytest

from src.generation.answer_generator import verify_numbers

_BALANCE_SHEET_CHUNK = """
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 4.920.733.173.313 | 3.968.497.327.853 |
| 140 | Hàng tồn kho | 5.634.710 | 6.128.082 |
| 270 | Tổng cộng tài sản | 8.320.643.702.847 | 7.173.863.183.972 |
| 310 | Nợ ngắn hạn | 4.916.798.550.819 | 4.690.254.337.057 |
| 330 | Nợ dài hạn | 89.829.559.000 | 52.998.236.557 |
| 400 | Vốn chủ sở hữu | 1.872.220.663.401 | 1.695.012.441.200 |
""".strip()

_INCOME_STATEMENT_CHUNK = """
| Mã số | Chỉ tiêu | Năm 2024 | Năm 2023 |
| --- | --- | --- | --- |
| 10 | Doanh thu thuần về bán hàng và cung cấp dịch vụ | 7.501.622.007.883 | 6.725.005.588.094 |
| 11 | Giá vốn hàng bán và dịch vụ cung cấp | 5.982.237.494.606 | 5.338.225.350.633 |
| 20 | Lợi nhuận gộp về bán hàng và cung cấp dịch vụ | 1.519.384.513.277 | 1.386.780.237.461 |
| 25 | Chi phí bán hàng | 642.522.491.147 | 677.371.718.508 |
| 30 | Lợi nhuận thuần từ hoạt động kinh doanh | 435.120.880.112 | 390.441.220.000 |
| 50 | Tổng lợi nhuận kế toán trước thuế | 438.912.345.678 | 395.100.200.300 |
| 60 | Lợi nhuận sau thuế thu nhập doanh nghiệp | 344.564.590.159 | 312.880.110.220 |
""".strip()

_SAVICO_H16_CHUNK = """
## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT
Tại ngày 30 tháng 09 năm 2024
Đơn vị tính: VND
| TÀI SẢN | Mã số | Thuyết minh | Số cuối kỳ | Số đầu năm |
| --- | --- | --- | --- | --- |
| A. TÀI SẢN NGẮN HẠN | 100 | | 4.920.733.173.313 | 3.968.497.327.853 |
""".strip()


@pytest.mark.parametrize(
    ("case_name", "answer", "source_chunk"),
    [
        (
            "short_term_debt_as_long_term_debt",
            "Tại ngày 31/12/2024, nợ dài hạn đạt 4.916.798.550.819 VND [bctc.pdf | bctc_chunk_0001].",
            _BALANCE_SHEET_CHUNK,
        ),
        (
            "long_term_debt_as_short_term_debt",
            "Tại ngày 31/12/2024, nợ ngắn hạn đạt 89.829.559.000 VND [bctc.pdf | bctc_chunk_0001].",
            _BALANCE_SHEET_CHUNK,
        ),
        (
            "revenue_as_cogs",
            "Năm 2024, giá vốn hàng bán và dịch vụ cung cấp là 7.501.622.007.883 VND [bctc.pdf | bctc_chunk_0002].",
            _INCOME_STATEMENT_CHUNK,
        ),
        (
            "cogs_as_revenue",
            "Năm 2024, doanh thu thuần về bán hàng và cung cấp dịch vụ là 5.982.237.494.606 VND [bctc.pdf | bctc_chunk_0002].",
            _INCOME_STATEMENT_CHUNK,
        ),
        (
            "equity_as_total_assets",
            "Tại ngày 31/12/2024, tổng cộng tài sản là 1.872.220.663.401 VND [bctc.pdf | bctc_chunk_0001].",
            _BALANCE_SHEET_CHUNK,
        ),
        (
            "total_assets_as_equity",
            "Tại ngày 31/12/2024, vốn chủ sở hữu đạt 8.320.643.702.847 VND [bctc.pdf | bctc_chunk_0001].",
            _BALANCE_SHEET_CHUNK,
        ),
        (
            "pbt_as_pat",
            "Năm 2024, lợi nhuận sau thuế thu nhập doanh nghiệp đạt 438.912.345.678 VND [bctc.pdf | bctc_chunk_0002].",
            _INCOME_STATEMENT_CHUNK,
        ),
        (
            "pat_as_pbt",
            "Năm 2024, lợi nhuận trước thuế đạt 344.564.590.159 VND [bctc.pdf | bctc_chunk_0002].",
            _INCOME_STATEMENT_CHUNK,
        ),
        (
            "gross_profit_as_net_profit",
            "Năm 2024, lợi nhuận thuần từ hoạt động kinh doanh đạt 1.519.384.513.277 VND [bctc.pdf | bctc_chunk_0002].",
            _INCOME_STATEMENT_CHUNK,
        ),
        (
            "selling_expense_as_inventory",
            "Tại ngày 31/12/2024, hàng tồn kho đạt 642.522.491.147 VND [bctc.pdf | bctc_chunk_0002].",
            _INCOME_STATEMENT_CHUNK,
        ),
    ],
)
def test_misattributed_metrics_are_rejected(
    case_name: str,
    answer: str,
    source_chunk: str,
) -> None:
    """Every swapped/misattributed financial figure must be caught by verify_numbers()."""
    result = verify_numbers(answer, [source_chunk])
    assert result.ok is False, f"[{case_name}] Expected rejection but got ok=True: {result}"
    assert result.misattributed_numbers, (
        f"[{case_name}] Expected non-empty misattributed_numbers, got: {result}"
    )


def test_h16_with_time_stopwords_is_accepted() -> None:
    """H16 answer mentioning 'thời điểm', 'đầu năm', 'cuối kỳ' must pass verify_numbers()."""
    h16_answer = (
        "Tài sản ngắn hạn của Savico tại thời điểm ngày 30/09/2024 (số cuối kỳ) là "
        "4.920.733.173.313 VND, tăng 952.235.845.460 VND so với thời điểm đầu năm "
        "3.968.497.327.853 VND [SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf | "
        "SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0007]."
    )
    result = verify_numbers(h16_answer, [_SAVICO_H16_CHUNK])
    assert result.ok is True, f"Expected H16 to pass, got: {result}"
    assert result.misattributed_numbers == []
    assert result.unverified_numbers == []
    assert "4.920.733.173.313" in result.exact_numbers
    assert "3.968.497.327.853" in result.exact_numbers
    assert any("952.235.845.460" in d for d in result.derived_numbers)


_EXTENDED_BALANCE_SHEET_CHUNK = """
| Mã số | Chỉ tiêu | 31/12/2024 | 31/12/2023 |
| --- | --- | --- | --- |
| 100 | Tài sản ngắn hạn | 4.920.733.173.313 | 3.968.497.327.853 |
| 200 | Tài sản dài hạn | 3.399.910.529.534 | 3.205.365.856.119 |
| 270 | Tổng cộng tài sản | 8.320.643.702.847 | 7.173.863.183.972 |
| 300 | Nợ phải trả | 5.006.628.109.819 | 4.743.252.573.614 |
| 310 | Nợ ngắn hạn | 4.916.798.550.819 | 4.690.254.337.057 |
| 330 | Nợ dài hạn | 89.829.559.000 | 52.998.236.557 |
| 400 | Vốn chủ sở hữu | 1.872.220.663.401 | 1.695.012.441.200 |
""".strip()

_EXTENDED_INCOME_STATEMENT_CHUNK = """
| Mã số | Chỉ tiêu | Năm 2024 | Năm 2023 |
| --- | --- | --- | --- |
| 10 | Doanh thu thuần về bán hàng và cung cấp dịch vụ | 7.501.622.007.883 | 6.725.005.588.094 |
| 11 | Giá vốn hàng bán và dịch vụ cung cấp | 5.982.237.494.606 | 5.338.225.350.633 |
| 20 | Lợi nhuận gộp về bán hàng và cung cấp dịch vụ | 1.519.384.513.277 | 1.386.780.237.461 |
| 21 | Doanh thu hoạt động tài chính | 215.400.123.456 | 198.220.111.000 |
| 25 | Chi phí bán hàng | 642.522.491.147 | 677.371.718.508 |
| 26 | Chi phí quản lý doanh nghiệp | 868.456.238.101 | 712.110.220.000 |
| 50 | Tổng lợi nhuận kế toán trước thuế | 438.912.345.678 | 395.100.200.300 |
| 60 | Lợi nhuận sau thuế thu nhập doanh nghiệp | 344.564.590.159 | 312.880.110.220 |
| 61 | Lợi nhuận sau thuế của công ty mẹ | 310.220.111.999 | 280.111.000.555 |
""".strip()


@pytest.mark.parametrize(
    ("case_name", "query", "answer", "source_chunk"),
    [
        (
            "short_term_debt_as_long_term_debt_with_query",
            "Nợ dài hạn của FPT IS tại ngày 31/12/2024 là bao nhiêu?",
            "Tại ngày 31/12/2024, nợ dài hạn đạt 4.916.798.550.819 VND [bctc.pdf | bctc_chunk_0001].",
            _EXTENDED_BALANCE_SHEET_CHUNK,
        ),
        (
            "long_term_debt_as_short_term_debt_with_query",
            "Nợ ngắn hạn của FPT IS tại ngày 31/12/2024 là bao nhiêu?",
            "Tại ngày 31/12/2024, nợ ngắn hạn đạt 89.829.559.000 VND [bctc.pdf | bctc_chunk_0001].",
            _EXTENDED_BALANCE_SHEET_CHUNK,
        ),
        (
            "revenue_as_cogs_with_query",
            "Giá vốn hàng bán và dịch vụ cung cấp năm 2024 là bao nhiêu?",
            "Năm 2024, giá vốn hàng bán là 7.501.622.007.883 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "cogs_as_revenue_with_query",
            "Doanh thu thuần về bán hàng và cung cấp dịch vụ năm 2024 là bao nhiêu?",
            "Năm 2024, doanh thu thuần đạt 5.982.237.494.606 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "pbt_as_pat_with_query",
            "Lợi nhuận sau thuế thu nhập doanh nghiệp năm 2024 là bao nhiêu?",
            "Năm 2024, lợi nhuận sau thuế là 438.912.345.678 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "pat_as_pbt_with_query",
            "Lợi nhuận trước thuế năm 2024 là bao nhiêu?",
            "Năm 2024, lợi nhuận trước thuế là 344.564.590.159 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "total_liabilities_as_short_term_debt_with_query",
            "Nợ ngắn hạn tại ngày 31/12/2024 là bao nhiêu?",
            "Kết quả tại ngày 31/12/2024 là 5.006.628.109.819 VND [bctc.pdf | bctc_chunk_0001].",
            _EXTENDED_BALANCE_SHEET_CHUNK,
        ),
        (
            "short_term_debt_as_total_liabilities_with_query",
            "Tổng nợ phải trả tại ngày 31/12/2024 là bao nhiêu?",
            "Kết quả tại ngày 31/12/2024 là 4.916.798.550.819 VND [bctc.pdf | bctc_chunk_0001].",
            _EXTENDED_BALANCE_SHEET_CHUNK,
        ),
        (
            "total_assets_as_current_assets_with_query",
            "Tài sản ngắn hạn tại ngày 31/12/2024 là bao nhiêu?",
            "Kết quả tại ngày 31/12/2024 là 8.320.643.702.847 VND [bctc.pdf | bctc_chunk_0001].",
            _EXTENDED_BALANCE_SHEET_CHUNK,
        ),
        (
            "current_assets_as_total_assets_with_query",
            "Tổng cộng tài sản tại ngày 31/12/2024 là bao nhiêu?",
            "Kết quả tại ngày 31/12/2024 là 4.920.733.173.313 VND [bctc.pdf | bctc_chunk_0001].",
            _EXTENDED_BALANCE_SHEET_CHUNK,
        ),
        (
            "admin_expense_as_selling_expense_with_query",
            "Chi phí bán hàng năm 2024 là bao nhiêu?",
            "Kết quả năm 2024 là 868.456.238.101 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "financial_revenue_as_net_revenue_with_query",
            "Doanh thu thuần về bán hàng năm 2024 là bao nhiêu?",
            "Kết quả năm 2024 là 215.400.123.456 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "gross_profit_as_pat_with_query",
            "Lợi nhuận sau thuế năm 2024 là bao nhiêu?",
            "Kết quả năm 2024 là 1.519.384.513.277 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
        (
            "parent_pat_as_total_pat_with_query",
            "Lợi nhuận sau thuế thu nhập doanh nghiệp năm 2024 là bao nhiêu?",
            "Kết quả năm 2024 là 310.220.111.999 VND [bctc.pdf | bctc_chunk_0002].",
            _EXTENDED_INCOME_STATEMENT_CHUNK,
        ),
    ],
)
def test_right_number_wrong_row_blocked_even_with_query_fallback(
    case_name: str,
    query: str,
    answer: str,
    source_chunk: str,
) -> None:
    """Gate 1.5(b): >=10 'right number, wrong row' cases must stay strictly blocked even with query fallback."""
    result = verify_numbers(answer, [source_chunk], query=query)
    assert result.ok is False, f"[{case_name}] Expected rejection but got ok=True: {result}"
    assert result.misattributed_numbers, (
        f"[{case_name}] Expected non-empty misattributed_numbers, got: {result}"
    )


def test_query_fallback_blocks_wrong_period_column_and_unidentifiable_rows() -> None:
    """Right row + wrong period column OR prose without table row must stay rejected."""
    # 1. Right row ("Nợ dài hạn") but wrong year column (31/12/2023 instead of 31/12/2024)
    wrong_year_res = verify_numbers(
        "Kết quả ghi nhận là 52.998.236.557 VND [bctc.pdf | bctc_chunk_0001].",
        [_EXTENDED_BALANCE_SHEET_CHUNK],
        query="Nợ dài hạn tại ngày 31/12/2024 là bao nhiêu?",
    )
    assert wrong_year_res.ok is False
    assert wrong_year_res.misattributed_numbers

    # 2. Right row ("Tài sản ngắn hạn") but opening column ("Số đầu năm") for closing-date question
    wrong_opening_res = verify_numbers(
        "Kết quả ghi nhận là 3.968.497.327.853 VND [svc.pdf | svc_chunk_0007].",
        [_SAVICO_H16_CHUNK],
        query="Tài sản ngắn hạn của Savico tại ngày 30/09/2024 là bao nhiêu?",
    )
    assert wrong_opening_res.ok is False
    assert wrong_opening_res.misattributed_numbers

    # 3. Unidentifiable non-table prose chunk -> fallback must NOT rescue
    prose_chunk = "Thuyết minh bổ sung: giá trị vốn chủ sở hữu là 1.872.220.663.401 VND."
    prose_res = verify_numbers(
        "Con số tính được là 1.872.220.663.401 VND [bctc.pdf | bctc_chunk_0099].",
        [prose_chunk],
        query="Vốn chủ sở hữu tại ngày 31/12/2024 là bao nhiêu?",
    )
    assert prose_res.ok is False
    assert prose_res.misattributed_numbers


def test_query_row_fallback_rescues_valid_llm_phrasing_and_light_ocr() -> None:
    """Valid C02, H09, H19 phrasings and light-OCR table rows are rescued cleanly."""
    ifrs_equity_chunk = (
        "| | 31/12/2024 Triệu VND | 31/12/2023 Triệu VND |\n"
        "|---|---|---|\n"
        "| Vốn chủ sở hữu | 37.165.930 | 35.783.726 |"
    )
    c02_res = verify_numbers(
        "Vốn chủ sở hữu năm 2024 tăng 1.382.204 triệu VND, tính bằng 37.165.930 trừ đi 35.783.726 triệu VND "
        "[bctc-ifrs.pdf | bctc-ifrs_chunk_0007].",
        [ifrs_equity_chunk],
        query="Vốn chủ sở hữu của Vinamilk theo IFRS tăng bao nhiêu trong năm 2024?",
    )
    assert c02_res.ok is True, f"C02 phrasing should pass: {c02_res}"

    ifrs_receivable_chunk = (
        "| | 31/12/2024 Triệu VND | 31/12/2023 Triệu VND |\n"
        "|---|---|---|\n"
        "| Phải thu khách hàng và phải thu khác | 6.380.777 | 5.900.111 |\n"
        "| Phải thu khách hàng và phải thu khác | 368.084 | 312.500 |"
    )
    h09_res = verify_numbers(
        "Tại ngày 31/12/2024, phải thu khách hàng và phải thu khác gồm tài sản ngắn hạn là 6.380.777 triệu VND "
        "và tài sản dài hạn: 368.084 triệu VND [bctc-ifrs.pdf | bctc-ifrs_chunk_0006].",
        [ifrs_receivable_chunk],
        query="Phải thu khách hàng và phải thu khác của Vinamilk tại ngày 31/12/2024 là bao nhiêu?",
    )
    assert h09_res.ok is True, f"H09 phrasing should pass: {h09_res}"

    mwg_h19_chunk = (
        "| Mã | CHỈ TIÊU | Thuyết minh | Cho kỳ kế toán ba tháng kết thúc ngày 31 tháng 3 năm 2024 | "
        "Cho kỳ kế toán ba tháng kết thúc ngày 31 tháng 3 năm 2023 |\n"
        "|---|---|---|---|---|\n"
        "| 20 | Lợi nhuon gộp về bán hàng và cung cấp dịch vụ | | 6.712.616.110.899 | 5.214.499.851.787 |"
    )
    h19_res = verify_numbers(
        "Lợi nhuận gộp quý 1 năm 2024 đạt 6.712.616.110.899 VND, còn cho kỳ kế toán quý 1 năm 2023 là "
        "5.214.499.851.787 VND, tăng 1.498.116.259.112 VND [mwg.pdf | mwg_chunk_0045].",
        [mwg_h19_chunk],
        query="Loi nhuan gop cua The Gioi Di Dong quy 1 nam 2024 tang bao nhieu so voi quy 1 nam 2023?",
    )
    assert h19_res.ok is True, f"H19 phrasing + unaccented query + light OCR row should pass: {h19_res}"


# ---------------------------------------------------------------------------
# Release-gate Item 2 regressions for past severe verification vulnerabilities
# ---------------------------------------------------------------------------

_DMN_B01_B02_REGRESSION_CHUNK = """
## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT
Thông tư 200/2014/TT-BTC (VAS)
Đơn vị tính: VND
| CHỈ TIÊU | Mã số | Thuyết minh | 31/12/2024 VND | 01/01/2024 VND |
| --- | --- | --- | --- | --- |
| TÀI SẢN NGẮN HẠN | 100 | | 318.266.412.492 | 367.532.969.509 |
| Nợ ngắn hạn | 310 | | 252.771.458.240 | 298.590.555.263 |
| Nợ dài hạn | 330 | | 170.093.168.248 | 172.293.168.248 |
| TỔNG CỘNG TÀI SẢN | 270 | | 578.048.648.348 | 622.276.892.611 |
| TỔNG CỘNG NGUỒN VỐN | 440 | | 578.048.648.348 | 622.276.892.611 |
""".strip()

_DMN_B02_REGRESSION_CHUNK = """
## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT
Mẫu số B 02 - DN (VAS)
Đơn vị tính: VND
| CHỈ TIÊU | Mã số | Thuyết minh | Năm 2024 VND | Năm 2023 VND |
| --- | --- | --- | --- | --- |
| Doanh thu thuần | 10 | 6.1 | 804.254.065.280 | 718.844.770.881 |
| Giá vốn hàng bán | 11 | 6.2 | 728.825.178.710 | 685.652.516.092 |
| Lợi nhuận khác | 40 | | (238.779.728) | (484.813.754) |
| Tổng lợi nhuận kế toán trước thuế | 50 | | 4.042.589.355 | 12.235.916.386 |
| Lợi nhuận sau thuế thu nhập doanh nghiệp | 60 | | 3.790.852.760 | 7.168.422.812 |
""".strip()


def test_regression_empty_claim_concepts_cannot_bypass_metric_check() -> None:
    """Previously, stopwords-only prose ('Giá trị là X') skipped metric binding completely."""
    res = verify_numbers(
        "Giá trị tại ngày 31/12/2024 là 578.048.648.348 VND [DMN_Hopnhat.pdf | DMN_chunk_0031].",
        [_DMN_B01_B02_REGRESSION_CHUNK],
        query="Nợ ngắn hạn của DMN tại ngày 31/12/2024 là bao nhiêu?",
    )
    assert res.ok is False
    assert res.misattributed_numbers


def test_regression_same_year_opening_01_01_blocked_for_31_12_even_when_row_matches() -> None:
    """Previously, 01/01/2024 shared year 2024 with 31/12/2024 and row match bypassed period checks."""
    res = verify_numbers(
        "Tại ngày 31/12/2024, tài sản ngắn hạn là 367.532.969.509 VND [DMN_Hopnhat.pdf | DMN_chunk_0021].",
        [_DMN_B01_B02_REGRESSION_CHUNK],
        query="Tài sản ngắn hạn của DMN tại ngày 31/12/2024 là bao nhiêu?",
    )
    assert res.ok is False
    assert any("kỳ báo cáo" in msg for msg in res.misattributed_numbers)


def test_regression_right_row_wrong_year_column_blocked_directly() -> None:
    """Right row ('Doanh thu thuần') with wrong year column (Năm 2023 for 2024) must be blocked."""
    res = verify_numbers(
        "Năm 2024, doanh thu thuần của DMN đạt 718.844.770.881 VND [DMN_Hopnhat.pdf | DMN_chunk_0043].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Doanh thu thuần của DMN năm 2024 là bao nhiêu?",
    )
    assert res.ok is False
    assert any("kỳ báo cáo" in msg for msg in res.misattributed_numbers)


def test_regression_negative_parentheses_sign_flip_blocked_and_valid_forms_accepted() -> None:
    """Negative accounting parentheses (238.779.728) cannot be stripped to positive."""
    bad_pos = verify_numbers(
        "Năm 2024, lợi nhuận khác của DMN đạt 238.779.728 VND [DMN_Hopnhat.pdf | DMN_chunk_0045].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Lợi nhuận khác của DMN năm 2024 là bao nhiêu?",
    )
    assert bad_pos.ok is False
    assert any("dấu" in msg for msg in bad_pos.misattributed_numbers)

    bad_flip_pos_to_neg = verify_numbers(
        "Năm 2024, tổng lợi nhuận kế toán trước thuế là -4.042.589.355 VND [DMN_Hopnhat.pdf | DMN_chunk_0045].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Tổng lợi nhuận kế toán trước thuế của DMN năm 2024 là bao nhiêu?",
    )
    assert bad_flip_pos_to_neg.ok is False

    good_minus = verify_numbers(
        "Năm 2024, lợi nhuận khác của DMN là -238.779.728 VND [DMN_Hopnhat.pdf | DMN_chunk_0045].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Lợi nhuận khác của DMN năm 2024 là bao nhiêu?",
    )
    good_loss = verify_numbers(
        "Năm 2024, lợi nhuận khác của DMN lỗ 238.779.728 VND [DMN_Hopnhat.pdf | DMN_chunk_0045].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Lợi nhuận khác của DMN năm 2024 là bao nhiêu?",
    )
    assert good_minus.ok is True
    assert good_loss.ok is True


def test_regression_unit_mismatch_and_rounding_precision_enforced() -> None:
    """Mislabeled currency unit or sloppy rounding beyond displayed decimal places is rejected."""
    unit_inflated = verify_numbers(
        "Năm 2024, doanh thu thuần của DMN là 804.254.065.280 triệu VND [DMN_Hopnhat.pdf | DMN_chunk_0043].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Doanh thu thuần của DMN năm 2024 là bao nhiêu?",
    )
    assert unit_inflated.ok is False
    assert any("đơn vị" in msg for msg in unit_inflated.misattributed_numbers)

    sloppy_round = verify_numbers(
        "Năm 2024, doanh thu thuần của DMN đạt 804,60 tỷ VND [DMN_Hopnhat.pdf | DMN_chunk_0043].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Doanh thu thuần của DMN năm 2024 là bao nhiêu?",
    )
    assert sloppy_round.ok is False
    assert sloppy_round.unverified_numbers

    tight_round = verify_numbers(
        "Năm 2024, doanh thu thuần của DMN đạt 804,25 tỷ VND [DMN_Hopnhat.pdf | DMN_chunk_0043].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Doanh thu thuần của DMN năm 2024 là bao nhiêu?",
    )
    assert tight_round.ok is True
    assert any("804,25" in d for d in tight_round.derived_numbers)


def test_regression_consolidated_vs_separate_and_vas_vs_ifrs_blocked() -> None:
    """Separate-statement request on consolidated source and IFRS request on VAS source must fail."""
    sep_on_consol = verify_numbers(
        "Tại ngày 31/12/2024, tổng cộng tài sản là 578.048.648.348 VND [DMN_Hopnhat.pdf | DMN_chunk_0031].",
        [_DMN_B01_B02_REGRESSION_CHUNK],
        query="Tổng cộng tài sản trên báo cáo tài chính riêng lẻ của DMN tại 31/12/2024 là bao nhiêu?",
    )
    assert sep_on_consol.ok is False
    assert any("riêng lẻ" in msg for msg in sep_on_consol.misattributed_numbers)

    ifrs_on_vas = verify_numbers(
        "Năm 2024, doanh thu thuần của DMN là 804.254.065.280 VND [DMN_Hopnhat.pdf | DMN_chunk_0043].",
        [_DMN_B02_REGRESSION_CHUNK],
        query="Doanh thu thuần của DMN năm 2024 theo chuẩn mực IFRS là bao nhiêu?",
    )
    assert ifrs_on_vas.ok is False
    assert any("IFRS" in msg for msg in ifrs_on_vas.misattributed_numbers)


def test_regression_shared_number_cross_axis_requires_joint_row_and_column_match() -> None:
    """Shared number 400B in (Doanh thu, 2023) & (Giá vốn, 2024) must fail for (Doanh thu, 2024)."""
    shared_chunk = (
        "## BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT\n"
        "Đơn vị tính: VND\n"
        "| CHỈ TIÊU | Mã số | Năm 2024 VND | Năm 2023 VND |\n"
        "| --- | --- | --- | --- |\n"
        "| Doanh thu bán hàng | 01 | 500.000.000.000 | 400.000.000.000 |\n"
        "| Giá vốn hàng bán | 11 | 400.000.000.000 | 320.000.000.000 |"
    )
    res = verify_numbers(
        "Năm 2024, doanh thu bán hàng đạt 400.000.000.000 VND [bctc.pdf | bctc_chunk_0001].",
        [shared_chunk],
        query="Doanh thu bán hàng năm 2024 là bao nhiêu?",
    )
    assert res.ok is False
    assert res.misattributed_numbers


def test_regression_markdown_table_answer_enforces_header_period_and_unit() -> None:
    """Table-formatted answer with wrong 01/01/2024 figure under 31/12/2024 header must be rejected."""
    table_ans = (
        "| Chỉ tiêu | 31/12/2024 VND |\n"
        "| --- | --- |\n"
        "| Tài sản ngắn hạn | 367.532.969.509 |\n"
        "[DMN_Hopnhat.pdf | DMN_chunk_0021]"
    )
    res = verify_numbers(
        table_ans,
        [_DMN_B01_B02_REGRESSION_CHUNK],
        query="Tài sản ngắn hạn của DMN tại ngày 31/12/2024 là bao nhiêu?",
    )
    assert res.ok is False
    assert res.misattributed_numbers


