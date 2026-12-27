"""Offline unit tests for OCR numeric repair, DMN metadata hygiene, and corpus reconciliation.

Strictly obeys B2: uses ``tmp_path``, Qdrant ``:memory:``, and stub parsers/OCR/embedders;
never writes to or modifies ``data/qdrant_db/`` or ``data/ingest_manifest.json``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient

from src.ingestion.incremental_ingest import (
    PdfTextLayerInfo,
    incremental_ingest,
    inspect_pdf_text_layer,
)
from src.ingestion.ocr_postprocess import (
    find_corrupted_numeric_tokens,
    merge_split_table_rows,
    postprocess_scanned_pages,
    repair_page_numeric_ocr,
)
from src.ingestion.reconcile_corpus import reconcile_corpus


def _stub_embed(texts: Sequence[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        h = sum(ord(ch) for ch in text) % 97
        vectors.append([float((h + idx) % 11) / 10.0 for idx in range(8)])
    return vectors


def test_merge_split_table_rows_reunites_long_term_debt_without_touching_headers() -> None:
    md = "\n".join(
        [
            "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT",
            "",
            "| CHỈ TIÊU | Mã số | Thuyết minh | 31/12/2024 VND | 01/01/2024 VND |",
            "|---|---|---|---|---|",
            "| NGUỒN VỐN | | | | |",
            "| NỢ PHẢI TRẢ | 300 | | 422.864.626.488 | 470.883.723.511 |",
            "| Nợ ngắn hạn | 310 | | 252.771.458.240 | 298.590.555.263 |",
            "| Nợ dài hạn | 330 | | | |",
            "| | | | 170.093.168.248 | 172.293.168.248 |",
            "| Phải trả dài hạn khác | 337 | 5.15.2 | 6.500.000.000 | 6.500.000.000 |",
        ]
    )

    merged, count = merge_split_table_rows(md)
    assert count == 1
    assert "| Nợ dài hạn | 330 |  | 170.093.168.248 | 172.293.168.248 |" in merged
    assert "| NGUỒN VỐN | | | | |" in merged
    assert "| Nợ ngắn hạn | 310 | | 252.771.458.240 | 298.590.555.263 |" in merged


def test_repair_page_numeric_ocr_fixes_corrupted_digits_dates_and_underscores_strictly_when_unique() -> None:
    noisy_md = "\n".join(
        [
            "| CHỈ TIÊU | Mã số | Thuyết minh | 31/12/202ął VND | 01/01/2024 VND |",
            "|---|---|---|---|---|",
            "| TÀI SẢN NGẮN HẠN | 100 | | 318.266.412.49ąź | 367.532.969.509 |",
            "| Tiền | 111 | | _551.264.095 | 2.687.845.85ąźł |",
            "| Vốn đầu tư của chủ sở hữu | 411 | | 125.000.000.00 | 125.000.000.000 |",
            "| Doanh thu hoạt động tài chính | 21 | 6.3 | 4.290.422.66îŘś | 2.350.841.499 |",
            "| Tiền lãi vay đã trả | 14 | | (27.378.473.790) | (23.669.012.759łł |",
        ]
    )
    clean_ascii = [
        "31/12/2024",
        "01/01/2024",
        "318.266.412.492",
        "551.264.095",
        "2.687.845.853",
        "125.000.000.000",
        "4.290.422.666",
        "(23.669.012.759)",
    ]

    repaired, applied, unresolved = repair_page_numeric_ocr(noisy_md, clean_ascii)
    assert unresolved == 0
    assert len(applied) == 7
    assert "31/12/2024 VND" in repaired
    assert "| 318.266.412.492 |" in repaired
    assert "| 551.264.095 | 2.687.845.853 |" in repaired
    assert "| 125.000.000.000 | 125.000.000.000 |" in repaired
    assert "| 4.290.422.666 |" in repaired
    assert "| (23.669.012.759) |" in repaired
    assert find_corrupted_numeric_tokens(repaired) == []


def test_repair_page_numeric_ocr_refuses_ambiguous_or_missing_candidates() -> None:
    noisy_md = "| TÀI SẢN NGẮN HẠN | 100 | | 318.266.412.49ąź | 999.111.222.33ł |"
    # Ambiguous candidates for 318.266.412.49*, missing candidate for 999.111.222.33*
    ambiguous_ascii = ["318.266.412.492", "318.266.412.498"]

    repaired, applied, unresolved = repair_page_numeric_ocr(noisy_md, ambiguous_ascii)
    assert applied == []
    assert unresolved == 2
    assert repaired == noisy_md


def test_postprocess_scanned_pages_invokes_ascii_ocr_only_on_suspect_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scan.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%stub\n")
    called_pages: list[int] = []

    def stub_ocr(_path: Path, page_no: int) -> list[str]:
        called_pages.append(page_no)
        return ["318.266.412.492"]

    pages = [
        (1, "## Clean cover page\nDoanh thu 804.254.065.280 VND"),
        (
            2,
            "| CHỈ TIÊU | Mã số | Thuyết minh | 31/12/2024 VND | 01/01/2024 VND |\n"
            "|---|---|---|---|---|\n"
            "| TÀI SẢN NGẮN HẠN | 100 | | 318.266.412.49ąź | 367.532.969.509 |\n"
            "| Nợ dài hạn | 330 | | | |\n"
            "| | | | 170.093.168.248 | 172.293.168.248 |",
        ),
    ]

    cleaned, stats = postprocess_scanned_pages(pdf_path, pages, ocr_page_fn=stub_ocr)
    assert called_pages == [2]
    assert stats.pages_scanned == 2
    assert stats.pages_with_suspect_tokens == 1
    assert stats.merged_split_rows == 1
    assert stats.repaired_tokens == 1
    assert stats.unresolved_tokens == 0
    assert "318.266.412.492" in cleaned[1][1]
    assert "| Nợ dài hạn | 330 |  | 170.093.168.248 | 172.293.168.248 |" in cleaned[1][1]


def test_reconcile_corpus_end_to_end_and_force_file_reingest_offline(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    chunks_path = tmp_path / "processed" / "chunks.json"
    manifest_path = tmp_path / "ingest_manifest.json"
    entities_yaml = tmp_path / "entities.yaml"
    ref_path = tmp_path / "dmn_ref.json"

    entities_yaml.write_text(
        "\n".join(
            [
                "entities:",
                "  mwg:",
                '    display_name: "Công ty Cổ phần Đầu tư Thế Giới Di Động (MWG)"',
                "    aliases:",
                '      - "MWG"',
                '      - "Thế Giới Di Động"',
                "  dmn:",
                '    display_name: "Công ty Cổ phần Domenal (DMN)"',
                '    period: "Năm 2024"',
                '    standard: "VAS"',
                '    unit: "VND"',
                "    aliases:",
                '      - "DMN"',
                '      - "Domenal"',
                '      - "Công ty CP Domenal"',
            ]
        ),
        encoding="utf-8",
    )

    mwg_pdf = raw_dir / "MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf"
    dmn_pdf = raw_dir / "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf"
    mwg_pdf.write_bytes(b"%PDF-1.4\n%MWG synthetic\n")
    dmn_pdf.write_bytes(b"%PDF-1.4\n%DMN synthetic\n")

    def stub_inspector(path: Path) -> PdfTextLayerInfo:
        if path.name.startswith("DMN"):
            return PdfTextLayerInfo(page_count=2, avg_native_chars_per_page=10.0, is_weak_text_layer=True)
        return PdfTextLayerInfo(page_count=1, avg_native_chars_per_page=900.0, is_weak_text_layer=False)

    def stub_parser(path: Path) -> list[tuple[int, str]]:
        if path.name.startswith("MWG"):
            return [
                (
                    1,
                    "## CÔNG TY CỔ PHẦN ĐẦU TƯ THẾ GIỚI DI ĐỘNG\n"
                    "Báo cáo tài chính hợp nhất Quý 2 năm 2024 theo VAS (VND).\n",
                )
            ]
        # DMN with cover-letter motto + March signing date + OCR noise + split Nợ dài hạn row
        return [
            (
                1,
                "## CÔNG TY CP DOMENAL CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n"
                "Đồng Tháp, ngày 31 tháng 03 năm 2025\n"
                "BÁO CÁO TÀI CHÍNH HỢP NHẤT KIỂM TOÁN NĂM 2024\n"
                "lập phù hợp với chuẩn mực kế toán, chế độ kế toán doanh nghiệp Việt Nam.\n"
                + ("Chi tiết thuyết minh kiểm toán năm 2024. " * 40),
            ),
            (
                2,
                "## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n\n"
                "| CHỈ TIÊU | Mã số | Thuyết minh | 31/12/2024 VND | 01/01/2024 VND |\n"
                "|---|---|---|---|---|\n"
                "| TÀI SẢN NGẮN HẠN | 100 | | 318.266.412.49ąź | 367.532.969.509 |\n"
                "| TÀI SẢN DÀI HẠN | 200 | | 259.782.235.856 | 254.743.923.102 |\n"
                "| TỔNG CỘNG TÀI SẢN | 270 | | 578.048.648.348 | 622.276.892.611 |\n"
                "| NỢ PHẢI TRẢ | 300 | | 422.864.626.488 | 470.883.723.511 |\n"
                "| Nợ ngắn hạn | 310 | | 252.771.458.240 | 298.590.555.263 |\n"
                "| Nợ dài hạn | 330 | | | |\n"
                "| | | | 170.093.168.248 | 172.293.168.248 |\n"
                "| VỐN CHỦ SỞ HỮU | 400 | 5.17 | 155.184.021.860 | 151.393.169.100 |\n"
                "| TỔNG CỘNG NGUỒN VỐN | 440 | | 578.048.648.348 | 622.276.892.611 |\n"
                "| Doanh thu thuần | 10 | 6.1 | 804.254.065.280 | 718.844.770.881 |\n"
                "| Giá vốn hàng bán | 11 | 6.2 | 728.825.178.710 | 685.652.516.092 |\n"
                "| Lợi nhuận gộp | 20 | | 75.428.886.570 | 33.192.254.789 |\n"
                "| Tổng lợi nhuận kế toán trước thuế | 50 | | 4.042.589.355 | 12.235.916.386 |\n"
                "| Chi phí thuế thu nhập doanh nghiệp hiện hành | 51 | 5.13 | 251.736.59sł | 5.067.493.574 |\n"
                "| Lợi nhuận sau thuế thu nhập doanh nghiệp | 60 | | 3.790.852.760 | 7.168.422.812 |\n",
            ),
        ]

    def stub_ascii_ocr(_path: Path, page_no: int) -> list[str]:
        if page_no == 2:
            return ["318.266.412.492", "251.736.595"]
        return []

    ref_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_file": dmn_pdf.name,
                "expected_metadata": {
                    "company": "Công ty Cổ phần Domenal (DMN)",
                    "period": "Năm 2024",
                    "standard": "VAS",
                    "unit": "VND",
                    "report_period_type": "annual",
                    "report_year": 2024,
                    "report_quarter": None,
                    "required_doc_tags": ["dmn"],
                },
                "primary_statement_pages": [2],
                "line_items": [
                    {
                        "statement": "B01",
                        "page": 2,
                        "code": "100",
                        "label": "Tài sản ngắn hạn",
                        "current_period_value": 318266412492,
                        "prior_period_value": 367532969509,
                    },
                    {
                        "statement": "B01",
                        "page": 2,
                        "code": "330",
                        "label": "Nợ dài hạn",
                        "current_period_value": 170093168248,
                        "prior_period_value": 172293168248,
                    },
                    {
                        "statement": "B02",
                        "page": 2,
                        "code": "51",
                        "label": "Chi phí thuế TNDN hiện hành",
                        "current_period_value": 251736595,
                        "prior_period_value": 5067493574,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    client = QdrantClient(":memory:")
    # Initial ingest
    s1 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_yaml,
        collection_name="test_reconcile",
        embed_model="stub-model",
        parser_fn=stub_parser,
        embedder_fn=_stub_embed,
        qdrant_client=client,
        pdf_inspector_fn=stub_inspector,
        ocr_health_check_fn=lambda: (True, "stub"),
        ocr_page_fn=stub_ascii_ocr,
        min_chunks_per_page_scan=1.0,
    )
    assert len(s1.added) == 2

    # Targeted --force-file updates ONLY DMN and skips MWG
    s2 = incremental_ingest(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        entities_config_path=entities_yaml,
        collection_name="test_reconcile",
        embed_model="stub-model",
        force_files=[dmn_pdf.name],
        parser_fn=stub_parser,
        embedder_fn=_stub_embed,
        qdrant_client=client,
        pdf_inspector_fn=stub_inspector,
        ocr_health_check_fn=lambda: (True, "stub"),
        ocr_page_fn=stub_ascii_ocr,
        min_chunks_per_page_scan=1.0,
    )
    assert s2.updated == [dmn_pdf.name]
    assert s2.skipped == [mwg_pdf.name]

    # Full 4-layer reconciliation PASSES
    report_ok = reconcile_corpus(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        collection_name="test_reconcile",
        reference_path=ref_path,
        qdrant_client=client,
        pdf_page_counter=lambda p: 2 if p.name.startswith("DMN") else 1,
    )
    assert report_ok.passed is True
    assert report_ok.store_parity_ok is True
    assert report_ok.metadata_hygiene_ok is True
    assert report_ok.source_pdf_integrity_ok is True
    assert report_ok.reference_reconciliation_ok is True
    assert report_ok.accounting_identities_ok is True
    assert report_ok.primary_page_ocr_anomalies == []
    assert all(item["ok"] for item in report_ok.reference_checks)
    assert all(row["ok"] for row in report_ok.accounting_identities)

    # Introduce drift in chunks.json (corrupting a DMN number & polluting company) -> MUST FAIL
    tampered = json.loads(chunks_path.read_text(encoding="utf-8"))
    for rec in tampered:
        if rec["source_file"] == dmn_pdf.name:
            rec["text"] = rec["text"].replace("318.266.412.492", "318.266.412.499")
    chunks_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")

    report_drift = reconcile_corpus(
        raw_dir=raw_dir,
        chunks_path=chunks_path,
        manifest_path=manifest_path,
        collection_name="test_reconcile",
        reference_path=ref_path,
        qdrant_client=client,
        pdf_page_counter=lambda p: 2 if p.name.startswith("DMN") else 1,
    )
    assert report_drift.passed is False
    assert report_drift.store_parity_ok is False
    assert report_drift.reference_reconciliation_ok is False


def test_inspect_pdf_text_layer_detects_hybrid_cbtt_scanned_pdf(
    tmp_path: Path, monkeypatch: object
) -> None:
    """A hybrid PDF with 2 digital CBTT cover pages + 8 scanned pages must be classified weak."""
    import types

    pdf_path = tmp_path / "hybrid_dmn.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%stub\n")

    class _FakeTextPage:
        def __init__(self, text: str) -> None:
            self._text = text

        def get_text_bounded(self) -> str:
            return self._text

    class _FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def get_textpage(self) -> _FakeTextPage:
            return _FakeTextPage(self._text)

    class _FakePdfDoc:
        def __init__(self, _path: str) -> None:
            # 2 cover pages with 1200 chars each, 8 scanned pages with 0 chars
            # Mean = 240 chars/page >= 80, but 80% of pages are scanned!
            self._pages = [_FakePage("x" * 1200)] * 2 + [_FakePage("")] * 8

        def __len__(self) -> int:
            return len(self._pages)

        def __getitem__(self, idx: int) -> _FakePage:
            return self._pages[idx]

        def close(self) -> None:
            pass

    fake_pdfium = types.SimpleNamespace(PdfDocument=_FakePdfDoc)
    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", fake_pdfium)  # type: ignore[attr-defined]

    info = inspect_pdf_text_layer(pdf_path)
    assert info.page_count == 10
    assert info.avg_native_chars_per_page == 240.0
    assert info.is_weak_text_layer is True

