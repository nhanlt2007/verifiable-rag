"""Batch PDF ingestion pipeline using Docling with structure-aware chunking.

Reads all PDF files in ``data/raw/``, extracts structured Markdown preserving
tables and headings via Docling, splits content into overlapping chunks
(~1200 characters with 150-character overlap), attaches metadata
(``chunk_id``, ``source_file``, ``char_count``), and writes JSON output to
``data/processed/chunks.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUTPUT_PATH = Path("data/processed/chunks.json")
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150
PARSER_VERSION = "1.0"

logger = logging.getLogger("verifiable_rag.ingestion")

_HEADING_RE = re.compile(r"^#{1,6}\s+")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_FINANCIAL_NUM_RE = re.compile(r"\b\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?\b")
_FINANCIAL_KW_RE = re.compile(
    r"(?i)\b("
    r"vnd|đồng|tỷ|triệu|doanh thu|lợi nhuận|tài sản|nợ phải trả|vốn chủ sở hữu|"
    r"lưu chuyển tiền|bảng cân đối|báo cáo kết quả|thuế|chi phí|ifrs|"
    r"revenue|profit|assets|liabilities|equity|cash flow|balance sheet|margin|ebitda"
    r")\b"
)


class DocumentMetadata(TypedDict):
    """Document-level financial metadata attached to each parsed chunk."""

    company: str
    period: str
    standard: str
    unit: str


class ChunkRecord(TypedDict):
    """Schema for a single chunk persisted in ``chunks.json``."""

    chunk_id: str
    source_file: str
    page: int
    char_count: int
    company: str
    period: str
    standard: str
    unit: str
    text: str


@dataclass(slots=True)
class FileFailure:
    """Error detail for a PDF file that failed to process."""

    source_file: str
    reason: str


@dataclass(slots=True)
class BatchResult:
    """Aggregated summary of a batch PDF ingestion run."""

    raw_dir: Path
    output_path: Path
    total_files_found: int = 0
    succeeded_files: list[str] = field(default_factory=list)
    failed_files: list[FileFailure] = field(default_factory=list)
    chunks_per_file: dict[str, int] = field(default_factory=dict)
    metadata_per_file: dict[str, DocumentMetadata] = field(default_factory=dict)
    chunks: list[ChunkRecord] = field(default_factory=list)


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def _is_markdown_table(block: str) -> bool:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    return all(_is_table_line(line) for line in lines)


def _extract_table_header(lines: list[str]) -> tuple[list[str], list[str]]:
    """Separate Markdown table header (title + separator rows) from body rows."""
    if len(lines) >= 2 and _TABLE_SEP_RE.match(lines[1].strip()):
        return lines[:2], lines[2:]
    return [], lines


def _split_large_text(text: str, max_size: int) -> list[str]:
    """Recursively split an oversized text block along natural boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_size:
        return [text]

    # 1. Try splitting by lines
    if "\n" in text:
        parts = _pack_units(text.split("\n"), max_size, separator="\n")
        if all(len(p) <= max_size for p in parts):
            return parts

    # 2. Try splitting by sentences
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        packed: list[str] = []
        for sentence in sentences:
            if len(sentence) <= max_size:
                packed.append(sentence)
            else:
                packed.extend(_split_by_words(sentence, max_size))
        return _pack_units(packed, max_size, separator=" ")

    # 3. Fall back to words / hard character slicing
    return _split_by_words(text, max_size)


def _split_by_words(text: str, max_size: int) -> list[str]:
    words = text.split(" ")
    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_size:
            if current:
                pieces.append(current.strip())
                current = ""
            for start in range(0, len(word), max_size):
                pieces.append(word[start : start + max_size])
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                pieces.append(current.strip())
            current = word
    if current:
        pieces.append(current.strip())
    return pieces


def _pack_units(units: list[str], max_size: int, separator: str) -> list[str]:
    packed: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    sep_len = len(separator)

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        add_len = len(unit) if not current_parts else sep_len + len(unit)
        if current_parts and current_len + add_len > max_size:
            packed.append(separator.join(current_parts))
            current_parts = [unit]
            current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len += add_len

    if current_parts:
        packed.append(separator.join(current_parts))
    return packed


def _split_markdown_table(table_block: str, max_size: int) -> list[str]:
    """Split a large Markdown table by row while repeating its header."""
    lines = [line.rstrip() for line in table_block.splitlines() if line.strip()]
    header, body_rows = _extract_table_header(lines)
    header_text = "\n".join(header)

    if not body_rows:
        return _split_large_text(table_block, max_size)

    chunks: list[str] = []
    current_rows: list[str] = list(header)
    current_len = len(header_text)

    for row in body_rows:
        row_len = len(row) + (1 if current_rows else 0)
        if len(current_rows) > len(header) and current_len + row_len > max_size:
            chunks.append("\n".join(current_rows))
            current_rows = list(header)
            current_len = len(header_text)

        if header and len(header_text) + 1 + len(row) > max_size:
            # Extremely wide single row: split row text cleanly without losing data
            if len(current_rows) > len(header):
                chunks.append("\n".join(current_rows))
                current_rows = list(header)
                current_len = len(header_text)
            row_prefix = f"{header_text}\n" if header_text else ""
            available = max(max_size - len(row_prefix), max_size // 2)
            for piece in _split_large_text(row, available):
                chunks.append(f"{row_prefix}{piece}")
            continue

        current_rows.append(row)
        current_len += len(row) + (1 if len(current_rows) > 1 else 0)

    if len(current_rows) > len(header) or (not header and current_rows):
        chunks.append("\n".join(current_rows))

    return chunks


def _split_into_structural_blocks(markdown_text: str) -> list[str]:
    """Segment Markdown into headings, tables, and paragraphs."""
    normalized = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    blocks: list[str] = []
    buffer: list[str] = []
    mode: str | None = None  # "table" | "paragraph"

    def flush() -> None:
        nonlocal buffer, mode
        if buffer:
            block = "\n".join(buffer).strip()
            if block:
                blocks.append(block)
            buffer = []
        mode = None

    for raw_line in normalized.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush()
            continue

        if _HEADING_RE.match(stripped):
            flush()
            blocks.append(stripped)
            continue

        if _is_table_line(stripped):
            if mode != "table":
                flush()
                mode = "table"
            buffer.append(raw_line.rstrip())
            continue

        if mode != "paragraph":
            flush()
            mode = "paragraph"
        buffer.append(raw_line.rstrip())

    flush()
    return blocks


def _extract_overlap_tail(text: str, overlap_size: int) -> str:
    """Extract up to ``overlap_size`` trailing characters on a clean boundary."""
    if overlap_size <= 0 or not text:
        return ""
    if len(text) <= overlap_size:
        return text.strip()

    tail = text[-overlap_size:]
    # Prefer cutting right after a newline or space so words/cells are not chopped
    newline_pos = tail.find("\n")
    if 0 <= newline_pos < len(tail) - 20:
        return tail[newline_pos + 1 :].strip()

    space_pos = tail.find(" ")
    if 0 <= space_pos < len(tail) - 10:
        return tail[space_pos + 1 :].strip()

    return tail.strip()


def chunk_markdown(
    markdown_text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split Markdown text into overlapping chunks preserving tables and headings.

    Args:
        markdown_text: Extracted Markdown document text.
        chunk_size: Target maximum length per chunk in characters.
        chunk_overlap: Number of overlapping characters carried from the previous chunk.

    Returns:
        List of non-empty chunk strings.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size "
            f"(got chunk_overlap={chunk_overlap}, chunk_size={chunk_size})"
        )

    blocks = _split_into_structural_blocks(markdown_text)
    if not blocks:
        return []

    # Reserve overlap budget so oversized units leave room for overlap context
    max_unit_size = max(chunk_size - chunk_overlap, chunk_size // 2)
    units: list[str] = []
    for block in blocks:
        if len(block) <= chunk_size:
            units.append(block)
        elif _is_markdown_table(block):
            units.extend(_split_markdown_table(block, max_unit_size))
        else:
            units.extend(_split_large_text(block, max_unit_size))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    sep = "\n\n"

    for unit in units:
        # Start a fresh chunk before a top-level heading when current chunk is substantial
        is_heading = bool(_HEADING_RE.match(unit))
        near_full = current_len >= int(chunk_size * 0.75)

        proposed_len = len(unit) if not current_parts else current_len + len(sep) + len(unit)
        if current_parts and (proposed_len > chunk_size or (is_heading and near_full)):
            finished_chunk = sep.join(current_parts).strip()
            if finished_chunk:
                chunks.append(finished_chunk)

            overlap = _extract_overlap_tail(finished_chunk, chunk_overlap)
            if overlap and len(overlap) + len(sep) + len(unit) <= chunk_size:
                current_parts = [overlap, unit]
                current_len = len(overlap) + len(sep) + len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len = proposed_len

    if current_parts:
        last_chunk = sep.join(current_parts).strip()
        if last_chunk and (not chunks or last_chunk != chunks[-1]):
            chunks.append(last_chunk)

    return chunks


def build_converter(
    enable_ocr: bool = True,
    accurate_tables: bool = True,
) -> DocumentConverter:
    """Create a configured Docling ``DocumentConverter`` for financial PDFs."""
    import importlib.util

    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            OcrMacOptions,
            PdfPipelineOptions,
            TableFormerMode,
            TableStructureOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài đặt thư viện 'docling'. Hãy cài bằng lệnh: uv pip install docling "
            "(hoặc pip install docling)."
        ) from exc

    pipeline_options = PdfPipelineOptions(
        do_ocr=enable_ocr,
        do_table_structure=True,
    )
    pipeline_options.table_structure_options = TableStructureOptions(
        mode=TableFormerMode.ACCURATE if accurate_tables else TableFormerMode.FAST,
        do_cell_matching=True,
    )

    # On macOS, Apple Vision (ocrmac) handles Vietnamese diacritics and scanned
    # financial tables significantly faster and more accurately than CPU defaults.
    if enable_ocr and sys.platform == "darwin" and importlib.util.find_spec("ocrmac") is not None:
        pipeline_options.ocr_options = OcrMacOptions(lang=["vi-VT", "en-US"])

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def parse_single_pdf(pdf_path: Path, converter: DocumentConverter) -> list[tuple[int, str]]:
    """Convert a single PDF to per-page ``(page_no, markdown)`` pairs using Docling."""
    from docling.datamodel.base_models import ConversionStatus

    result = converter.convert(pdf_path, raises_on_error=False)

    if result.status not in {ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS}:
        error_messages = [
            err.error_message for err in (result.errors or []) if getattr(err, "error_message", None)
        ]
        detail = "; ".join(error_messages) if error_messages else "Không rõ nguyên nhân"
        raise RuntimeError(f"Docling conversion status={result.status.value}: {detail}")

    if result.status == ConversionStatus.PARTIAL_SUCCESS:
        logger.warning(
            "File '%s' chỉ trích xuất thành công một phần (PARTIAL_SUCCESS); tiếp tục với nội dung thu được.",
            pdf_path.name,
        )

    if result.document is None:
        raise RuntimeError("Docling không trả về đối tượng document.")

    pages_markdown: list[tuple[int, str]] = []
    page_numbers = sorted(int(p) for p in result.document.pages.keys()) if result.document.pages else []

    if page_numbers:
        for page_no in page_numbers:
            page_md = result.document.export_to_markdown(page_no=page_no).strip()
            if page_md:
                pages_markdown.append((page_no, page_md))
    else:
        full_md = result.document.export_to_markdown().strip()
        if full_md:
            pages_markdown.append((1, full_md))

    if not pages_markdown:
        raise RuntimeError("Nội dung trích xuất bị rỗng.")

    return pages_markdown


def extract_document_metadata(
    source_file: str,
    pages_markdown: list[tuple[int, str]],
) -> DocumentMetadata:
    """Infer document-level metadata (company, period, standard, unit) from filename & opening pages."""
    norm_name = unicodedata.normalize("NFC", Path(source_file).stem).lower().replace("_", " ").replace("-", " ")
    opening_3 = "\n".join(md for _, md in pages_markdown[:3])
    opening_10 = "\n".join(md for _, md in pages_markdown[:10])
    norm_3 = unicodedata.normalize("NFC", opening_3).lower()
    norm_10 = unicodedata.normalize("NFC", opening_10).lower()
    combined_3 = f"{norm_name}\n{norm_3}"
    combined_10 = f"{norm_name}\n{norm_10}"

    # 1. Company
    if re.search(r"\bfpt\s*is\b|hệ thống thông tin fpt", combined_3):
        company = "Công ty TNHH FPT IS"
    elif re.search(r"\bmwg\b|thế giới di động", combined_3):
        company = "Công ty Cổ phần Đầu tư Thế Giới Di Động (MWG)"
    elif re.search(r"\bvinamilk\b|sữa việt nam|\bvnm\b", combined_3):
        company = "Công ty Cổ phần Sữa Việt Nam (Vinamilk)"
    elif re.search(r"\bsavico\b|dịch vụ tổng hợp sài gòn|^svc\b", combined_3):
        company = "Công ty Cổ phần Dịch vụ Tổng hợp Sài Gòn (SAVICO - SVC)"
    elif re.search(r"\bintresco\b|đầu tư\s*[-–]?\s*kinh doanh nhà|^itc\b", combined_3):
        company = "Công ty Cổ phần Đầu tư - Kinh doanh Nhà (INTRESCO - ITC)"
    else:
        company_match = re.search(r"(?i)(công ty\s+[^\n|]{4,80})", opening_3)
        company = company_match.group(1).strip() if company_match else "Không rõ"

    # 2. Reporting period
    name_q = re.search(r"\bq\s*([1-4])\b", norm_name)
    text_q = re.search(r"\b(?:quý|quy|q)\s*([1-4])\b", norm_3)
    name_years = [int(y) for y in re.findall(r"\b(20[1-3]\d)\b", norm_name)]
    period_year_match = re.search(
        r"(?:kết thúc ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm|"
        r"kết thúc ngày\s+\d{1,2}[./]\d{1,2}[./]|"
        r"tại ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm|"
        r"tại ngày\s+\d{1,2}[./]\d{1,2}[./]|"
        r"quý\s*[1-4]\s*(?:năm|[./])\s*|"
        r"năm tài chính\s+)"
        r"\s*(20[1-3]\d)\b",
        norm_3,
    )
    text_years = [int(y) for y in re.findall(r"\b(20[1-3]\d)\b", norm_3)]
    if name_years:
        year = max(name_years)
    elif period_year_match:
        year = int(period_year_match.group(1))
    elif text_years:
        year = max(text_years)
    else:
        year = None

    quarter: int | None = None
    if name_q:
        quarter = int(name_q.group(1))
    elif text_q and not re.search(r"cho năm(?: tài chính)? kết thúc ngày 31 tháng 12", norm_3):
        quarter = int(text_q.group(1))

    if quarter is not None and year is not None:
        period = f"Q{quarter}/{year}"
    elif year is not None:
        period = f"Năm {year}"
    else:
        period = "Không rõ"

    # 3. Accounting standard
    if re.search(r"\bifrs\b", norm_name) or (
        re.search(r"\bifrs\b", norm_3) and not re.search(r"\bvas\b|chuẩn mực kế toán việt nam", norm_3)
    ):
        standard = "IFRS"
    elif re.search(
        r"\bvas\b|chuẩn mực kế toán việt nam|202/2014|200/2014|mẫu số\s*b\s*0[1-9][a-z]?\s*[-–]\s*dn",
        combined_10,
    ):
        standard = "VAS"
    else:
        standard = "Không rõ"

    # 4. Currency / reporting unit
    if re.search(r"triệu\s*(?:vnd|vnđ|đồng)", norm_10):
        unit = "Triệu VND"
    elif re.search(r"tỷ\s*(?:vnd|vnđ|đồng)", norm_10):
        unit = "Tỷ VND"
    elif re.search(r"(?:nghìn|ngàn)\s*(?:vnd|vnđ|đồng)", norm_10):
        unit = "Nghìn VND"
    elif re.search(r"đơn\s*vị\s*tính\s*[:\-]?\s*(?:vnd|vnđ|đồng)|đồng\s*việt\s*nam|\bvnd\b", norm_10):
        unit = "VND"
    else:
        unit = "Không nêu rõ"

    return DocumentMetadata(
        company=company,
        period=period,
        standard=standard,
        unit=unit,
    )


def discover_pdf_files(raw_dir: Path) -> list[Path]:
    """Return sorted list of PDF files inside ``raw_dir`` (case-insensitive)."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        return []
    return sorted(
        path
        for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def save_chunks_json(chunks: list[ChunkRecord], output_path: Path) -> None:
    """Persist chunk records to JSON, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=2)


def process_pdf_directory(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    enable_ocr: bool = True,
    accurate_tables: bool = True,
) -> BatchResult:
    """Parse all PDFs in ``raw_dir`` and save structured chunks to ``output_path``."""
    batch_result = BatchResult(raw_dir=raw_dir, output_path=output_path)

    if not raw_dir.exists():
        logger.warning(
            "Thư mục đầu vào '%s' chưa tồn tại. Tạo file output rỗng và kết thúc an toàn.",
            raw_dir,
        )
        save_chunks_json([], output_path)
        return batch_result

    if not raw_dir.is_dir():
        logger.error("Đường dẫn '%s' không phải là thư mục.", raw_dir)
        save_chunks_json([], output_path)
        return batch_result

    pdf_files = discover_pdf_files(raw_dir)
    batch_result.total_files_found = len(pdf_files)

    if not pdf_files:
        logger.warning(
            "Không tìm thấy file PDF nào trong '%s'. Ghi danh sách chunks rỗng ra '%s'.",
            raw_dir,
            output_path,
        )
        save_chunks_json([], output_path)
        return batch_result

    logger.info(
        "Tìm thấy %d file PDF trong '%s'. Đang khởi tạo Docling DocumentConverter...",
        len(pdf_files),
        raw_dir,
    )
    converter = build_converter(
        enable_ocr=enable_ocr,
        accurate_tables=accurate_tables,
    )

    all_chunks: list[ChunkRecord] = []

    for pdf_path in pdf_files:
        logger.info("Đang xử lý: %s", pdf_path.name)
        try:
            pages_markdown = parse_single_pdf(pdf_path, converter)
            doc_meta = extract_document_metadata(pdf_path.name, pages_markdown)
            file_records: list[ChunkRecord] = []
            chunk_idx = 1

            for page_no, page_md in pages_markdown:
                text_chunks = chunk_markdown(
                    page_md,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                for chunk_text in text_chunks:
                    file_records.append(
                        ChunkRecord(
                            chunk_id=f"{pdf_path.stem}_chunk_{chunk_idx:04d}",
                            source_file=pdf_path.name,
                            page=page_no,
                            char_count=len(chunk_text),
                            company=doc_meta["company"],
                            period=doc_meta["period"],
                            standard=doc_meta["standard"],
                            unit=doc_meta["unit"],
                            text=chunk_text,
                        )
                    )
                    chunk_idx += 1

            all_chunks.extend(file_records)
            batch_result.succeeded_files.append(pdf_path.name)
            batch_result.chunks_per_file[pdf_path.name] = len(file_records)
            batch_result.metadata_per_file[pdf_path.name] = doc_meta
            logger.info(
                "Hoàn tất '%s': %d trang, tạo %d chunks | company=%s | period=%s | standard=%s | unit=%s",
                pdf_path.name,
                len(pages_markdown),
                len(file_records),
                doc_meta["company"],
                doc_meta["period"],
                doc_meta["standard"],
                doc_meta["unit"],
            )
        except Exception as exc:  # noqa: BLE001 - isolate per-file failures in batch mode
            logger.exception("Lỗi khi xử lý '%s' (bỏ qua file này): %s", pdf_path.name, exc)
            batch_result.failed_files.append(
                FileFailure(source_file=pdf_path.name, reason=str(exc))
            )

    batch_result.chunks = all_chunks
    save_chunks_json(all_chunks, output_path)
    logger.info("Đã lưu %d chunks vào '%s'.", len(all_chunks), output_path)
    return batch_result


def _score_financial_table_chunk(chunk: ChunkRecord) -> tuple[int, int, int]:
    """Rank chunks to find the best representative sample with tables/financial figures."""
    text = chunk["text"]
    lines = text.splitlines()
    table_lines = sum(1 for line in lines if _is_table_line(line))
    has_table_sep = any(_TABLE_SEP_RE.match(line.strip()) for line in lines)
    num_matches = len(_FINANCIAL_NUM_RE.findall(text))
    kw_matches = len(_FINANCIAL_KW_RE.findall(text))

    table_score = (10 if has_table_sep else 0) + min(table_lines, 15)
    financial_score = min(num_matches, 25) * 2 + min(kw_matches, 10) * 3
    # Prefer rich chunks that have both a structured Markdown table and financial numbers
    has_both = 1 if (table_lines >= 3 and (num_matches >= 3 or kw_matches >= 1)) else 0
    return (has_both, table_score + financial_score, chunk["char_count"])


def select_financial_table_sample(chunks: list[ChunkRecord]) -> ChunkRecord | None:
    """Select one chunk containing a Markdown table or financial figures for inspection."""
    if not chunks:
        return None
    return max(chunks, key=_score_financial_table_chunk)


def print_summary(result: BatchResult) -> None:
    """Print batch processing statistics and one sample financial/table chunk."""
    divider = "=" * 72
    print(f"\n{divider}")
    print("TÓM TẮT KẾT QUẢ INGESTION PDF")
    print(divider)
    print(f"- Thư mục đầu vào : {result.raw_dir}")
    print(f"- File đầu ra     : {result.output_path}")
    print(f"- Tổng file PDF   : {result.total_files_found}")
    print(f"- Thành công      : {len(result.succeeded_files)}")
    print(f"- Lỗi (bỏ qua)    : {len(result.failed_files)}")
    print(f"- Tổng số chunks  : {len(result.chunks)}")

    if result.chunks_per_file:
        print("\nPhân bố chunks & metadata theo file:")
        for filename, count in result.chunks_per_file.items():
            meta = result.metadata_per_file.get(filename)
            if meta:
                print(
                    f"  • {filename}: {count} chunks | "
                    f"Công ty: {meta['company']} | Kỳ: {meta['period']} | "
                    f"Chuẩn mực: {meta['standard']} | Đơn vị: {meta['unit']}"
                )
            else:
                print(f"  • {filename}: {count} chunks")

    if result.failed_files:
        print("\nDanh sách file lỗi:")
        for failure in result.failed_files:
            print(f"  • {failure.source_file}: {failure.reason}")

    sample = select_financial_table_sample(result.chunks)
    if sample is not None:
        print(f"\n{divider}")
        print("ĐOẠN MẪU (CHỨA BẢNG / SỐ LIỆU TÀI CHÍNH)")
        print(divider)
        print(f"chunk_id    : {sample['chunk_id']}")
        print(f"source_file : {sample['source_file']}")
        print(f"page        : {sample['page']}")
        print(f"char_count  : {sample['char_count']}")
        print("-" * 72)
        print(sample["text"])
        print(divider)
    else:
        print("\nKhông có chunk nào được tạo để hiển thị mẫu.")
        print(divider)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Trích xuất nội dung PDF (giữ cấu trúc bảng/tiêu đề bằng Docling), "
            "chia chunk có gối đầu và xuất JSON."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Thư mục chứa file PDF đầu vào (mặc định: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Đường dẫn file JSON đầu ra (mặc định: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Độ dài mục tiêu mỗi chunk tính theo ký tự (mặc định: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Số ký tự gối đầu giữa các chunk liên tiếp (mặc định: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Tắt OCR để chạy nhanh hơn với các file PDF dạng text (không phải bản scan).",
    )
    parser.add_argument(
        "--fast-tables",
        action="store_true",
        help="Dùng TableFormerMode.FAST thay cho ACCURATE để tăng tốc độ trích xuất bảng.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Mức độ log (mặc định: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        result = process_pdf_directory(
            raw_dir=args.raw_dir,
            output_path=args.output,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            enable_ocr=not args.no_ocr,
            accurate_tables=not args.fast_tables,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Lỗi khởi tạo pipeline: %s", exc)
        return 1

    print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
