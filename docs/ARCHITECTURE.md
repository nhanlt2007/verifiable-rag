# Kiến trúc hệ thống — Verifiable RAG (`v4-factstore`)

Tài liệu mô tả kiến trúc hai tầng (**Deterministic Fact Store** + **Verifiable RAG**) được thiết kế cho hệ thống hỏi-đáp Báo cáo Tài chính Việt Nam (VAS & IFRS) với ưu tiên cốt lõi: **kiểm chứng được từng con số**, **fail-closed khi thiếu bằng chứng**, và **fail-open khi hạ tầng phụ thuộc gặp sự cố**.

---

## 1. Tổng quan luồng dữ liệu & xử lý truy vấn

```mermaid
flowchart LR
    subgraph Offline["A. Pipeline ngoại tuyến (Ingestion & Fact Store)"]
        PDF["PDF BCTC (data/raw/)"] --> ING["src/ingestion/incremental_ingest.py\n• Docling + Apple Vision OCR\n• ocr_postprocess.py (số OCR)\n• metadata_resolver.py\n• Manifest nguyên tử + fcntl.flock\n• Chốt chặn OCR bản scan"]
        ING --> QDRANT[("Qdrant (Local/Server)\n+ chunks.json")]
        ING --> FB["src/facts/build_facts.py\n• statement_classifier.py (mã số VAS/IFRS)\n• header_parser.py (ngày kỳ từ trang)\n• extractor.py (âm ngoặc, nhân đơn vị)\n• repair.py (sửa có kiểm chứng)\n• identities.py (kiểm tra đẳng thức)"]
        FB --> FDB[("SQLite data/facts.db\nBảng facts + file_status")]
    end

    subgraph Online["B. Pipeline trực tuyến (FastAPI + Guardrails)"]
        REQ["POST /query"] --> SEC["Security & Observability\n• X-Request-ID (contextvars)\n• X-API-Key (fail-fast ngoài dev)\n• Redis/Memory Rate Limiter"]
        SEC --> SW{"RAG_FACT_STORE=on ?"}
        SW -- "on" --> FSR["src/factstore/router.py\n• parser.py (tái sử dụng scope_parser\n  & entity_registry)\n• calculator.py (tính xác định)\n• verifier.py (khớp 100% nguồn)"]
        FSR -- "Trả lời / Từ chối xác định" --> OUT["QueryResponse\nanswer_mode=fact_store\n+ fact_provenance"]
        FSR -- "Fallback (scan/mơ hồ/định tính)" --> RAG
        SW -- "off" --> RAG["src/retrieval/hybrid_search.py\n• Dense E5 + BM25Okapi + RRF\n• scope_parser.py + page_merger.py\n• Cross-Encoder Rerank (fail-open)"]
        RAG --> GEN["src/generation/answer_generator.py\n• Guardrail Tầng 1–3 (Scope + Score >= 0.50)\n• LLM Client + Record/Replay Cache\n• Guardrail Tầng 4 (citation_verifier.py)\n• Guardrail Tầng 5 (number_verifier.py)"]
        GEN --> OUT2["QueryResponse\nanswer_mode=rag\n+ citations + verified_numbers"]
    end

    FDB -. "read_only=True" .-> FSR
    QDRANT -. "_QDRANT_LOCK (local)" .-> RAG
```

---

## 2. Đường A — Kho dữ kiện có cấu trúc (`src/facts/` & `src/factstore/`)

### 2.1. Trích xuất & kiểm toán dữ kiện (`src/facts/`)
- **`statement_classifier.py`**: phân loại mẫu báo cáo (`B01`, `B02`, `B03`, `IFRS_*`) dựa trên **tập mã số VAS trên trang** (`100/270/300/400/440` cho B01; `01/10/20/60` cho B02) kết hợp khớp mờ tiêu đề chịu lỗi OCR (`"CÂN ĐÓI"`); trang nối tiếp kế thừa từ trang trước.
- **`header_parser.py`**: xác định vai trò cột (`current`, `prior`, `quarter`, `cumulative`, ...) và ngày kết thúc kỳ (`period_end`) trực tiếp từ tiêu đề trang/bảng (không đoán từ tên file; không đọc được thì để `NULL` và gắn cờ).
- **`extractor.py`**: ánh xạ mã số VAS sang tên chỉ tiêu chuẩn từ `config/line_codes.yaml`; chuyển số kế toán trong ngoặc đơn `(123.456)` thành số âm `-123456`; nhân đúng hệ số đơn vị (`VND`, `triệu VND`, `tỷ VND`).
- **`repair.py`**: sửa chữa **không im lặng** cho tệp scan:
  - `ocr_corrupted_number`: chỉ nhận khi đẳng thức kế toán xác định duy nhất 1 giá trị **và** khớp mọi chữ số còn đọc được; bắt buộc gắn cờ `repaired_by_identity` và giữ nguyên `raw_line`.
  - `transposed_table_ocr`: render lại trang xoay ngang (`MWG Q2` p.7–8), lưu bản trung gian vào `data/facts_repair/`, chỉ chấp nhận khi đẳng thức trang PASS `0 VND`.
- **`identities.py`**: kiểm tra các đẳng thức kế toán (`270=100+200`, `270=440`, `440=300+400`, `300=310+330`, `20=10-11`, `50=30+40`, `60=50-51-52`, và tương đương IFRS). Bản ghi vi phạm bị gắn cờ, không xóa hay sửa số.
- **Cơ chế kích hoạt theo tệp (`file_status.fact_store_enabled`)**: chỉ bật khi tệp đạt ngưỡng chất lượng (`>= 95%` text-layer hoặc `>= 90%` scan + đẳng thức PASS). Hiện có **4/8 tệp bật** (`ITC`, `SVC`, `bctc-ifrs`, `DMN`) và **4 tệp để `false`** (`FPT IS`, `MWG Q1`, `MWG Q2`, `vinamilk_bctc-vas`) để tự động rơi về đường RAG.

### 2.2. Định tuyến & trả lời xác định (`src/factstore/`)
- Nằm hoàn toàn sau cờ môi trường **`RAG_FACT_STORE=on|off`** (mặc định `off` để bảo toàn 100% tương thích ngược).
- **`parser.py`** tái sử dụng (import read-only) `scope_parser` và `entity_registry`, ánh xạ chỉ tiêu qua `config/metric_synonyms.yaml` (có dấu và không dấu).
- **`router.py`**:
  1. Chỉ tiêu thuộc danh sách **không có trong BCTC** (`non_bctc_metrics`: giá cổ phiếu, P/E, kế hoạch năm tới, thị phần...) → **từ chối xác định** (`0 LLM`).
  2. Công ty/kỳ có `fact_store_enabled=true`, chỉ tiêu rõ, bản ghi không bị cờ → trả lời xác định hoặc tính toán qua **`calculator.py`** (hiệu số, %, so sánh 2 kỳ / 2 công ty kèm công thức tường minh).
  3. Chỉ tiêu mơ hồ (như *Vốn chủ sở hữu* mã `400` vs `410`; hoặc cùng năm có cả *VAS* & *IFRS*) → trả mặc định kèm công bố minh bạch phần còn lại / cả 2 chuẩn mực.
  4. Câu hỏi ngoài kho, định tính, bản ghi bị cờ, hoặc công ty `fact_store_enabled=false` → **rơi về đường RAG** (không bao giờ từ chối oan chỉ vì thiếu bản ghi trong `facts.db`).
- **`verifier.py`**: xác minh mọi con số trong câu trả lời Fact Store đều bắt nguồn từ bản ghi SQLite truy xuất được hoặc kết quả phép tính đã chứng minh (`FactProvenanceCheck`).

---

## 3. Đường B — Verifiable RAG (`src/retrieval/` & `src/generation/`)

### 3.1. Truy xuất lai & Cô lập phạm vi (`src/retrieval/`)
- **`entity_registry.py`**: tự động tổng hợp thực thể từ payload chunk + khai báo bổ sung trong `config/entities.yaml`.
- **`scope_parser.py`**: tách token tiếng Việt, nhận diện kỳ (`Q1–Q4`, `annual`, `Q4 fallback` cho câu hỏi cuối năm), loại báo cáo (`B01/B02/B03`), và câu hỏi so sánh.
- **`page_merger.py`**: mở rộng/gộp các chunk cùng trang để giữ trọn bảng tài chính dài (ưu tiên dòng tổng cộng cuối bảng) và khử lặp header.
- **`hybrid_search.py`**: Dense (`intfloat/multilingual-e5-base`) + BM25Okapi + RRF → Cross-Encoder `BAAI/bge-reranker-v2-m3` (`candidates=15`, `dtype=auto`, bỏ qua rerank khi `scope_mismatch=True`, hỗ trợ `RAG_RERANK_MAX_LENGTH=2048` qua `.env`, fail-open khi `RAG_RERANK_FAIL_OPEN=true`).

### 3.2. Guardrail 5 tầng (`src/generation/`)
1. **Tầng 1 — Scope & Period Isolation**: phát hiện lệch công ty/kỳ/chuẩn mực ngay trước khi gọi rerank/LLM (`scope_mismatch`).
2. **Tầng 2 — Rerank Confidence Gate**: yêu cầu `top_rerank_score >= 0.50` (`RAG_MIN_RERANK_SCORE`), loại ngữ cảnh yếu trước khi sinh.
3. **Tầng 3 — Grounded Generation Prompt & Replay Cache**: ép LLM chỉ trả lời từ ngữ cảnh trích dẫn hoặc tự từ chối; hỗ trợ `llm_cache.py` (`RAG_LLM_REPLAY=1|fallback`) cho tái lập ngoại tuyến.
4. **Tầng 4 — Citation Verifier (`citation_verifier.py`)**: mọi trích dẫn `[source_file | page | chunk_id]` phải tồn tại thực trong tập ngữ cảnh đã truy xuất.
5. **Tầng 5 — Number & Label Verifier (`number_verifier.py`, `verification_rules.py`)**: tách và đối chiếu từng con số (`exact` và `derived`) theo **4 trục** (nhãn hàng bảng, cột kỳ, đơn vị/làm tròn/số âm ngoặc đơn, phạm vi hợp nhất vs riêng lẻ / VAS vs IFRS); bất kỳ sai lệch nào đều kích hoạt từ chối an toàn (`fail-closed`).

---

## 4. Tầng API, Bảo mật, Concurrency & Vận hành (`src/api/`, `src/ops/`)

- **Tách khóa concurrency (`_QDRANT_LOCK`)**: chỉ khóa thao tác đọc Qdrant local/BM25/reranker (`retrieval_lock`); **giải phóng khóa trước khi gọi mạng tới LLM** để nhiều request `/query` chạy song song và `GET /health` không bị chặn. Khi đặt `QDRANT_URL`, chuyển sang Qdrant Server đa worker.
- **Bảo mật API (`src/api/security.py`)**:
  - `RAG_ENV=production` / `staging` buộc cấu hình `RAG_API_KEY` dài `>= 16` ký tự (fail-fast ngay lúc khởi động, không in giá trị khóa).
  - Strict Content-Security-Policy trên `GET /` (không `'unsafe-inline'`, toàn bộ tài nguyên tĩnh nằm tại `src/api/static/`).
  - Rate limiter qua `REDIS_URL` dùng Lua script nguyên tử (`INCR` + `EXPIRE`), tự động fail-open về in-memory khi mất kết nối Redis.
- **Observability (`logging_config.py`, `metrics.py`)**:
  - `X-Request-ID` xuyên suốt `contextvars` + threadpool.
  - `RAG_LOG_FORMAT=json` ghi có cấu trúc kèm `error_category`, `request_id`, hash câu hỏi (ẩn câu hỏi thô trừ khi `RAG_LOG_QUERIES=true`).
  - Xoay vòng `logs/api_calls.jsonl` (`RotatingFileHandler`).
  - `GET /metrics` (Prometheus 0.0.4, nhãn hữu hạn, tùy chọn bảo vệ bằng `RAG_METRICS_TOKEN`).
- **Vận hành & Phục hồi (`src/ops/`)**: `deploy_check.py` (kiểm tra quyền thư mục, `.gitignore`, quét bí mật), `backup_restore.py` (backup nguyên tử kèm SHA-256 manifest, verify, restore có rollback tự động), và `release_gate.py`.
