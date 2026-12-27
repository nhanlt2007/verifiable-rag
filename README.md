# Verifiable RAG · Báo cáo tài chính Việt Nam

**Một con số trong báo cáo đến từ dòng nào, cột nào và kỳ nào?** Dự án trả lời câu hỏi tiếng Việt kèm tên báo cáo, trang, mã dòng và căn cứ tính toán. Khi bằng chứng thiếu hoặc mâu thuẫn, chế độ tra bảng từ chối trả lời.

[![CI](https://github.com/nhanlt2007/verifiable-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/verifiable-rag/actions/workflows/ci.yml)　[10 câu mẫu](demo/examples.json) · [Kiểm tra bảng](docs/table-audit.md) · [Kiến trúc](docs/ARCHITECTURE.md) · [Bảo mật](SECURITY.md)

[**Mở Đối Chiếu ↗**](https://nhanlt2007.github.io/verifiable-rag/) · [Biến động lợi nhuận](https://nhanlt2007.github.io/verifiable-rag/#bridge) · [Ba ngoại lệ](https://nhanlt2007.github.io/verifiable-rag/#audit)

[![Đối Chiếu — phân bổ lợi nhuận DMN và dòng gốc](docs/preview.jpg)](https://nhanlt2007.github.io/verifiable-rag/)

**Vì sao doanh thu DMN tăng trong khi lãi hoạt động giảm?** Trong biểu đồ thác nước, lần theo chi phí quản lý và bán hàng từ 2023 sang 2024. Bấm vào dải màu để mở trang, mã và dòng số liệu. Tải CSV để kiểm tra bằng số nguyên VND.

Biểu đồ dùng 59 giá trị B02 của DMN, ITC và SVC. SVC chỉ có 9 tháng mỗi kỳ. ITC thiếu mã 24 đủ điều kiện năm 2024 nên phần chưa giải thích được hiển thị riêng. Phép đối chiếu mã 30 phát hiện lệch 1 đồng ở SVC năm 2023, độc lập với bộ kiểm tra bên dưới. Đây là dữ liệu lịch sử đã lọc. Demo tĩnh chỉ tải dữ liệu từ cùng trang.

| Dữ liệu kiểm tra | Kết quả |
|:---|---:|
| Báo cáo trong bộ gốc | 8 |
| Dữ kiện trích xuất | 1.496 |
| Đẳng thức khớp | 130/133 |
| Chênh lệch giữ nguyên để đối chiếu | 3 |
| Tệp vượt ngưỡng dùng cho trả lời trực tiếp | 4/8 |

## Thử ngay trên máy

Trên macOS hoặc Linux với Python 3.12, chạy từ thư mục gốc. Chế độ này chỉ cần PyYAML, không cần tài khoản, khóa LLM hay GPU.

```bash
git clone https://github.com/nhanlt2007/verifiable-rag.git
cd verifiable-rag
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "PyYAML>=6.0.2,<7"
python -m demo.rebuild --ask "Tài sản ngắn hạn của Domenal (DMN) tại ngày 31/12/2024 là bao nhiêu?"
```

Kết quả mẫu là **318.266.412.492 VND**. Xem báo cáo DMN, trang PDF 10, mã 100, đoạn 0021 trong [bảng nguồn](demo/tables.json). Lệnh trên tạo SQLite tạm, kiểm tra các đẳng thức rồi tra cứu. Có thể thay câu hỏi để thử trường hợp khác.

### API và giao diện ngoại tuyến

```bash
python -m pip install -r requirements-api.txt
python -m demo.rebuild --install
export RAG_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
LLM_PROVIDER=facts RAG_ENV=production python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --no-proxy-headers --no-access-log
```

Mở [giao diện trên máy](http://127.0.0.1:8000/). Sau yêu cầu đầu tiên, nhập khóa cục bộ vào ô X-API-Key. Nếu dùng giao diện, hãy lưu khóa riêng khi tạo, trước khi chạy máy chủ. Trên Mac có thể chuyển khóa sang clipboard bằng `printf %s "$RAG_API_KEY" | pbcopy` trong cùng terminal. Không đưa khóa lên GitHub. Dùng Ctrl+C để dừng. Lệnh cài dữ liệu giữ nguyên cơ sở dữ liệu đã tồn tại.

Chế độ `facts` đọc bảng qua SQLite và từ chối câu ngoài phạm vi. Nó bỏ qua mô hình nhúng, Qdrant, reranker và dịch vụ sinh văn bản. [Bản kiểm tra](tests/test_offline_release.py) gọi API với và không có khóa.

### Tái tạo demo và chạy bằng Docker

Chạy `python -m demo.publish` rồi `python -m http.server 8080 --bind 127.0.0.1 --directory web` để mở phiên bản tĩnh. [Kiểm thử đối chiếu](tests/test_desk.py) dựng lại SQLite, kiểm tra từng giá trị trong trích đoạn và tính lại ba sai lệch.

Để dùng API với biến môi trường RAG_API_KEY vừa tạo, chạy từ thư mục gốc.

```bash
docker build -f Dockerfile.facts -t verifiable-facts .
docker run --rm -e RAG_API_KEY -p 127.0.0.1:8000:8000 --read-only --tmpfs /tmp verifiable-facts
```

Bản này chạy với người dùng không có đặc quyền. CI gọi /health và kiểm tra kết quả truy vấn có xác thực trước khi phát hành riêng thư mục web lên Pages.

## Hai đường xử lý

Hệ thống hỏi-đáp **Báo cáo Tài chính Việt Nam** (VAS & IFRS) kết hợp **hai đường xử lý bổ trợ**:
1. **Đường Kho dữ kiện xác định (`Fact Store`, bật bằng `RAG_FACT_STORE=on`)**: truy vấn trực tiếp bảng dữ kiện SQLite (`data/facts.db`) đã qua kiểm tra đẳng thức kế toán (`130/133` nhóm đẳng thức PASS — `97,7%`), tính toán so sánh/hiệu số/phần trăm xác định (**0 LLM**, `~16 ms`), kèm trích dẫn tệp/trang/mã số/chunk.
2. **Đường Verifiable RAG (mặc định `RAG_FACT_STORE=off`, hoặc fallback từ Fact Store)**: Hybrid Search (Dense `multilingual-e5-base` + BM25 tiếng Việt + RRF) → Cross-Encoder Rerank (`bge-reranker-v2-m3`) → LLM (Gemini / OpenAI-compatible) → **Guardrail 5 tầng** kiểm chứng trích dẫn và số liệu (`exact` / `derived`, khớp 4 trục: hàng/cột kỳ/đơn vị/phạm vi), ưu tiên từ chối an toàn thay vì bịa số.

---

## 1. Tuỳ chọn nâng cao · Lập chỉ mục PDF và chạy RAG

### Yêu cầu môi trường
- Python **3.11 hoặc 3.12** (macOS / Linux; trên Windows chạy qua WSL2 hoặc Docker Linux vì khóa file `fcntl.flock` là POSIX-only).
- Không cần API key để chạy bộ kiểm thử ngoại tuyến, demo tính sẵn, hoặc đường **Fact Store** xác định.

Dùng bản sao riêng cho bộ PDF của bạn. Bộ trích đoạn nhỏ đi kèm chỉ dành cho chế độ tra bảng. Tệp manifest ghi lại phiên bản thí nghiệm gốc. Trước khi lập chỉ mục mới, lưu manifest đó ngoài đường dẫn làm việc để hệ thống nạp lại toàn bộ PDF. Đặt 8 tệp đúng phiên bản trong `data/raw/` nếu muốn so với thử nghiệm trước. Một số URL chưa có trong script tải. Chế độ LLM có thể gửi văn bản ra ngoài và phát sinh phí.

### Bước 1 — Cài đặt & cấu hình `.env`
```bash
git clone https://github.com/nhanlt2007/verifiable-rag.git
cd verifiable-rag

python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install "torch>=2.6" docling pypdfium2

cp .env.example .env
chmod 600 .env
# (Tùy chọn) Điền GEMINI_API_KEY=... trong .env nếu muốn bật đường RAG gọi LLM thật
```

### Bước 2 — Tải dữ liệu nguồn & xây dựng chỉ mục cục bộ
> Repo **không** commit tệp PDF gốc hay chỉ mục nhị phân (`data/qdrant_db/`, `data/facts.db`). Xem danh sách nguồn và SHA-256 kiểm chứng trong [`scripts/download_corpus.sh`](scripts/download_corpus.sh).

```bash
# Kiểm tra hướng dẫn nguồn 8 PDF + đối chiếu SHA-256 sau khi đặt PDF vào data/raw/
bash scripts/download_corpus.sh --verify

# 1) Nạp tăng dần vào Qdrant cục bộ + manifest nguyên tử (data/ingest_manifest.json)
.venv/bin/python -m src.ingestion.incremental_ingest --dry-run
.venv/bin/python -m src.ingestion.incremental_ingest

# 2) Xây dựng Kho dữ kiện SQLite (data/facts.db) & kiểm tra đẳng thức kế toán
.venv/bin/python -m src.facts.build_facts
```

### Bước 3 — Chạy API + Giao diện Demo Web & kiểm thử ngoại tuyến
```bash
# Khởi chạy FastAPI + Demo Web UI tại http://localhost:8000/ (OpenAPI tại /docs)
RAG_FACT_STORE=on .venv/bin/uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --no-proxy-headers --no-access-log

# Kiểm tra sức khỏe hệ thống
curl -s http://localhost:8000/health

# Chạy toàn bộ kiểm thử tự động ngoại tuyến (không cần API key, 0 warnings)
.venv/bin/python -m pip install pytest
LLM_PROVIDER=mock GEMINI_API_KEY="" OPENAI_API_KEY="" .venv/bin/python -m pytest -W error -q
```

- **Chế độ demo không cần LLM**: xem 10 ca mẫu tính sẵn tại [`demo/examples.json`](demo/examples.json) (gắn nhãn `"kết quả tính sẵn"`) hoặc đóng gói Hugging Face Spaces tại [`deploy/hf_space/`](deploy/hf_space/). Với API chính, đặt `LLM_PROVIDER=facts` nếu không muốn gọi dịch vụ ngoài.
- **Docker (PyTorch CPU-only)**: `docker compose up --build -d` (chạy dưới non-root user `appuser`, có `HEALTHCHECK`).

---

## 2. Kiến trúc hệ thống (Fact Store + Verifiable RAG)

```mermaid
flowchart TD
    Q["Câu hỏi người dùng (POST /query hoặc UI GET /)"] --> AUTH["Security & Observability\nX-Request-ID • X-API-Key • Redis/Memory Rate Limit"]
    AUTH --> FLAG{"RAG_FACT_STORE=on ?"}

    FLAG -- "on" --> FP["FactStore Parser\n(tái sử dụng scope_parser & entity_registry\n+ config/metric_synonyms.yaml)"]
    FP --> ROUTE{"Phân loại định tuyến"}

    ROUTE -- "Chỉ tiêu ngoài BCTC\n(vd: giá cổ phiếu, P/E, dự phóng)" --> REF_NB["Từ chối xác định\n(answer_mode=fact_store, 0 LLM)"]
    ROUTE -- "1 công ty / kỳ / chỉ tiêu rõ\n& fact_store_enabled=true\n& bản ghi không bị cờ" --> FDB[("SQLite data/facts.db\n(130/133 đẳng thức PASS)")]
    FDB --> CALC["Máy tính xác định\n(tra cứu, so sánh, hiệu số, %)\n+ Fact Provenance Verifier"]
    CALC --> ANS_FS["Trả lời xác định (~16 ms, 0 LLM)\nanswer_mode=fact_store + trích dẫn nguồn"]

    ROUTE -- "Mơ hồ chuẩn mực/vốn CSH" --> CALC
    ROUTE -- "Chưa ánh xạ / bản ghi bị cờ /\ntệp scan fact_store_enabled=false /\ncâu định tính" --> RAG_IN

    FLAG -- "off (mặc định)" --> RAG_IN["Hybrid Retrieval\nQdrant Dense (E5) + BM25Okapi + RRF\n+ Lọc thực thể & kỳ + Gộp trang bảng"]

    RAG_IN --> SM{"Lệch phạm vi / kỳ?\n(scope_mismatch)"}
    SM -- "Có (skip rerank)" --> REF_RAG["Guardrail Tầng 1–2 Từ chối an toàn\n(0 LLM, rerank_skipped=true)"]
    SM -- "Không" --> RERANK["Cross-Encoder Reranker\nBAAI/bge-reranker-v2-m3\n(candidates=15, max_length=2048, fail-open)"]
    RERANK --> THR{"top_score >= 0.50 ?"}
    THR -- "Không" --> REF_RAG
    THR -- "Có" --> LLM["LLM Grounded Generation\n(Gemini / OpenAI + Record/Replay Cache)"]
    LLM --> G45["Guardrail Tầng 4 & 5\nCitation Verifier + Number Verifier\n(4 trục: hàng, cột kỳ, đơn vị, phạm vi)"]
    G45 -- "Vi phạm" --> REF_RAG
    G45 -- "Đạt kiểm chứng" --> ANS_RAG["Trả lời RAG có kiểm chứng\nanswer_mode=rag + citations + verified_numbers"]
```

Chi tiết kiến trúc từng module xem tại [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 3. Kết quả thực nghiệm (Gắn nhãn rõ Giữ kín vs `dev` vs Ablation)

> **Quy tắc minh bạch**: Các con số dưới đây tách biệt tuyệt đối giữa **tập giữ kín lần 1 (mù)** và **tập phát triển (`dev`, n = 94 câu)** vốn đã được dùng trong quá trình phát hiện lỗi và tinh chỉnh hệ thống. Mọi khoảng tin cậy đều tính bằng **Wilson 95% CI**, so sánh cặp dùng **McNemar chính xác 2 phía (exact binomial)**.

### 3.1. Tập giữ kín lần 1 (`holdout-v1`, mù — kho 7 PDF / 1.148 chunks, trước vòng sửa lỗi)

| Bộ đánh giá | Trạng thái | Pass | In-Scope OK | Value Correct | False Accept | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `holdout-v1` (`eval_holdout_25.json` lần chạy đầu tiên) | **Giữ kín lần 1 (mù)** | **18/25 (72,0%)** | 12/19 (63,2%) | 11/19 (57,9%) | **0/6 (0,0%)** | Chạy lần đầu khi chưa sửa lỗi truy xuất/guardrail; lý do chênh lệch với số `dev` xem [`docs/EVALUATION.md`](docs/EVALUATION.md). |

### 3.2. Thí nghiệm tháo từng thành phần — Truy xuất ngoại tuyến (`C0`–`C3b`, **`dev`**, 67 câu dương, 0 LLM)

| Cấu hình (`dev`) | Mô tả | `Hit@5` (95% Wilson CI) | `Hit@8` (95% Wilson CI) | `Val@8` (95% Wilson CI) | Độ trễ `p50 / p95` (MPS, ms) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `C0` | Dense-only (`multilingual-e5-base`) | 65/67 (97,01%) `[89,75%, 99,18%]` | 65/67 (97,01%) `[89,75%, 99,18%]` | **46/67 (68,66%)** `[56,80%, 78,49%]` | 14,9 / 22,3 |
| `C1` | BM25-only (tokenized tiếng Việt) | 65/67 (97,01%) `[89,75%, 99,18%]` | 65/67 (97,01%) `[89,75%, 99,18%]` | **58/67 (86,57%)** `[76,40%, 92,77%]` | 3,6 / 9,8 |
| `C2` | Hybrid RRF (Dense + BM25, không rerank) | 67/67 (100,0%) `[94,58%, 100,0%]` | 67/67 (100,0%) `[94,58%, 100,0%]` | **55/67 (82,09%)** `[71,25%, 89,45%]` | 77,8 / 84,7 |
| `C3a` | Hybrid + Rerank (`max_length=1024`, `cand=15`) | 67/67 (100,0%) `[94,58%, 100,0%]` | 67/67 (100,0%) `[94,58%, 100,0%]` | **64/67 (95,52%)** `[87,64%, 98,47%]` | 618,2 / 760,4 |
| `C3b` | Hybrid + Rerank (`max_length=2048`*, `cand=15`) | 67/67 (100,0%) `[94,58%, 100,0%]` | 67/67 (100,0%) `[94,58%, 100,0%]` | **65/67 (97,01%)** `[89,75%, 99,18%]` | 1.057,4 / 1.663,5 |

- *`max_length=2048` được chọn sau khi đã thấy lỗi `FH15` trên tập `dev` (xem [`docs/DECISIONS.md`](docs/DECISIONS.md)).*
- **McNemar chính xác (`C2` vs `C3b` trên `Val@8`, `dev`)**: `b = 2`, `c = 12`, **`p = 0,012939`** (**có ý nghĩa thống kê** ở mức `α = 0,05` trên `dev`).

### 3.3. So sánh đầu cuối `C3b` (RAG) vs `C4` (RAG + Fact Store) trên 94 câu **`dev`** (kho 8 PDF / 1.357 chunks)

| Cấu hình (`dev`, n = 94) | Pass (95% Wilson CI) | Value Correct (95% Wilson CI) | False Refusal (95% CI) | False Accept (95% CI) | Route (`fact_store` / `rag`) | Độ trễ `p50 / p95` (ms)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3b`** (`RAG_FACT_STORE=off`) | **89/94 (94,68%)** `[88,15%, 97,71%]` | **62/67 (92,54%)** `[83,69%, 96,77%]` | 4/67 (5,97%) `[2,35%, 14,37%]` | **0/27 (0,0%)** `[0,0%, 12,46%]` | 0 / 94 | 980,4 / 3.815,3 |
| **`C4`** (`RAG_FACT_STORE=on`) | **93/94 (98,94%)** `[94,22%, 99,81%]` | **66/67 (98,51%)** `[92,02%, 99,74%]` | **0/67 (0,0%)** `[0,0%, 5,42%]` | **0/27 (0,0%)** `[0,0%, 12,46%]` | **49 / 45** | **18,4 / 1.349,7** |

- **McNemar chính xác (`C3b` vs `C4`, `dev`)**: trên cả `Pass` và `Value Correct` đều là `b = 0`, `c = 4` (`+['H12', 'FH01', 'FH02', 'FH15']`), **`p = 0,125`** — **chưa đạt ý nghĩa thống kê** ở mức `α = 0,05` vì cỡ mẫu nhỏ (`n = 94`, cần `c >= 6` khi `b = 0`).
- *Lưu ý độ trễ*: Bảng trên chạy với `RAG_LLM_REPLAY=fallback` (tổng tích lũy `75 / 150` live calls) nên các câu `rag` được replay từ cache nhanh hơn gọi mạng live; độ trễ **Fact Store** là đo trực tiếp (`~11–20 ms`, 0 LLM). Độ trễ **CPU** thực tế không cache xem [`docs/latency_cpu.md`](docs/latency_cpu.md).
- **Bộ kiểm thử đối kháng độc lập (`adversarial-v1.0`, offline verifier)**: `56/56 PASS`, **`0/47` False Accept** — mang tính **bộ test hồi quy** chống tái phát lỗi đã biết của `verify_numbers()`, không phải bảo đảm tổng quát.
- Chi tiết đầy đủ xem [`docs/ablation.md`](docs/ablation.md) và [`docs/fact_store_audit.md`](docs/fact_store_audit.md).

---

## 4. Phương pháp đánh giá & Hạn chế đã biết

Quy trình đánh giá chi tiết (phân tách `dev` vs tập giữ kín, vì sao số `holdout-v1` khác số `dev`) được trình bày trong [`docs/EVALUATION.md`](docs/EVALUATION.md). Các hạn chế thực tế được công bố thẳng thắn:

1. **Nhận diện thực thể bằng thẻ viết tay (`config/entities.yaml`)**: `EntityRegistry` dùng danh sách thẻ/alias viết tay kết hợp metadata chunk và regex, không phải mô hình NER tổng quát; tên viết tắt hoặc doanh nghiệp chưa khai báo có thể bị bỏ sót.
2. **Chỉ thử nghiệm trên BCTC hợp nhất Việt Nam**: kho gồm 8 PDF của 6 doanh nghiệp (chủ yếu BCTC hợp nhất chuẩn VAS theo Thông tư 200/202, kèm 3 trang IFRS của Vinamilk); chưa kiểm định trên BCTC riêng lẻ, ngân hàng/bảo hiểm/chứng khoán hay chuẩn quốc tế khác.
3. **Đáp án chuẩn của tập `dev` (94 câu) do công cụ AI soạn**: không phải tập kiểm định mù từ kiểm toán viên độc lập; đã có bước kiểm chứng đối chiếu PDF và đẳng thức kế toán, nhưng chỉ có giá trị phát triển/hồi quy — **không thay thế tập giữ kín độc lập do con người biên soạn**.
4. **Hạn chế OCR trên PDF bản scan**: 3/8 tệp scan (`FPT IS`, `MWG Q1`, `MWG Q2`) có tỉ lệ parse cấu trúc dưới ngưỡng `90%` (`81,7% – 89,8%`) nên chủ động giữ `fact_store_enabled=false` và rơi về đường RAG; tệp `DMN` đạt `100%` parse (`16/16` đẳng thức PASS) nhưng đã qua hậu xử lý OCR số (`ocr_postprocess.py`) và vẫn còn lỗi dấu/chữ OCR ở tiêu đề trên đường RAG.
5. **Cỡ mẫu nhỏ (`n = 94` trên `dev`)**: khoảng tin cậy Wilson 95% còn rộng và hiệu ứng `+4` câu của `C4` so với `C3b` chưa đủ mạnh để đạt `p < 0,05` (`p = 0,125`).
6. **Nhiễu tự nhiên của LLM ở đường RAG**: khi tắt replay cache và chạy Gemini live lặp lại nhiều lần, vẫn tồn tại dao động nhỏ giữa các lần sinh câu trả lời (`docs/baseline_noise.json`, `docs/fresh24_noise.json`). Đường Fact Store triệt tiêu nhiễu này cho các câu tra cứu/tính toán số liệu thuộc 4 tệp đủ chuẩn.

---

## 5. Chạy đánh giá trên tập câu hỏi độc lập của riêng bạn

Để có con số **giữ kín (held-out)** hoàn toàn khách quan (tác giả mô hình/code không bao giờ nhìn thấy câu hỏi), dùng công cụ [`scripts/run_external_eval.py`](scripts/run_external_eval.py):

- Luôn ép **tắt cache (`RAG_LLM_RECORD=0`, `RAG_LLM_REPLAY=0`)**.
- Chạy lặp `--runs 3` để đo trung bình, khoảng dao động (`min–max`), câu đổi trạng thái (flapping) và **Wilson 95% CI**.
- **Bảo mật dữ liệu giữ kín**: chỉ ghi chỉ số tổng hợp và `case_id` ra báo cáo/stdout, **tuyệt đối không in nội dung câu hỏi**.

```bash
# Ví dụ chạy trên bộ câu hỏi độc lập đặt NGOÀI repo
RAG_FACT_STORE=on RAG_RERANK_MAX_LENGTH=2048 \
.venv/bin/python scripts/run_external_eval.py \
  --questions "$HOME/verifiable-rag-external-eval/my_questions.json" \
  --runs 3 \
  --out "$HOME/verifiable-rag-external-eval/results_c4" \
  --threshold 0.50
```

Định dạng JSON mỗi phần tử câu hỏi gồm: `case_id`, `query`, `expected_sufficient`, `gold_values`, `source_file`, `page`, `category`, `note`.

---

## 6. Vận hành, Bảo mật & Tài liệu liên quan

- **Vận hành an toàn**: `RAG_ENV=production` / `staging` buộc đặt `RAG_API_KEY >= 16 ký tự` (fail-fast lúc khởi động); hỗ trợ `QDRANT_URL` (Qdrant Server) và `REDIS_URL` (Rate Limiter Lua nguyên tử, tự fallback sang in-memory); `X-Request-ID`, log JSON có cấu trúc (`RAG_LOG_FORMAT=json`), xoay vòng `logs/api_calls.jsonl`, Prometheus `GET /metrics` (tùy chọn `RAG_METRICS_TOKEN`).
- **Kiểm tra triển khai & sao lưu**:
  - `.venv/bin/python -m src.ops.deploy_check`
  - `.venv/bin/python -m src.ops.backup_restore backup --output-dir backups`
- **Tài liệu chi tiết**:
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Kiến trúc chi tiết Fact Store + Verifiable RAG
  - [`docs/EVALUATION.md`](docs/EVALUATION.md) — Phương pháp đánh giá, `holdout-v1` vs `dev`, giao thức giữ kín
  - [`docs/ablation.md`](docs/ablation.md) — Kết quả thí nghiệm tháo từng thành phần `C0`–`C4` (`dev`)
  - [`docs/fact_store_audit.md`](docs/fact_store_audit.md) — Kiểm toán dữ kiện, sửa chữa có kiểm chứng & đẳng thức kế toán
  - [`docs/latency_cpu.md`](docs/latency_cpu.md) — Độ trễ CPU của đường Fact Store vs đường RAG
  - [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) — Báo cáo tổng kết các cổng nghiệm thu `A2`–`E`
  - [`LICENSE`](LICENSE) — Giấy phép MIT
