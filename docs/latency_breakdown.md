# Phân tích độ trễ theo tầng pipeline (GĐ2 — Đo lường & Đề xuất tối ưu)

> **Phạm vi GĐ2:** Tài liệu này chỉ ghi nhận **kết quả đo thực tế theo từng tầng** (`retrieval`, `rerank`, `llm`, `verify`, `total`) và **đề xuất hướng tối ưu**. **Không có bất kỳ thay đổi tối ưu hóa nào được triển khai** trong GĐ2 (giữ nguyên 100% logic truy xuất, rerank, gọi LLM và guardrail 5 tầng theo bất biến B3).

---

## 1. Phương pháp đo & Minh bạch giới hạn hạn mức Gemini Free-Tier

- **Tập mẫu (20 câu từ tập phát triển 70 câu):**
  - 15 câu trong phạm vi (`expected_sufficient = true`): `D01`, `D06`, `D07`, `D12` (`direct_lookup`), `C01`, `C02`, `C07` (`cross_period_compare`), `Q01`, `Q05` (`qualitative`), `H01`, `H03`, `H09` (`direct_lookup`), `H11`, `H14` (`period_column`), `H16` (`cross_period_compare`).
  - 5 câu bẫy / ngoài phạm vi (`expected_sufficient = false`): `E01`, `E02`, `H20` (`entity_trap`), `U01`, `H24` (`unanswerable`).
  - Trong đó: **16 câu đi qua tầng LLM** (`15 in-scope + U01`) và **4 câu bị từ chối sớm trước LLM** (`E01`, `E02`, `H20`, `H24`).
- **Môi trường đo:** macOS Apple Silicon (PyTorch MPS), Qdrant local `data/qdrant_db/` (`1,148` chunks), embedding `intfloat/multilingual-e5-base`, Cross-Encoder `BAAI/bge-reranker-v2-m3` (`max_length=2048`, `rerank_candidates=30`, `top_k=8`), ngưỡng `min_rerank_score=0.50`, cache tắt.
- **Minh bạch sự cố hạn mức Gemini API (`429 RESOURCE_EXHAUSTED`):**
  - Khi chạy script đo trực tiếp 20 câu với Gemini thật (`2026-12-16 12:22 +07`), hệ thống đo trực tiếp thành công **2 câu đầu** (`D01`, `D06`) rồi chạm giới hạn ngày của gói miễn phí:
    - `429 RESOURCE_EXHAUSTED — GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 500, retryDelay: 9450s` (reset sau ~2 giờ 37 phút).
    - Do GĐ0 (baseline + 2 lượt đo nhiễu), cập nhật nhãn, Cổng 1(d) và GĐ1.5 (Lần 1: 70/70, Lần 2: 70/70, Lần 3 dừng ở 62/70 do quota) đã tiêu thụ hết hạn mức 500 request/ngày.
  - Để **không bịa đặt số liệu `llm`** nhưng vẫn có phép đo chính xác ở trạng thái ổn định (warmed-up, không tính ~10 giây nạp trọng số cold-start):
    1. **Các tầng cục bộ (`retrieval`, `rerank`, `verify`):** Đo **trực tiếp 20/20 câu** trên mã GĐ2 hiện tại qua `StageTimingCollector` (`src/api/metrics.py`) trên `data/qdrant_db` + MPS thật sau warm-up.
    2. **2 mẫu đo trực tiếp Gemini trong GĐ2 (trước khi chạm 429):**
       - `D01` (lần chạy cold-start đầu tiên): `retrieval_cold = 10,167.8 ms`, `rerank = 578.0 ms`, **`llm = 3,466.6 ms`**, `verify = 5.4 ms`, `total = 14,219.9 ms`.
       - `D06` (warm, dính 3 lần retry backoff `3s + 6s + 12s = 21s` do `429`): `retrieval = 251.9 ms`, `rerank = 6,053.4 ms`, `llm = 23,561.1 ms` (~`2,561 ms` xử lý thuần + `21,000 ms` chờ retry), `verify = 6.8 ms`, `total = 29,875.4 ms`.
    3. **Ước lượng tầng `llm` và `total` cho đủ 20 câu (đối chiếu minh bạch với `docs/baseline_before_upgrade.json`):**
       - Vì GĐ2 không đổi logic truy xuất/sinh/guardrail, ta đối chiếu tổng độ trễ Gemini thật của đúng 20 câu đó trong `docs/baseline_before_upgrade.json` (`implied_llm = max(0, baseline_gemini_total - (retrieval + rerank + verify))`).
       - Riêng `D01` là câu #1 của lượt chạy baseline (chịu ~10 giây cold-start tải model nên `baseline_total = 16,628 ms`), vì vậy bảng trạng thái ổn định (*steady-state*) thay bằng giá trị `llm` đo trực tiếp live ở GĐ2 (`3,466.6 ms`). Cả số liệu **thô đối chiếu baseline** và **ổn định (steady-state)** đều được trình bày rõ bên dưới.

---

## 2. Tổng hợp độ trễ theo tầng (`p50`, `p95`, `mean`, tỷ trọng)

> **Lưu ý về độ chính xác phép đo:** Giá trị **`total (steady-state)`** và **`llm (steady-state)`** dưới đây là **số ước tính tổng hợp** (*composite estimate*, ghép tầng cục bộ đo trực tiếp ở GĐ2 với tổng độ trễ Gemini lịch sử ở `docs/baseline_before_upgrade.json`), **không phải số đo đầu cuối trực tiếp trong một lượt chạy live duy nhất** do hạn mức 500 RPD của Gemini Free-Tier.

### A. Toàn bộ 20 câu mẫu (16 câu qua LLM + 4 câu từ chối sớm)

| Tầng (`stage`) | Nguồn đo | Số mẫu | `p50` (ms) | `p95` (ms) | `mean` (ms) | `min` – `max` (ms) | Tỷ trọng mean (steady-state) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`rerank`** | **Đo trực tiếp GĐ2 (MPS)** | **20** | **6,011.9** | **7,284.1** | **5,089.8** | **540.5 – 7,946.7** | **61.1%** |
| **`llm`** *(steady-state)* | Live `D01` + đối chiếu baseline 19 câu | 20 | 3,442.3 | 6,370.3 | 3,135.6 | 0.0 – 7,392.6 | **37.7%** |
| `retrieval` | **Đo trực tiếp GĐ2 (MPS)** | 20 | 93.2 | 120.7 | 98.2 | 66.4 – 200.6 | 1.2% |
| `verify` | **Đo trực tiếp GĐ2 (CPU)** | 16 *(có verify)* | 4.5 | 8.8 | 4.8 | 2.6 – 10.3 | 0.05% |
| **`total`** *(steady-state)* | Tổng hợp (trừ cold-start `D01`) | 20 | **9,267.5** | **13,044.6** | **8,406.4** | 2,250.3 – 13,822.1 | 100% |
| *`total` (baseline thô gồm cold `D01`)* | `docs/baseline_before_upgrade.json` | 20 | *9,538.5* | *13,962.4* | *9,034.0* | *2,250.3 – 16,628.0* | — |

### B. Nhóm 16 câu đi qua tầng LLM (không gồm 4 câu từ chối sớm)

| Tầng (`stage`) | Số mẫu | `p50` (ms) | `p95` (ms) | `mean` (ms) | Tỷ trọng mean |
|---|---:|---:|---:|---:|---:|
| **`rerank`** *(đo trực tiếp GĐ2)* | **16** | **5,927.1** | **7,423.6** | **4,879.4** | **54.8%** |
| **`llm`** *(steady-state)* | **16** | **3,690.4** | **6,585.5** | **3,919.6** | **44.0%** |
| `retrieval` *(đo trực tiếp GĐ2)* | 16 | 93.2 | 136.1 | 98.2 | 1.1% |
| `verify` *(đo trực tiếp GĐ2)* | 16 | 4.5 | 8.8 | 4.8 | 0.05% |
| **`total`** *(steady-state)* | **16** | **9,694.7** | **13,208.3** | **8,901.9** | **100%** |

> **Kết luận tầng chiếm nhiều thời gian nhất:**
> 1. **`rerank` là nút thắt cổ chai số 1**, chiếm **61.1%** độ trễ trung bình toàn tập (`p50 = 6.01s`, `p95 = 7.28s`) và **54.8%** ngay cả trên nhóm có gọi LLM.
> 2. **`llm` (Gemini API) là nút thắt số 2**, chiếm **37.7%** toàn tập (**44.0%** trên nhóm gọi LLM; `p50 ≈ 3.69s`, `p95 ≈ 6.59s` khi không bị rate-limit retry).
> 3. Cộng gộp **`rerank` + `llm` chiếm ~98.8% tổng độ trễ**. Ngược lại, **`retrieval` chỉ ~93 ms (1.2%)** và **guardrail `verify` chỉ ~4.5 ms (0.05%)** — hầu như không đáng kể.

---

## 3. Phân tích nguyên nhân gốc rễ từ dữ liệu từng câu

### Bảng chi tiết 20 câu mẫu

| # | `case_id` | Nhóm | Qua LLM? | `retrieval` (ms) | `rerank` (ms) | `verify` (ms) | `llm` ước lượng / live (ms) | `baseline_total` (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `D01` | `direct_lookup` | Có | 67.0 | 540.5 | 2.8 | **3,466.6** *(live)* | 16,628.0 *(gồm cold-load)* |
| 2 | `D06` | `direct_lookup` | Có | 66.4 | 5,975.2 | 3.1 | 5,321.7 | 11,366.4 |
| 3 | `D07` | `direct_lookup` | Có | 80.2 | 5,879.0 | 5.0 | 3,458.2 | 9,422.4 |
| 4 | `D12` | `direct_lookup` | Có | 101.1 | 6,718.5 | 5.2 | 2,085.4 | 8,910.2 |
| 5 | `C01` | `cross_period_compare` | Có | 80.9 | 559.4 | 5.0 | 1,605.0 | 2,250.3 |
| 6 | `C02` | `cross_period_compare` | Có | 66.8 | 545.2 | 3.2 | 1,636.8 | 2,252.0 |
| 7 | `C07` | `cross_period_compare` | Có | 113.2 | 5,684.4 | 10.3 | 3,927.0 | 9,734.9 |
| 8 | `Q01` | `qualitative` | Có | 200.6 | 4,847.7 | 8.3 | 4,598.0 | 9,654.5 |
| 9 | `Q05` | `qualitative` | Có | 89.4 | 5,592.7 | 4.0 | 3,426.4 | 9,112.5 |
| 10 | `H01` | `direct_lookup` | Có | 113.8 | 6,568.2 | 5.3 | 6,316.5 | 13,003.7 |
| 11 | `H03` | `direct_lookup` | Có | 96.1 | 7,249.2 | 4.1 | 3,914.2 | 11,263.6 |
| 12 | `H09` | `direct_lookup` | Có | 90.4 | 1,087.3 | 3.1 | 1,686.8 | 2,867.6 |
| 13 | `H11` | `period_column` | Có | 114.5 | 6,310.2 | 4.8 | 7,392.6 | 13,822.1 |
| 14 | `H14` | `period_column` | Có | 106.8 | 6,517.6 | 6.3 | 4,430.0 | 11,060.6 |
| 15 | `H16` | `cross_period_compare` | Có | 98.0 | 7,946.7 | 3.8 | 3,319.9 | 11,368.4 |
| 16 | `E01` | `entity_trap` | Không | 83.7 | **6,050.1** | 0.0 | 0.0 | 6,365.2 |
| 17 | `E02` | `entity_trap` | Không | 87.3 | **4,679.2** | 0.0 | 0.0 | 4,885.9 |
| 18 | `U01` | `unanswerable` | Có | 85.8 | 6,048.7 | 2.6 | 6,127.9 | 12,264.9 |
| 19 | `H20` | `entity_trap` | Không | 116.5 | **6,464.6** | 0.0 | 0.0 | 6,806.6 |
| 20 | `H24` | `unanswerable` | Không | 105.8 | **6,531.2** | 0.0 | 0.0 | 7,639.5 |

### 4 phát hiện kỹ thuật quan trọng từ bảng đo

1. **Chênh lệch 10× ở `rerank` giữa tệp nhỏ và tệp lớn:**
   - Các câu truy vấn tệp IFRS nhỏ (`D01`, `C01`, `C02`, `H09` — chỉ 26 chunks trong `bctc-ifrs.pdf`) chỉ mất **`540 – 1,087 ms`** ở bước `rerank`.
   - Các câu trúng báo cáo lớn (`FPT`, `MWG`, `ITC`, `SVC`, `VCB` — 100–250+ chunks) lấp đầy toàn bộ `rerank_candidates = 30` với các đoạn đã gộp cùng trang lên đến `DEFAULT_MAX_MERGED_CHARS = 4,500` ký tự (`src/retrieval/page_merger.py`). Khi chạy Cross-Encoder `BAAI/bge-reranker-v2-m3` (`max_length=2048`, FP32, `src/retrieval/hybrid_search.py#L158-L163`), chi phí attention bậc hai $O(L^2)$ đẩy `rerank` lên **`5.6 – 7.9 giây`**.
2. **Lãng phí 4.7 – 6.5 giây `rerank` cho câu `scope_mismatch=True`:**
   - Trên `E01`, `E02`, `H20`, bộ lọc phạm vi tại `src/retrieval/hybrid_search.py#L935` đã xác định chắc chắn `scope_mismatch = True` (sẽ bị Tầng 1 guardrail từ chối ngay sau đó), nhưng code hiện tại vẫn chạy `_retrieve_and_rerank_subset(..., use_rerank=True, rerank_candidates=30)` rồi bỏ toàn bộ kết quả. Kiểm chứng: `retrieval + rerank` cục bộ (`6,134 / 4,766 / 6,581 ms`) khớp gần như tuyệt đối với `baseline_total` (`6,365 / 4,886 / 6,807 ms`).
3. **Độ trễ đuôi (`p95`) ở tầng `llm` bị khuếch đại khi gặp `429` và khởi tạo client mới mỗi lần gọi:**
   - `_call_gemini()` (`src/generation/llm_clients.py#L165-L168`) khởi tạo `genai.Client(...)` mới cho mỗi request (tốn thiết lập HTTP/TLS pool lặp lại) và bọc thêm vòng retry 6 lần (`3+6+12+24+35 = 80s`) chồng lên `tenacity` nội bộ của SDK `google-genai`, đồng thời retry luôn cả lỗi hết hạn mức ngày (`GenerateRequestsPerDay`) vốn không thể phục hồi sau vài giây.
   - `DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"` chưa truyền `ThinkingConfig` tường minh, có thể tiêu tốn thêm token suy luận không cần thiết cho câu tra cứu trực tiếp.
4. **`retrieval` (~93 ms) và `verify` (~4.5 ms) đã rất nhanh:** không cần ưu tiên tối ưu 2 tầng này trong ngắn hạn.

---

## 4. Đề xuất phương án giảm độ trễ (CHỈ ĐỀ XUẤT — CHƯA TRIỂN KHAI)

Sắp xếp theo thứ tự **tác động lớn nhất / rủi ro hồi quy chất lượng thấp nhất**:

| Ưu tiên | Hạng mục đề xuất | Tầng tác động | Ước lượng giảm độ trễ | Rủi ro với độ chính xác / B3 |
|---|---|---|---|---|
| **P0** | **1. Ngắt sớm (`short-circuit`) bỏ qua Cross-Encoder khi `scope_mismatch=True`** tại `src/retrieval/hybrid_search.py#L959`: trả thẳng top-`k` theo RRF kèm `scope_mismatch=True` mà không chạy `bge-reranker-v2-m3`. | `rerank` (câu ngoài phạm vi) | Giảm từ **`~6,000 ms` xuống `< 100 ms`** (~98%) cho các câu bẫy lệch công ty/kỳ (`E01`, `E02`, `H20`...). | **0%** — Tầng 1 guardrail luôn từ chối khi `scope_mismatch=True`, không phụ thuộc điểm rerank. |
| **P0** | **2. Response & Retrieval Cache (Redis / LRU in-memory) gắn khóa `(corpus_signature, normalized_query, min_rerank_score, top_k)`:** tự động vô hiệu hóa (auto-invalidate) khi `corpus_signature` trong `data/ingest_manifest.json` thay đổi. | `total` (truy vấn lặp lại) | Giảm từ **`~9,200 ms` xuống `< 20 ms`** (~99.8%) cho cache hit. | **0%** — chỉ phục vụ kết quả đã qua đủ 5 tầng guardrail của đúng phiên bản kho hiện tại. |
| **P1** | **3. Tối ưu suy luận Cross-Encoder (`rerank`):** (a) bật `torch.float16` / `bfloat16` trên MPS/CUDA hoặc ONNX Runtime INT8 trên CPU; (b) đánh giá giảm `rerank_candidates` (`30 -> 15–20`) hoặc giới hạn `max_length` (`2048 -> 1024`) kèm bước kiểm định bắt buộc trên tập phát triển 70 câu; (c) chỉ gộp toàn bộ trang (`merge_adjacent_same_page`) cho top-`k` sau rerank hoặc rerank trên bản rút gọn. | `rerank` (toàn bộ truy vấn) | Kỳ vọng giảm `rerank` từ **`~6,000 ms` xuống `~1,200 – 2,200 ms`** (giảm 60–80%). | **Trung bình** — thay đổi điểm/thứ tự rerank nên bắt buộc chạy hồi quy tập phát triển 70 câu (`0 False Accept`). |
| **P1** | **4. Tái sử dụng singleton `genai.Client`, fail-fast lỗi hết quota ngày & tinh chỉnh `ThinkingConfig`:** (a) tái sử dụng kết nối HTTP keep-alive thay vì tạo `genai.Client()` mỗi request; (b) không retry khi phát hiện `GenerateRequestsPerDay` (fail-fast trả 502 trong <1s thay vì treo 80s); (c) thử nghiệm `thinking_budget` nhỏ/0 cho câu `direct_lookup` (kiểm định hồi quy). | `llm` | Giảm **`200 – 1,500 ms`** ở trạng thái ổn định; loại bỏ hẳn đuôi treo `20–80s` khi gặp lỗi quota ngày. | **Thấp** (singleton + fail-fast: 0%; `thinking_budget`: cần kiểm chứng trên 70 câu). |
| **P2** | **5. Giảm kích thước context gửi LLM & SSE Streaming:** (a) chỉ gửi top 4–5 chunk vượt ngưỡng thay vì luôn gửi đủ `top_k=8` (~36K ký tự); (b) hỗ trợ streaming token (chỉ phát sau khi `verify` PASS hoặc phát tiến độ theo tầng qua SSE để cải thiện cảm nhận độ trễ TTFT). | `llm` & UX | Giảm `15–30%` input tokens/độ trễ LLM; cải thiện TTFT rõ rệt cho UI. | **Thấp–Trung bình** — cần đảm bảo không hiển thị số liệu chưa kiểm chứng ra UI trước khi Tầng 5 PASS. |

---

## 5. Lệnh chạy lại toàn bộ 20 câu trực tiếp với Gemini thật sau khi quota reset

Sau khi hạn mức Gemini Free-Tier reset (dự kiến sau `15:00 +07` cùng ngày hoặc khi dùng API key trả phí), có thể chạy lại phép đo live 20/20 câu bằng chính hạ tầng đo của GĐ2 (`StageTimingCollector` trong `src/api/metrics.py`):

```bash
.venv/bin/python -c '
import json, math
from pathlib import Path
from dotenv import load_dotenv
from src.generation.answer_generator import GuardrailConfig, RAGAnswerGenerator

load_dotenv()
cases = [
    ("data/eval_questions.json", cid) for cid in ("D01","D06","D07","D12","C01","C02","C07","Q01","Q05","E01","E02","U01")
] + [
    ("data/eval_holdout_25.json", cid) for cid in ("H01","H03","H09","H11","H14","H16","H20","H24")
]
gen = RAGAnswerGenerator(guardrail_config=GuardrailConfig.from_env().model_copy(update={"min_rerank_score": 0.50}), provider="gemini", require_llm=True)
# Warm-up 1 câu ngoài danh sách đo để tách cold-start
gen.generate("Doanh thu thuần của Vingroup năm 2024 là bao nhiêu?")
by_file = {f: {r["case_id"]: r for r in json.loads(Path(f).read_text())} for f, _ in cases}
rows = []
for f, cid in cases:
    res = gen.generate(by_file[f][cid]["query"])
    rows.append({"case_id": cid, "timings": res.stage_timings_ms})
    print(cid, res.stage_timings_ms, flush=True)
'
```
