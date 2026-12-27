# Đo độ trễ `rerank` trên CPU (`RAG_DEVICE=cpu`) so với MPS

> **Mục tiêu (Mục 2):** Đo chính xác chi phí thực tế của tầng Cross-Encoder `BAAI/bge-reranker-v2-m3` (`max_length=2048`, `rerank_candidates=30`, FP32) khi ép chạy trên **CPU** (`RAG_DEVICE=cpu` — mô phỏng sát môi trường container Docker không có GPU) trên đúng 20 câu hỏi mẫu của `docs/latency_breakdown.md`, so sánh trực tiếp với **Apple Silicon MPS** (không gọi LLM).

---

## 1. Bảng so sánh CPU vs MPS (20 câu mẫu sau warm-up)

| Tầng | Thiết bị | `p50` (ms) | `p95` (ms) | `mean` (ms) | `min` – `max` (ms) | Hệ số CPU / MPS (`p50` / `p95`) |
|---|---|---:|---:|---:|---:|---:|
| **`rerank`** | **CPU (`RAG_DEVICE=cpu`)** | **24,554.8** | **30,112.0** | **20,842.3** | 2,074.5 – 33,425.9 | **`4.08×` / `4.10×`** |
| **`rerank`** | **MPS (Apple Silicon)** | **6,020.2** | **7,348.4** | **5,082.5** | 537.8 – 7,936.1 | `1.00×` |
| `retrieval` | CPU (`RAG_DEVICE=cpu`) | 82.8 | 112.1 | 88.7 | 71.0 – 118.1 | `0.93×` / `1.00×` |
| `retrieval` | MPS (Apple Silicon) | 88.8 | 112.4 | 90.8 | 64.7 – 117.6 | `1.00×` |
| `retrieval + rerank` | **CPU (`RAG_DEVICE=cpu`)** | **24,631.8** | **30,203.5** | **20,931.0** | 2,146.9 – 33,527.3 | **`4.04×` / `4.05×`** |
| `retrieval + rerank` | **MPS (Apple Silicon)** | **6,093.1** | **7,449.2** | **5,173.3** | 606.1 – 8,036.6 | `1.00×` |

- **Độ nhất quán xếp hạng CPU vs MPS:** Khớp **20/20** thứ tự top-8 `chunk_id`, sai lệch điểm `rerank_score` tối đa chỉ **`0.000002` (`2e-6`)** — hoàn toàn tương đương về mặt nghiệp vụ.
- **Kết luận vận hành (Docker CPU):** Trên container CPU mặc định, chỉ riêng bước `rerank` trước khi gọi LLM đã mất **24.6 giây ở `p50` và 30.1 giây ở `p95`** (đỉnh **33.4 giây** ở `H16`). Đặc biệt, 3 câu bẫy `scope_mismatch=True` (`E01`, `E02`, `H20`) vẫn lãng phí **18.3 – 26.6 giây** trên CPU trước khi bị Tầng 1 từ chối.

---

## 2. Chi tiết từng câu trên 20 mẫu (MPS vs CPU)

| # | `case_id` | Nhóm | `scope_mismatch` | `rerank` MPS (ms) | `rerank` CPU (ms) | CPU / MPS |
|---:|---|---|---:|---:|---:|---:|
| 1 | `D01` | `direct_lookup` | `False` | 541.4 | 2,105.0 | 3.89× |
| 2 | `D06` | `direct_lookup` | `False` | 6,005.9 | 24,544.5 | 4.09× |
| 3 | `D07` | `direct_lookup` | `False` | 5,863.6 | 24,056.0 | 4.10× |
| 4 | `D12` | `direct_lookup` | `False` | 6,731.7 | 28,223.2 | 4.19× |
| 5 | `C01` | `cross_period_compare` | `False` | 559.9 | 2,081.6 | 3.72× |
| 6 | `C02` | `cross_period_compare` | `False` | 537.8 | 2,074.5 | 3.86× |
| 7 | `C07` | `cross_period_compare` | `False` | 5,504.1 | 22,842.1 | 4.15× |
| 8 | `E01` | `entity_trap` | **`True`** | 6,034.6 | **24,697.3** | 4.09× |
| 9 | `E02` | `entity_trap` | **`True`** | 4,647.2 | **18,313.5** | 3.94× |
| 10 | `U01` | `unanswerable` | `False` | 6,059.4 | 24,565.2 | 4.05× |
| 11 | `Q01` | `qualitative` | `False` | 4,842.8 | 19,244.7 | 3.97× |
| 12 | `Q05` | `qualitative` | `False` | 5,554.9 | 22,388.3 | 4.03× |
| 13 | `H01` | `direct_lookup` | `False` | 6,560.1 | 26,964.0 | 4.11× |
| 14 | `H03` | `direct_lookup` | `False` | 7,317.4 | 29,937.6 | 4.09× |
| 15 | `H09` | `direct_lookup` | `False` | 1,060.5 | 4,211.6 | 3.97× |
| 16 | `H11` | `period_column` | `False` | 6,325.5 | 26,155.2 | 4.13× |
| 17 | `H14` | `period_column` | `False` | 6,537.3 | 27,131.0 | 4.15× |
| 18 | `H16` | `cross_period_compare` | `False` | 7,936.1 | 33,425.9 | 4.21× |
| 19 | `H20` | `entity_trap` | **`True`** | 6,457.8 | **26,618.3** | 4.12× |
| 20 | `H24` | `unanswerable` | `False` | 6,571.1 | 27,266.8 | 4.15× |

---

## 3. Lệnh tái lập phép đo (Baseline cũ `candidates=30`)

```bash
HF_HUB_OFFLINE=1 RAG_DEVICE=cpu .venv/bin/python src/evaluation/retrieval_snapshot.py \
  --case-ids D01,D06,D07,D12,C01,C02,C07,Q01,Q05,H01,H03,H09,H11,H14,H16,E01,E02,U01,H20,H24
```

---

## 4. So sánh độ trễ CPU thực tế: Đường `fact_store` vs Đường `RAG` (`v4-factstore`, PHA E4)

> Đo trên **CPU (`RAG_DEVICE=cpu`)**, sau warm-up, **0 lời gọi LLM**:
> - **Đường `fact_store`**: đo trọn gói đầu cuối (`FactStoreRouter.route` + tính toán + kiểm chứng provenance) trên toàn bộ **49 câu** được định tuyến qua Fact Store trong 94 câu `dev` (`39` trả lời xác định + `10` từ chối ngoài BCTC).
> - **Đường `RAG` (`v4` hiện hành)**: đo riêng `retrieval + rerank` (**chưa tính độ trễ gọi mạng LLM**) với cấu hình tối ưu hiện tại (`RAG_RERANK_CANDIDATES=15`, `RAG_RERANK_MAX_LENGTH=2048`, `RAG_SKIP_RERANK_ON_SCOPE_MISMATCH=true`, `RAG_RERANK_DTYPE=auto`) trên đúng **20 câu mẫu** ở Mục 1.

| Đường xử lý trên CPU (`RAG_DEVICE=cpu`) | Cỡ mẫu (`n`) | `p50` (ms) | `p95` (ms) | `mean` (ms) | `min` – `max` (ms) | Ghi chú |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`fact_store` — Toàn bộ (trọn gói, 0 LLM)** | **49** | **5,16** | **5,39** | **4,22** | 0,11 – 7,54 | **~2.502× nhanh hơn** `RAG` ở `p50` (`~3.678×` ở `p95`) |
| ↳ `fact_store` — Trả lời xác định (`exact`/`derived`) | 39 | 5,18 | 5,39 | 5,25 | — | Truy vấn SQLite `data/facts.db` + kiểm chứng provenance |
| ↳ `fact_store` — Từ chối ngoài BCTC | 10 | 0,17 | 0,28 | 0,19 | — | Khớp danh mục ngoài BCTC (`config/metric_synonyms.yaml`) |
| **`RAG` (`c=15, len=2048`, bỏ rerank khi lệch phạm vi)** | **20** | **12.912,65** | **19.825,39** | **10.815,32** | 78,76 – 20.552,57 | Giảm ~48% `p50` so với baseline `c=30` (`24.631,8 ms`), **chưa tính LLM** |
| ↳ `RAG` — 17 câu chạy Cross-Encoder | 17 | 13.233,71 | 19.940,21 | 12.709,42 | 2.179,98 – 20.552,57 | Nút thắt chủ yếu vẫn là Cross-Encoder CPU FP32 ở `max_length=2048` |
| ↳ `RAG` — 3 câu lệch phạm vi (`E01`, `E02`, `H20`) | 3 | 79,88 | 86,71 | 82,04 | 78,76 – 87,47 | `rerank_skipped=True` giúp giảm **> 300×** (từ 18,3–26,6 giây xuống ~80 ms) |

- **Kết luận triển khai CPU (ví dụ Hugging Face Spaces / Docker không GPU)**:
  1. Đường **`fact_store`** đạt **`~5,2 ms`** ở `p50` và `p95` trên CPU (0 LLM), hoàn toàn đáp ứng trải nghiệm tức thì cho demo CPU và các truy vấn số liệu chuẩn.
  2. Đường **`RAG`** dù đã giảm gần một nửa độ trễ CPU nhờ cắt `candidates=30 → 15` và bỏ qua rerank khi lệch phạm vi (`~80 ms`), vẫn mất **`12,9 – 19,8 giây`** trên CPU ở `max_length=2048` (chưa tính 1–3 giây gọi LLM). Do đó gói demo CPU tại `deploy/hf_space/` ưu tiên kết quả tính sẵn (`demo/examples.json`) + đường `fact_store` tức thì, và hiển thị rõ `"LLM chưa bật"` khi thiếu API key.
