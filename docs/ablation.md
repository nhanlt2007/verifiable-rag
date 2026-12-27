# Thí nghiệm Tháo Từng Thành Phần — Ablation Study (`dev`, n = 94 câu)

> **Cảnh báo minh bạch (R7)**: Toàn bộ số liệu dưới đây đo trên **tập phát triển (dev)** gồm 94 câu (`data/eval_questions.json` 45 + `data/eval_holdout_25.json` 25 + `data/eval_holdout_fresh.json` 24; `67` câu dương + `27` câu bẫy). Các thành phần truy xuất, `max_length=2048` (chọn sau khi thấy lỗi `FH15`), và từ điển đồng nghĩa đã được thiết kế/tinh chỉnh theo tập này; đây **KHÔNG** phải số đo tổng quát trên tập giữ kín độc lập.

- **Thời điểm chạy**: `2026-12-18T05:27:11.352975+00:00` | **Ngưỡng**: `0.50` | **Replay mode (D3)**: `RAG_LLM_REPLAY=fallback`

## 1. Cấu hình thí nghiệm (D1)

| Mã | Cấu hình | Mô tả |
| :---: | :--- | :--- |
| `C0` | Dense-only | Chỉ tìm kiếm vector Qdrant (`intfloat/multilingual-e5-base`), giữ lọc phạm vi & gộp cùng trang |
| `C1` | BM25-only | Chỉ tìm kiếm từ khóa BM25 tiếng Việt, giữ lọc phạm vi & gộp cùng trang |
| `C2` | Hybrid RRF | Kết hợp Dense + BM25 bằng RRF (`use_rerank=False`), không Cross-Encoder |
| `C3a` | Hybrid + Rerank (`1024`) | `C2` + Cross-Encoder `BAAI/bge-reranker-v2-m3` (`max_length=1024`, `candidates=15`, `dtype=auto`) |
| `C3b` | Hybrid + Rerank (`2048`) | `C2` + Cross-Encoder (`max_length=2048` chọn ở A2c, `candidates=15`, `dtype=auto`) |
| `C4` | `C3b` + Fact Store | `C3b` + định tuyến xác định qua SQLite `data/facts.db` (`RAG_FACT_STORE=on`) |

## 2. Kết quả Truy xuất Ngoại tuyến (`C0` – `C3b`, 0 LLM, 67 câu dương `dev`)

| Cấu hình | `Hit@5` (95% Wilson CI) | `Hit@8` (95% Wilson CI) | `Val@8` (95% Wilson CI) | Độ trễ `p50 / p95` (ms) |
| :---: | :---: | :---: | :---: | :---: |
| `C0_dense` | 65/67 (97.01%) `[89.75%, 99.18%]` | 65/67 (97.01%) `[89.75%, 99.18%]` | **46/67 (68.66%)** `[56.8%, 78.49%]` | 14.89 / 22.25 |
| `C1_bm25` | 65/67 (97.01%) `[89.75%, 99.18%]` | 65/67 (97.01%) `[89.75%, 99.18%]` | **58/67 (86.57%)** `[76.4%, 92.77%]` | 3.64 / 9.75 |
| `C2_hybrid_rrf` | 67/67 (100.0%) `[94.58%, 100.0%]` | 67/67 (100.0%) `[94.58%, 100.0%]` | **55/67 (82.09%)** `[71.25%, 89.45%]` | 77.82 / 84.68 |
| `C3a_rerank_1024` | 67/67 (100.0%) `[94.58%, 100.0%]` | 67/67 (100.0%) `[94.58%, 100.0%]` | **64/67 (95.52%)** `[87.64%, 98.47%]` | 618.18 / 760.43 |
| `C3b_rerank_2048` | 67/67 (100.0%) `[94.58%, 100.0%]` | 67/67 (100.0%) `[94.58%, 100.0%]` | **65/67 (97.01%)** `[89.75%, 99.18%]` | 1057.43 / 1663.47 |

### Phân rã `Val@8` theo nhóm câu hỏi (`dev`)

| Nhóm (`category`) | n | `C0` Dense | `C1` BM25 | `C2` RRF | `C3a` Rerank 1024 | `C3b` Rerank 2048 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `corpus_unseen_calc` | 1 | 1/1 | 1/1 | 0/1 | 1/1 | 1/1 |
| `corpus_unseen_lookup` | 5 | 4/5 | 5/5 | 4/5 | 4/5 | 5/5 |
| `cross_period_compare` | 12 | 6/12 | 6/12 | 7/12 | 12/12 | 12/12 |
| `direct_lookup` | 25 | 18/25 | 24/25 | 21/25 | 25/25 | 25/25 |
| `dmn_comparison_calc` | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `dmn_direct_lookup` | 10 | 7/10 | 8/10 | 9/10 | 8/10 | 8/10 |
| `dmn_negative_lookup` | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| `period_column` | 5 | 2/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| `qualitative` | 7 | 6/7 | 7/7 | 7/7 | 7/7 | 7/7 |

## 3. Kết quả Đầu cuối (`C3b` vs `C4` trên 94 câu `dev`, `RAG_LLM_REPLAY=fallback`)

- Tổng lời gọi Gemini live sử dụng: **`28`** ở lượt hoàn tất này (tích lũy toàn bộ PHA D3: **`75` / 150**, gồm `47` từ các lượt trước đã lưu trong `data/llm_cache/`; phần còn lại dùng replay cache hoặc Fact Store không gọi LLM).

| Cấu hình | Pass (95% Wilson CI) | Value Correct (95% Wilson CI) | False Refusal (95% CI) | False Accept (95% CI) | Route (`fact_store` / `rag`) | Độ trễ `p50 / p95` (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3b`** | **89/94 (94.68%)** `[88.15%, 97.71%]` | **62/67 (92.54%)** `[83.69%, 96.77%]` | 4/67 (5.97%) `[2.35%, 14.37%]` | **0/27** `[0.0%, 12.46%]` | 0 / 94 | **980.4 / 3815.29** |
| **`C4`** | **93/94 (98.94%)** `[94.22%, 99.81%]` | **66/67 (98.51%)** `[92.02%, 99.74%]` | 0/67 (0.0%) `[0.0%, 5.42%]` | **0/27** `[0.0%, 12.46%]` | 49 / 45 | **18.35 / 1349.66** |

> *Lưu ý về độ trễ D3*: vì chạy với `RAG_LLM_REPLAY=fallback` để so sánh cặp công bằng trong ngân sách `<= 150` lời gọi live, độ trễ `p50 / p95` của các câu đi qua đường `rag` đã được rút ngắn khi phát lại từ `data/llm_cache/` (độ trễ `fact_store` là số đo thực `~11–20 ms`, 0 LLM; độ trễ live không cache của đường RAG tham khảo tại `docs/eval_8pdf_5metrics_report.md` và `docs/latency_cpu.md`).

- **Chi tiết 4 câu `C4` vượt `C3b` (`+['H12', 'FH01', 'FH02', 'FH15']`, `-[]`)**:
  - `H12`: `C3b` từ chối nhầm (`misattributed_numbers` trên đường RAG) → `C4` trả lời xác định qua `fact_store` (`15.8 ms`).
  - `FH01`, `FH02`: `C3b` từ chối nhầm (`llm_or_fallback_refused` do lỗi OCR tiêu đề/nhãn DMN p.10) → `C4` trả lời xác định qua `fact_store` (`16.2 ms`).
  - `FH15`: `C3b` truy xuất được trang p.3 nhưng tầng `verify_numbers` chặn (`unverified_numbers`) → `C4` trả lời xác định qua `fact_store` (`16.8 ms`).
  - `C08`: cả `C3b` và `C4` đều chưa khớp (so sánh FPT IS vs MWG — cả 2 tệp scan có `fact_store_enabled=false` nên đều đi qua đường RAG).

## 4. Kiểm định So sánh Cặp McNemar Chính xác (Exact Binomial)

| Cặp so sánh | Chỉ số | n cặp | Cả 2 đúng | Baseline thắng (`b`) | Ứng viên thắng (`c`) | `p-value` (exact 2-sided) | Ý nghĩa thống kê (`p < 0.05`) | Câu thay đổi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `C2` (RRF) vs `C3b` (Rerank 2048) | `val_at_8` | 67 | 53 | 2 | 12 | `0.012939` | **Có** | +['D07', 'D08', 'C03', 'C05', 'C08', 'H03', 'H05', 'H16', 'H19', 'FH04', 'FH14', 'FH16'] / -['FH01', 'FH02'] |
| `C3b` vs `C4` (Fact Store) | `case_pass` | 94 | 89 | 0 | 4 | `0.125` | Không | +['H12', 'FH01', 'FH02', 'FH15'] / -[] |
| `C3b` vs `C4` (Fact Store) | `value_correct` | 67 | 62 | 0 | 4 | `0.125` | Không | +['H12', 'FH01', 'FH02', 'FH15'] / -[] |

## 5. Nhận xét trung thực & Hạn chế (D5)

- **Reranker (`C2` vs `C3b` trên `Val@8`)**: `b=2`, `c=12`, `p=0.012939` — có ý nghĩa thống kê ở mức `α=0.05` trên tập dev.
- **Fact Store (`C3b` vs `C4`)**: trên `Pass` (`b=0`, `c=4`, `p=0.125`) và `Value Correct` (`b=0`, `c=4`, `p=0.125`) — **KHÔNG đạt ý nghĩa thống kê ở mức `α=0.05`** do cỡ mẫu nhỏ (`n=94`, số cặp bất đồng ít); tuy nhiên `C4` giải quyết xác định các lỗi truy xuất `FH01`, `FH02` (và `FH15` không cần phụ thuộc `max_length=2048`), giảm độ trễ `p50` mạnh nhờ bỏ qua rerank+LLM cho 49/94 câu (`39` trả lời xác định + `10` từ chối ngoài BCTC), và giữ **`False Accept = 0`**.
- **Hạn chế bắt buộc phải lưu ý**:
  1. **Tập `dev`, không phải tập giữ kín**: 94 câu này đã được dùng để phát hiện lỗi (`FH01`, `FH02`, `FH15`), chọn `max_length=2048`, và rà soát từ đồng nghĩa.
  2. **Cỡ mẫu nhỏ (`n = 94`, chỉ `67` câu dương và `27` câu bẫy)**: khoảng tin cậy Wilson 95% vẫn rộng (~8–15 điểm % ở các phân nhóm nhỏ), và kiểm định McNemar cần ít nhất `c >= 6` (khi `b = 0`) mới đạt `p < 0.05`.
  3. **Phạm vi dữ liệu hẹp**: chỉ gồm 8 BCTC hợp nhất Việt Nam (trong đó 3 tệp scan dưới 90% parse phải rơi về đường RAG).
  4. **Nhiễu LLM ở đường RAG**: phần câu hỏi rơi về `rag` trong `C3b` và `C4` dùng chung `data/llm_cache/` (`RAG_LLM_REPLAY=fallback`) để so sánh cặp công bằng; khi chạy live nhiều lần không cache vẫn tồn tại dao động nhỏ của LLM.
