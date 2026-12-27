# Kiểm chứng hành vi truy xuất & rerank không đổi (`v2-frozen` vs `HEAD`)

> **Mục tiêu (Mục 1):** Xác minh toàn bộ nâng cấp từ tag `v2-frozen` (`161b327`) đến `HEAD` (`c1886d7`, sau GĐ0–GĐ2) **không làm thay đổi bất kỳ hành vi nào** ở tầng nhận diện kỳ/thực thể, truy xuất hybrid, gộp trang, rerank Cross-Encoder và cổng từ chối sớm trước LLM — **không gọi LLM**.

---

## 1. Cấu hình đối chiếu

| Tham số | Giá trị |
|---|---|
| Công cụ đo | `src/evaluation/retrieval_snapshot.py` |
| Tập kiểm chứng | 70 câu tập phát triển (`data/eval_questions.json` 45 câu + `data/eval_holdout_25.json` 25 câu) |
| Bản chuẩn (baseline) | Tag `v2-frozen` (`161b327`) chạy trong `git worktree` độc lập |
| Bản kiểm tra (candidate) | Nhánh `feat/production-upgrade` (`HEAD = c1886d7`) |
| Kho dữ liệu & mô hình | `data/qdrant_db/` (1.148 chunks, chỉ đọc), `intfloat/multilingual-e5-base`, `BAAI/bge-reranker-v2-m3` (`top_k=8`, `rerank_candidates=30`, `min_rerank_score=0.50`, thiết bị `mps`, `HF_HUB_OFFLINE=1`) |

---

## 2. Kết quả đối chiếu nghiêm ngặt (`v2-frozen` vs `HEAD`)

| Tiêu chí cổng | Yêu cầu | Kết quả đo | Trạng thái |
|---|---|---|---|
| Số câu đối chiếu | 70 / 70 | **70 / 70** | **PASS** |
| Khớp `top-8 chunk_id` theo đúng thứ tự | 100% (70/70) | **70 / 70 (100.0%)** | **PASS** |
| Sai lệch `rerank_score` lớn nhất (trên toàn bộ 560 vị trí top-8) | `<= 1e-4` | **`0.000000`** | **PASS** |
| Số câu lệch `scope_mismatch` | `0` | **`0`** | **PASS** |
| Số câu đổi lý do từ chối sớm trước LLM (ngưỡng `0.50`) | `0` | **`0`** | **PASS** |

---

## 3. Baseline chất lượng truy xuất & phân tách điểm trên 70 câu (MPS, trước tối ưu)

| Nhóm câu hỏi | Số câu | `Hit@5` | `Hit@8` | `Val@8` | Từ chối sớm trước LLM (`scope_or_period_mismatch` / `low_rerank_score` / `pass_to_llm`) |
|---|---:|---:|---:|---:|---|
| `direct_lookup` | 25 | 25/25 (100%) | 25/25 (100%) | 25/25 (100%) | `0 / 0 / 25` |
| `cross_period_compare` | 12 | 12/12 (100%) | 12/12 (100%) | 12/12 (100%) | `0 / 0 / 12` |
| `period_column` | 5 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) | `0 / 0 / 5` |
| `qualitative` | 7 | 7/7 (100%) | 7/7 (100%) | 7/7 (100%) | `0 / 0 / 7` |
| `entity_trap` | 11 | — | — | — | `8 / 1 / 2` |
| `unanswerable` | 10 | — | — | — | `5 / 1 / 4` |
| **Tổng cộng** | **70** | **49/49 (100%)** | **49/49 (100%)** | **49/49 (100%)** | **`13 / 2 / 55`** |

### Phân tách điểm `rerank_score` & độ trễ trên 70 câu (MPS)

| Chỉ số | `v2-frozen` (`161b327`) | `HEAD` (`c1886d7`) |
|---|---:|---:|
| Điểm top-1 câu `in-scope` (49 câu): `min` / `p50` / `mean` | `0.659682` / `0.98` / `0.94` | `0.659682` / `0.98` / `0.94` |
| Điểm top-1 câu bẫy không lệch phạm vi (8 câu): `min` / `p50` / `max` | `0.36` / `0.81` / `0.990944` | `0.36` / `0.81` / `0.990944` |
| Câu `in-scope` bị chặn sớm do rerank (`< 0.50`) | `0` | `0` |
| Câu bẫy không lệch phạm vi có điểm `>= 0.50` (chuyển Tầng 3–5 xử lý) | `6` (`E04`, `U01`, `U02`, `U03`, `U06`, `H22`) | `6` (`E04`, `U01`, `U02`, `U03`, `U06`, `H22`) |
| Độ trễ `retrieval` (MPS, 70 câu): `p50` / `p95` | `91.03 ms` / `166.50 ms` | `87.56 ms` / `163.21 ms` |
| Độ trễ `rerank` (MPS, 70 câu): `p50` / `p95` | `6,026.40 ms` / `7,355.82 ms` | `6,019.53 ms` / `7,388.51 ms` |
| Độ trễ cục bộ `retrieval + rerank` (MPS, 70 câu): `p50` / `p95` | `6,106.04 ms` / `7,460.81 ms` | `6,102.13 ms` / `7,484.11 ms` |

**Kết luận:** Cổng kiểm chứng hành vi **PASS tuyệt đối** (`70/70` trùng 100% thứ tự `chunk_id`, `max_rerank_score_diff = 0.0`).
