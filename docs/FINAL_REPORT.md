# FINAL REPORT — Verifiable RAG (`v4-factstore`)

- **Ngày hoàn tất**: `2026-12-18`
- **Nhánh phát triển**: `feat/fact-store` (tách từ `feat/production-upgrade` `98022b4`, merge vào `main` `161b327` bằng merge commit)
- **Tag phát hành**: `v4-factstore`
- **Tương thích ngược (R5)**: mọi hành vi Kho dữ kiện nằm sau cờ **`RAG_FACT_STORE=on|off`** (mặc định **`off`**). Khi `off`, kiểm tra `retrieval_snapshot` trên 94 câu `dev` khớp **94/94** thứ tự top-8 `chunk_id` với sai lệch điểm `rerank_score = 0.0` (`<= 1e-4`).

---

## 1. Bảng tổng kết các Cổng nghiệm thu (`PHA A2` – `PHA E`)

| Pha / Cổng | Yêu cầu nghiệm thu chính | Kết quả | Bằng chứng & Ghi chú |
| :---: | :--- | :---: | :--- |
| **PHA 0** | Xác minh GĐ A (`d2840d6..32c33fd`), tạo khung đánh giá độc lập ngoài repo (`R1`) | **PASS** | Đã tạo 2 khung rỗng `pdf_reconcile_8.md` & `my_questions_template.json` ngoài repo; tuyệt đối không đọc/mở lại thư mục này (`R1`). |
| **CỔNG A2** | (a) Text-layer ≥95% parse & ≥95% `period_end`; (b) ≥95% đẳng thức toàn kho PASS; (c) scan ≥90% + đẳng thức PASS mới bật `fact_store_enabled`; (d) mọi số sửa đều có cờ `repaired_by_identity` | **PASS (4/4)** | Text-layer (`ITC`, `SVC`, `bctc-ifrs`): **100%** parse & **100%** `period_end` (0 đoán từ tên file); toàn kho: **130/133 (97,7%)** đẳng thức PASS; bật 4 tệp (`ITC`, `SVC`, `bctc-ifrs`, `DMN`), để `false` (rơi về RAG) cho 3 tệp scan dưới 90% (`FPT IS` 89,8%, `MWG Q1` 81,7%, `MWG Q2` 83,5%) & `vinamilk_bctc-vas`; 100% số sửa mang cờ `repaired_by_identity` (`docs/fact_store_audit.md`). |
| **A2c** | Quyết định `RAG_RERANK_MAX_LENGTH ∈ {1024, 1536, 2048}` trên 94 câu `dev` | **PASS** | Chọn **`2048`** (*chọn sau khi đã thấy lỗi `FH15` trên `dev`*): `Val@8` `64/67 → 65/67`, `FH15` từ hạng `#11 → #3`; cấu hình `.env.example` & `C3b`/`C4` = `2048`, giữ fallback mã `1024` để bảo toàn `R2` (`docs/DECISIONS.md`). |
| **CỔNG B** | (a) Cờ `off`: snapshot trùng 100%; (b) Cờ `on`: mọi câu in-scope trả xác định khớp `gold_values`; (c) 0 câu bẫy bị trả lời xác định (`FA = 0`); (d) ≥40 test offline | **PASS (4/4)** | (a) `94/94` khớp 100%, `max_diff = 0.0`; (b) **`39/39` (100%)** khớp `gold_values` + xác minh provenance B4; (c) **`0/27` False Accept** (`10` ngoài BCTC từ chối xác định, `45` fallback về RAG); (d) giải quyết **3/3** ca trượt truy xuất `dev` (`FH01`, `FH02`, `FH15`); **52** test offline trong `tests/test_factstore_router.py`. |
| **PHA C-SUPPORT** | Script đánh giá tập độc lập ngoài repo (cache=OFF, replay=OFF, Wilson 95% CI, ẩn query) | **PASS** | `scripts/run_external_eval.py` + `tests/test_external_eval_runner.py` (test hoàn toàn bằng `tmp_path`, không chạm file ngoài repo). |
| **CỔNG D** | `C0–C4` trên 94 câu `dev` (`<= 150` live calls), McNemar chính xác + Wilson 95% CI; `C4` không kém `C3b` ở `Value Correct` & `False Accept = 0` | **PASS** | Dùng tích lũy **`75 / 150`** live calls (`RAG_LLM_REPLAY=fallback`, `--pace-live-sec 4.5`); `C4 Value Correct` = **`66/67 (98,51%)`** vs `C3b` = **`62/67 (92,54%)`**; **`False Accept = 0/27`** ở cả hai; **`False Refusal = 0/67`** ở `C4` (`docs/ablation.md`). |
| **PHA E (E1–E6)** | `README.md`, `ARCHITECTURE.md`, `EVALUATION.md`, `LICENSE`, `.env.example`, `download_corpus.sh`, `deploy/hf_space/`, `demo/examples.json`, `latency_cpu.md`, vệ sinh bí mật & `pytest -W error`, merge `main` + tag `v4-factstore` | **PASS** | `download_corpus.sh --verify` **8/8 OK**; `demo/examples.json` **10 ca tính sẵn (0 LLM)**; `deploy_check` **PASS (0 warnings)**; `detect-secrets 1.5.0` **0 bí mật thật**; `.git = 5.7M`; `ruff check .` **PASS**; **`pytest -W error` 266/266 PASS (0 warnings)**. |

---

## 2. Tổng hợp số liệu thực nghiệm (Tách bạch Giữ kín vs `dev`)

### 2.1. Tập giữ kín lần 1 (`holdout-v1`, mù — 7 PDF / 1.148 chunks)
- **Pass**: `18/25 (72,0%)` | **In-Scope OK**: `12/19 (63,2%)` | **Value Correct**: `11/19 (57,9%)` | **False Accept**: `0/6 (0,0%)`.
- *Lưu ý*: Đây là số mù duy nhất đo trước các vòng sửa lỗi lặp; lý do khác biệt với số `dev` xem [`docs/EVALUATION.md`](EVALUATION.md).

### 2.2. Ablation truy xuất ngoại tuyến (`C0`–`C3b`, **`dev`**, 67 câu dương, 0 LLM)

| Cấu hình (`dev`) | `Hit@5` (95% Wilson CI) | `Hit@8` (95% Wilson CI) | `Val@8` (95% Wilson CI) | Độ trễ MPS `p50 / p95` (ms) |
| :---: | :---: | :---: | :---: | :---: |
| `C0` Dense-only | 65/67 (97,01%) `[89,75%, 99,18%]` | 65/67 (97,01%) `[89,75%, 99,18%]` | **46/67 (68,66%)** `[56,80%, 78,49%]` | 14,9 / 22,3 |
| `C1` BM25-only | 65/67 (97,01%) `[89,75%, 99,18%]` | 65/67 (97,01%) `[89,75%, 99,18%]` | **58/67 (86,57%)** `[76,40%, 92,77%]` | 3,6 / 9,8 |
| `C2` Hybrid RRF | 67/67 (100,0%) `[94,58%, 100,0%]` | 67/67 (100,0%) `[94,58%, 100,0%]` | **55/67 (82,09%)** `[71,25%, 89,45%]` | 77,8 / 84,7 |
| `C3a` Rerank `1024` | 67/67 (100,0%) `[94,58%, 100,0%]` | 67/67 (100,0%) `[94,58%, 100,0%]` | **64/67 (95,52%)** `[87,64%, 98,47%]` | 618,2 / 760,4 |
| `C3b` Rerank `2048` | 67/67 (100,0%) `[94,58%, 100,0%]` | 67/67 (100,0%) `[94,58%, 100,0%]` | **65/67 (97,01%)** `[89,75%, 99,18%]` | 1.057,4 / 1.663,5 |

- **McNemar chính xác (`C2` vs `C3b` trên `Val@8`, `dev`)**: `b = 2`, `c = 12`, **`p = 0,012939`** (**có ý nghĩa thống kê** ở `α = 0,05`).

### 2.3. Đầu cuối `C3b` vs `C4` (`dev`, n = 94 câu, `RAG_LLM_REPLAY=fallback`)

| Cấu hình (`dev`) | Pass (95% CI) | Value Correct (95% CI) | False Refusal (95% CI) | False Accept (95% CI) | Route (`fact_store` / `rag`) | Độ trễ D3 `p50 / p95` (ms)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C3b`** (`off`) | 89/94 (94,68%) `[88,15%, 97,71%]` | 62/67 (92,54%) `[83,69%, 96,77%]` | 4/67 (5,97%) `[2,35%, 14,37%]` | **0/27** `[0,0%, 12,46%]` | 0 / 94 | 980,4 / 3.815,3 |
| **`C4`** (`on`) | **93/94 (98,94%)** `[94,22%, 99,81%]` | **66/67 (98,51%)** `[92,02%, 99,74%]` | **0/67 (0,0%)** `[0,0%, 5,42%]` | **0/27** `[0,0%, 12,46%]` | **49 / 45** | **18,4 / 1.349,7** |

- **McNemar chính xác (`C3b` vs `C4`, `dev`)**: `Pass` và `Value Correct` đều là `b = 0`, `c = 4` (`+['H12', 'FH01', 'FH02', 'FH15']`), **`p = 0,125`** (**không có ý nghĩa thống kê** ở `α = 0,05` do `n` nhỏ).
- **Độ trễ thực tế trên CPU (`RAG_DEVICE=cpu`, 0 LLM — [`docs/latency_cpu.md`](latency_cpu.md))**:
  - Đường **`fact_store`** (`n = 49` trọn gói đầu cuối): **`p50 = 5,16 ms` / `p95 = 5,39 ms`** (`~2.502×` nhanh hơn đường RAG ở `p50`).
  - Đường **`RAG`** (`n = 20`, `c=15, len=2048`, chưa tính mạng LLM): **`p50 = 12.912,65 ms` / `p95 = 19.825,39 ms`** (3 câu lệch phạm vi `rerank_skipped=True` chỉ còn **`79,88 ms`**).

---

## 3. Lịch sử Commit chính trên nhánh `feat/fact-store`

### 3.1. Giai đoạn A — Kho dữ kiện SQLite (`d2840d6` – `32c33fd`)
- `d2840d6` `docs(diag): record offline FH15 rerank max_length 2048 vs 1024 diagnosis`
- `b32a876` `feat(facts): add SQLite facts schema and store API`
- `3a3a970` `feat(facts): add code-set and fuzzy-title statement classifier with page inheritance`
- `4e21d75` `feat(facts): add table header period and column-role parser without guessing`
- `7d336bf` `feat(facts): add config/line_codes.yaml and VAS/IFRS structured fact extractor`
- `a6d0ec2` `feat(facts): add VAS/IFRS accounting identity checks and build data/facts.db`
- `5653fd5` `docs(facts): add audit report generator and docs/fact_store_audit.md`
- `403c730` `test(facts): add offline unit tests for structured fact store`
- `32c33fd` `fix(facts): open SQLite FactStore read-only during audit generation`

### 3.2. Pha A2, B, C-SUPPORT, D & E (`a65a40c` – `E6`)
- `a65a40c` `feat(facts): resolve relative column period_end from statement page headings (A2a)`
- `8bc5d3c` `feat(facts): add identity-verified scan repairs, MWG Q2 rotated OCR, and per-file gate status (A2b)`
- `affe2b8` `chore(eval): record A2c rerank max_length=2048 decision preserving R2`
- `f1bb470` `feat(factstore): add config/metric_synonyms.yaml with Vietnamese synonyms, ambiguity, and non-BCTC metrics (B1)`
- `6c3dd3e` `feat(factstore): add deterministic query parser, calculator, router, and provenance verifier (B2, B4)`
- `aaee687` `feat(pipeline): integrate RAG_FACT_STORE hook and optional provenance fields (B3 intentional exception)`
- `5fc7ec5` `test(factstore): add 52 offline router, calculator, verifier, and Gate B tests (B5)`
- `f0c4d12` `feat(eval): add privacy-safe independent external evaluation runner and tests (Phase C-SUPPORT)`
- `9f4cda6` `docs(ablation): add Phase D ablation runner, D2 retrieval results, and R4 HTTP 503 STOP_REPORT`
- `129b88c` `docs(ablation): record C4 94/94 results and R4 HTTP 429 STOP_REPORT on C3b`
- `0082ea7` `docs(ablation): complete C0-C4 94-dev ablation, McNemar stats, and pass Gate D`
- `770a918` `docs(readme): rewrite README with 5-min quickstart, mermaid architecture, and honest eval results (E1)`
- `125e7f1` `docs(packaging): add ARCHITECTURE.md, EVALUATION.md, MIT LICENSE, and complete .env.example (E2)`
- `f35fc47` `chore(data): add download_corpus.sh with manifest SHA-256 verification and copyright notice (E3)`
- `007c068` `feat(demo): add HF Space packaging, precomputed examples, and Fact Store vs RAG CPU latency (E4)`
- `9e0d5e2` `chore(hygiene): ignore data/facts.db, pass pytest -W error cleanly, and verify secret hygiene (E5)`
- *(commit E6)* `docs(report): add FINAL_REPORT.md with gate summary, risks, and external eval commands (E6)`
- *(merge commit vào `main` + tag `v4-factstore`)*

---

## 4. Rủi ro còn lại & Hạn chế thẳng thắn

1. **Chưa có số đo giữ kín thật trên `v4-factstore`**: toàn bộ 94 câu trong repo đều là `dev`; con số `98,94%` là cận trên lạc quan và có thể giảm khi chạy trên bộ câu hỏi độc lập của người dùng.
2. **Hiệu ứng `C3b → C4` chưa đạt ý nghĩa thống kê (`p = 0,125`)**: cỡ mẫu `dev` nhỏ (`n = 94`, chỉ 4 cặp bất đồng); cần tập giữ kín đủ lớn để kiểm định sức mạnh thống kê thực tế.
3. **3 tệp scan (`FPT IS`, `MWG Q1`, `MWG Q2`) vẫn đi đường RAG**: do tỉ lệ parse cấu trúc dưới 90% (`81,7% – 89,8%`), các câu thuộc 3 tệp này (như `C08` so sánh FPT IS vs MWG) chưa hưởng lợi từ Fact Store và vẫn chịu nhiễu LLM / độ trễ rerank.
4. **Độ trễ Cross-Encoder trên CPU thuần vẫn cao (`12,9 – 19,8 giây` ở `max_length=2048`)**: đường `fact_store` rất nhanh (`5,2 ms` CPU), nhưng câu nào rơi về đường RAG trên máy không có GPU/MPS sẽ mất 13–22 giây tổng cộng.
5. **Phạm vi thực thể & loại báo cáo**: `EntityRegistry` dựa vào thẻ viết tay (`config/entities.yaml`); `metric_synonyms.yaml` và `line_codes.yaml` nhắm BCTC hợp nhất doanh nghiệp phi tài chính theo Thông tư 200/202 (chưa phủ ngân hàng, chứng khoán, bảo hiểm, hay BCTC riêng lẻ).
6. **Phụ thuộc bên ngoài trên đường RAG**: Gemini API vẫn có giới hạn RPM (`HTTP 429`) và gián đoạn ngắn (`HTTP 503`); khóa file ingestion (`fcntl.flock`) chỉ hỗ trợ POSIX (macOS/Linux).
7. **Tái dựng `data/facts.db` sau khi clone**: vì `data/facts.db` đã được đưa vào `.gitignore` (E5), sau khi clone repo mới cần chạy `.venv/bin/python -m src.facts.build_facts` sau khi nạp `chunks.json` để bật chế độ live `RAG_FACT_STORE=on`.

---

## 5. Lệnh chính xác chạy đánh giá trên tập giữ kín độc lập của bạn

> Thay `$HOME/verifiable-rag-external-eval/my_questions.json` bằng đường dẫn tệp câu hỏi độc lập bạn tự soạn. Script tự động ép **tắt cache/replay (`RAG_LLM_RECORD=0`, `RAG_LLM_REPLAY=0`)**, chạy 3 lần đo dao động + Wilson 95% CI, và **không bao giờ in nội dung câu hỏi**.

### Chế độ `C4` (Fact Store + Verifiable RAG — `RAG_FACT_STORE=on`)
```bash
cd verifiable-rag
RAG_FACT_STORE=on RAG_RERANK_MAX_LENGTH=2048 RAG_RERANK_CANDIDATES=15 RAG_RERANK_DTYPE=auto \
.venv/bin/python scripts/run_external_eval.py \
  --questions "$HOME/verifiable-rag-external-eval/my_questions.json" \
  --runs 3 \
  --out "$HOME/verifiable-rag-external-eval/eval_out_c4" \
  --threshold 0.50
```

### Chế độ đối chứng `C3b` (chỉ Verifiable RAG — `RAG_FACT_STORE=off`)
```bash
cd verifiable-rag
RAG_FACT_STORE=off RAG_RERANK_MAX_LENGTH=2048 RAG_RERANK_CANDIDATES=15 RAG_RERANK_DTYPE=auto \
.venv/bin/python scripts/run_external_eval.py \
  --questions "$HOME/verifiable-rag-external-eval/my_questions.json" \
  --runs 3 \
  --out "$HOME/verifiable-rag-external-eval/eval_out_c3b" \
  --threshold 0.50
```
