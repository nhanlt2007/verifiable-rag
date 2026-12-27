# Cổng Phát Hành (Release Gate) & Khóa Tái Lập Kết Quả

Tài liệu này quy định tiêu chí nghiệm thu tường minh để phát hành **Verifiable RAG** lên môi trường production và công bố minh bạch cả các tiêu chí **ĐẠT** lẫn các điểm **CHƯA ĐẠT NGƯỠNG MỤC TIÊU**.

Công cụ kiểm tra tự động (chạy thuần ngoại tuyến):

```bash
.venv/bin/python -m src.ops.release_gate
# Hoặc ép toàn bộ Quality Targets thành Hard Blocker:
.venv/bin/python -m src.ops.release_gate --strict-quality
```

---

## 1. Khóa phiên bản & dữ liệu đánh giá (`docs/eval_reproducibility_lock.json`)

Mọi lần đánh giá định lượng đều gắn khóa tái lập gồm `run_id`, timestamp UTC, commit/nhánh/tag Git, tên model (`LLM`, `embedding`, `reranker`), ngưỡng `min_rerank_score`, chữ ký kho (`corpus_signature`, `8 PDF / 1.357 chunks`), và **SHA-256 của từng bộ dữ liệu + tệp báo cáo**.

| Trường khóa | Giá trị đang khóa |
| :--- | :--- |
| `run_id` | `eval8pdf_20261216T164419Z_65bae62_0bf1c6e8` |
| `timestamp_utc` | `2026-12-16T16:44:19.354408+00:00` |
| `eval_git` | `65bae62` (`feat/production-upgrade`) |
| `models` | `gemini-2.5-flash` / `intfloat/multilingual-e5-base` / `BAAI/bge-reranker-v2-m3` |
| `threshold` / `cache` | `min_rerank_score = 0.50`, `cache_disabled = True` |
| `corpus` | **8 PDF / 1.357 chunks** (`corpus_signature = f74bf3eb6f0804e2dc3b8f990291e09e228a8b4890af0e175bd338992c1a2379`) |
| `data/eval_questions.json` (`legacy-v2`, 45 câu) | `sha256: 99f532823726...` |
| `data/eval_holdout_25.json` (`legacy-v2`, 25 câu) | `sha256: 82bc5eb80e97...` |
| `data/eval_holdout_fresh.json` (`holdout-fresh-v1.0`, 24 câu) | `sha256: f344e5533851...` |
| `data/eval_adversarial.json` (`adversarial-v1.0`, 56 ca) | `sha256: 56063110db17...` |

> Nếu bất kỳ tệp dữ liệu đánh giá, tệp báo cáo hay `corpus_signature` nào bị sửa sau khi khóa, `src.ops.release_gate` sẽ trả về `BLOCKED` ngay lập tức.

---

## 2. Tiêu chí Cổng Phát Hành & Trạng thái hiện tại

Trạng thái hiện tại: **`CONDITIONAL_RELEASE`** — **8/8 Hard Blockers PASS** (an toàn tuyệt đối `0 False Accept`, bảo mật, toàn vẹn dữ liệu & tái lập sạch), đồng thời công bố thẳng **4 Quality Target Gaps** chưa đạt ngưỡng mục tiêu.

### 2.1. Hard Blockers (Bắt buộc 100% PASS)

| # | Cổng kiểm tra | Ngưỡng bắt buộc | Thực tế đo được | Kết quả |
| :-: | :--- | :--- | :--- | :-: |
| 1 | Bộ đối kháng độc lập (`adversarial-v1.0`) | `FA == 0` & `FR == 0` | `FA = 0/47`, `FR = 0/9` (`56/56 PASS`) | **PASS** |
| 2 | Đánh giá live 8 PDF (`eval_45` + `holdout_25` + `holdout_fresh_24`) | `FA == 0` trên mọi tập | `FA = 0/27` (`0/15`, `0/6`, `0/6`) | **PASS** |
| 3 | Độ đúng trích dẫn trên câu đã chấp nhận (`citation on answered`) | `== 100.0%` trên mọi tập | `28/28`, `19/19`, `15/15` (`100.0%`) | **PASS** |
| 4 | Đồng bộ `corpus_signature` báo cáo ↔ manifest | Khớp tuyệt đối | `f74bf3eb6f08` == `f74bf3eb6f08` | **PASS** |
| 5 | Đối chiếu 4 lớp PDF nguồn & đẳng thức kế toán DMN | `passed == True` | `1.357/1.357` chunks, `34/34` dòng B01/B02, `12/12` đẳng thức (`±0 VND`) | **PASS** |
| 6 | Toàn vẹn khóa tái lập (`eval_reproducibility_lock.json`) | Đủ metadata & khớp 100% SHA-256 | Khớp 4/4 tập dữ liệu & 3/3 tệp báo cáo | **PASS** |
| 7 | An toàn triển khai (`src.ops.deploy_check`) | RW quyền + `.gitignore` + `0` bí mật | `perm=True`, `gitignore=True`, `secrets=True` | **PASS** |
| 8 | Chất lượng mã & hồi quy CI (`ruff`, `pytest`) | `0` lỗi lint, `100%` test & regression PASS | `ruff check .` sạch; `191/191` pytest PASS (`0` warnings) | **PASS** |

### 2.2. Quality Target Thresholds (Công bố minh bạch các điểm chưa đạt ngưỡng)

| Tập đánh giá | Chỉ số | Ngưỡng mục tiêu | Thực tế đo được | Trạng thái | Nguyên nhân gốc (ghi nhận minh bạch) |
| :--- | :--- | :---: | :---: | :-: | :--- |
| `eval_45` | Retrieval Accuracy | `>= 90.0%` | **30/30 (100.0%)** | **PASS** | — |
| `eval_45` | Numeric Accuracy | `>= 85.0%` | **24/30 (80.0%)** | **GAP (-5.0%)** | 4 câu so sánh (`C01, C04, C06, C08`) nêu đúng 2 số gốc nhưng Gemini không ghi số hiệu chênh lệch tuyệt đối; 2 câu từ chối (`C05, C07`). |
| `eval_45` | False Refusal Rate | `<= 10.0%` | **2/30 (6.7%)** | **PASS** | — |
| `holdout_25` | Retrieval Accuracy | `>= 90.0%` | **19/19 (100.0%)** | **PASS** | — |
| `holdout_25` | Numeric Accuracy | `>= 85.0%` | **17/19 (89.5%)** | **PASS** | — |
| `holdout_25` | False Refusal Rate | `<= 10.0%` | **0/19 (0.0%)** | **PASS** | — |
| `holdout_fresh_24` | Retrieval Accuracy | `>= 85.0%` | **15/18 (83.3%)** | **GAP (-1.7%)** | 2 câu DMN B01/p.10 (`FH01` Tổng TS ngắn hạn, `FH02` Hàng tồn kho) bị lỗi OCR (`BẢNG CÂN ĐÓI`, `Hàng tôn kho`) làm mất phân loại `balance_sheet`; 1 câu ITC B01/p.3 (`FH15` VCSH) bị mất phân loại `balance_sheet` trên trang nối tiếp + gộp 9 chunk làm rớt hạng CE xuống #12 (xem `docs/fresh24_error_analysis.md`). |
| `holdout_fresh_24` | Numeric Accuracy | `>= 85.0%` | **15/18 (83.3%)** | **GAP (-1.7%)** | Hệ quả trực tiếp từ 3 câu chưa đạt truy xuất (`FH01, FH02, FH15`). Mọi câu truy xuất được đều đúng 15/15 số liệu (100%). |
| `holdout_fresh_24` | False Refusal Rate | `<= 10.0%` | **3/18 (16.7%)** | **GAP (+6.7%)** | Hệ thống từ chối an toàn cho `FH01, FH02, FH15` thay vì đoán số liệu (giữ `0/6 False Accept`). |

---

## 3. Quy tắc vận hành bắt buộc trước khi bật traffic production

1. Thiết lập `RAG_ENV=production` và đặt `RAG_API_KEY` ngẫu nhiên tối thiểu 16 ký tự (ứng dụng sẽ từ chối khởi động bằng `SecurityConfigError` nếu thiếu/yếu khóa).
2. Đặt quyền tệp `.env` về `chmod 600 .env`, cấu hình `RAG_METRICS_TOKEN` nếu mở `/metrics`, và chạy `.venv/bin/python -m src.ops.deploy_check`.
3. Tạo snapshot dự phòng định kỳ bằng `.venv/bin/python -m src.ops.backup_restore backup` và kiểm tra bằng `verify` (có thể diễn tập `restore` vào thư mục tạm).
4. Không gán nhãn `RELEASE_APPROVED` cho tới khi 4 Quality Target Gaps ở Mục 2.2 được xử lý và kiểm chứng lại bằng lần chạy live mới kèm khóa tái lập mới.
