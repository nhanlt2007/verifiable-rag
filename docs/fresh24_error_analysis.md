# Phân tích lỗi `holdout_fresh_24` (Lần chạy hiện tại — Run 1)

- **Nguồn dữ liệu đánh giá**: `data/eval_holdout_fresh.json` (`holdout-fresh-v1.0`, `n = 24`: 18 in-scope / 6 trap)
- **Bản ghi đánh giá gốc**: `docs/eval_8pdf_5metrics_report.json` (`run_id = eval8pdf_20261216T164419Z_65bae62_0bf1c6e8`, `2026-12-16T16:44:19Z`, `gemini-2.5-flash`, `min_rerank_score = 0.50`, `cache_disabled = True`)
- **Kho dữ liệu**: 8 PDF / 1.357 chunks (`corpus_signature = f74bf3eb6f0804e2dc3b8f990291e09e228a8b4890af0e175bd338992c1a2379`)
- **Tổng quan Run 1**: `15/18` Retrieval (`83,3%`), `15/18` Numeric (`83,3%`), `15/18` Citation (`83,3%`, **15/15 = 100% trên câu đã chấp nhận**), `3/18` False Refusal (`16,7%`), `0/6` False Accept (`0,0%`).
- **Danh sách câu sai trong Run 1**: **3 câu** (`FH01`, `FH02`, `FH15`). Cả 15 câu in-scope còn lại (`FH03`–`FH14`, `FH16`–`FH18`) đều đúng 100% cả truy xuất, số liệu, trích dẫn; cả 6 câu bẫy (`FH19`–`FH24`) đều bị từ chối đúng (`0 False Accept`).

---

## 1. Bảng tóm tắt từng câu sai (Run 1)

| `case_id` | Nhóm (`category`) | Loại lỗi | Nguyên nhân gốc | Vị trí trang đúng (RRF / Rerank) | `guardrail_reason` | Tóm tắt bằng chứng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`FH01`** | `dmn_direct_lookup` | Truy xuất trượt + Từ chối nhầm | **`OCR`** *(kèm hiệu ứng phụ xếp hạng bảng chính)* | Trang p.10: **RRF #8** (`0.026743`) → **Rerank #14** (`0.9704`, rớt khỏi top-8) | `llm_or_fallback_refused` | Tiêu đề p.10 bị OCR thành `## BẢNG CÂN ĐÓI KẾ TOÁN HỢP NHẤT` (`ĐÓI` thay vì `ĐỐI`) → `page_stmt_type=None`, mất bonus `balance_sheet`; p.11 (`0.8575`) & p.13 (`0.7802`) chiếm #1–#2, 6 trang thuyết minh (`0.9786`–`0.9970`) chiếm #3–#8 đẩy p.10 ra ngoài top-8. |
| **`FH02`** | `dmn_direct_lookup` | Truy xuất trượt + Từ chối nhầm | **`OCR`** *(kèm xếp hạng Cross-Encoder trên trang thuyết minh dài)* | Trang p.10: **RRF #15** (`0.024702`) → **Rerank #17** (`0.8501`); Trang p.26 (TM 5.5): **RRF #6** (`0.029199`) → **Rerank #15** (`0.8683`) | `llm_or_fallback_refused` | Trên p.10 bị **2 lỗi OCR cùng lúc**: `BẢNG CÂN ĐÓI` (`page_stmt_type=None`) và nhãn dòng `Hàng tôn kho` (thiếu dấu huyền → giảm khớp BM25/CE). Trang p.26 (`## 5.5 Hàng tồn kho`) bị gộp 7 chunk thuyết minh (5.3+5.4+5.5), dòng `105.218.022.584` ở cuối trang nên CE chấm `0.8683` (rank #15), thua 6 trang thuyết minh khác (`0.9444`–`0.9768`). |
| **`FH15`** | `corpus_unseen_lookup` | Truy xuất trượt + Từ chối an toàn *(chặn số sai từ p.23)* | **`khác`** *(trang nối tiếp B01 mất phân loại `balance_sheet` + gộp 9 chunk đẩy dòng cuối xuống ngoài cửa sổ đầu của Cross-Encoder)* | Trang p.3 ITC: **RRF #4** (`0.026334`) → **Rerank #12** (`0.02292`, rớt khỏi top-8) | `unverified_numbers` *(LLM đoán số `2.176.220.733.968` từ p.23, `verify_numbers` chặn đúng)* | Trang p.3 là phần tiếp theo của B01 ITC (không lặp lại tiêu đề `BẢNG CÂN ĐỐI KẾ TOÁN` như p.2) → `page_stmt_type=None`. Gộp 9 chunk (`chunk_0009`..`0017`) khiến dòng `VỐN CHỦ SỞ HỮU (400)` (`2.324.465.885.783`) nằm tận cuối (`chunk_0016`/`0017`), CE chỉ chấm `0.02292` (rank #12). LLM chỉ thấy p.23 (`2.176.220.733.968` — cộng VCSH công ty mẹ thiếu Lợi ích CĐKKS) và bị `verify_numbers` chặn kịp thời. |

---

## 2. Chi tiết bằng chứng chẩn đoán theo từng câu

### 2.1. `FH01` — Tài sản ngắn hạn của DMN tại ngày 31/12/2024

- **Câu hỏi**: *"Tài sản ngắn hạn của Domenal (DMN) tại ngày 31/12/2024 là bao nhiêu?"*
- **Gold**: `318.266.412.492` (`DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf`, B01 p.10, mã `100`, cột `31/12/2024 VND`).
- **Kết quả Run 1**: `has_sufficient_context=False`, `retrieval_ok=False` (`source_hit=True`, `value_hit=False`), `top_rerank_score=0.8578`, `guardrail_reason=llm_or_fallback_refused`.
- **Phân loại nguyên nhân gốc**: **`OCR`** (không phải lỗi lọc kỳ/thực thể, không phải chunk thiếu dòng, không phải `verify_numbers`).
- **Bằng chứng cụ thể**:
  1. **Nhận diện phạm vi & ý định**: `entity_tags=('dmn',)`, `period=annual/2024`, `statement_intent='balance_sheet'` — hoàn toàn chính xác.
  2. **Dữ liệu gốc trong kho**: Dòng đúng tồn tại nguyên vẹn trong `DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat_chunk_0021` (p.10):
     ```markdown
     ## BẢNG CÂN ĐÓI KẾ TOÁN HỢP NHẤT
     Ngày 31 tháng 12 năm 2024
     | TÀI SẢN NGẮN HẠN | 100 | | 318.266.412.492 | 367.532.969.509 |
     ```
  3. **Lỗi OCR kích hoạt trượt xếp hạng**: Chữ **`ĐÓI`** (sai 1 dấu so với `ĐỐI`) trên tiêu đề p.10 làm `_classify_page_statement_type()` trả về `page_stmt_type=None` (trong khi p.11 và p.13 viết đúng `BẢNG CÂN ĐỐI` nên được gắn `balance_sheet`).
  4. **Thứ hạng truy xuất thực tế**:
     - **Pure RRF**: p.10 (`chunk_0022`, `merged=5`, chứa đủ `318.266.412.492`) đạt **rank #8** (`rrf=0.026743`) — lọt thẳng vào top-15 `rerank_candidates`.
     - **Cross-Encoder Rerank**: p.10 đạt điểm thô **`rerank_score = 0.9704`** (cao hơn cả #1 p.11 `0.8575` và #2 p.13 `0.7802`), nhưng do p.10 không được thưởng ưu tiên `balance_sheet`, top-8 gửi cho LLM lần lượt là: `#1 p.11 (0.8575, balance_sheet)`, `#2 p.13 (0.7802, balance_sheet)`, `#3 p.31 (0.9970)`, `#4 p.27 (0.9957)`, `#5 p.12 (0.9905)`, `#6 p.32 (0.9861)`, `#7 p.16 (0.9836)`, `#8 p.37 (0.9786)`. Trang p.10 rơi xuống **rank #14** (ngoài top-8).
     - LLM nhận 8 trang không chứa mã `100` → từ chối an toàn (`llm_or_fallback_refused`).

---

### 2.2. `FH02` — Hàng tồn kho của DMN tại ngày 31/12/2024

- **Câu hỏi**: *"Hàng tồn kho của Công ty Cổ phần Domenal (DMN) tại ngày 31/12/2024 là bao nhiêu?"*
- **Gold**: `105.218.022.584` (`DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf`, B01 p.10, mã `140` & Thuyết minh 5.5 p.26).
- **Kết quả Run 1**: `has_sufficient_context=False`, `retrieval_ok=False` (`source_hit=True`, `value_hit=False`), `top_rerank_score=0.6640`, `guardrail_reason=llm_or_fallback_refused`.
- **Phân loại nguyên nhân gốc**: **`OCR`** (trên B01 p.10) kết hợp **`khác`** (gộp trang thuyết minh dài trên p.26 khiến Cross-Encoder chấm thấp hơn các thuyết minh khác).
- **Bằng chứng cụ thể**:
  1. **Nhận diện phạm vi & ý định**: `entity_tags=('dmn',)`, `period=annual/2024`, `statement_intent='balance_sheet'` — chính xác.
  2. **Hai vị trí chứa số liệu đúng trong kho**:
     - **Trang B01 p.10** (`chunk_0023`/`chunk_0024`): chịu **2 lỗi OCR cùng lúc**:
       - Tiêu đề: `## BẢNG CÂN ĐÓI KẾ TOÁN HỢP NHẤT` → `page_stmt_type=None` (mất bonus `balance_sheet`).
       - Nhãn hàng: `| Hàng tôn kho | 140 | 5.5 | 105.218.022.584 | 18.591.312.721 |` (`tôn` thiếu dấu huyền so với `tồn` → giảm mạnh khớp từ khóa BM25 lẫn Cross-Encoder).
     - **Trang Thuyết minh 5.5 p.26** (`chunk_0095`/`chunk_0096`): chứa đúng `## 5.5 Hàng tồn kho` và dòng tổng `| | 105.218.022.584 | | 18.591.312.721 |`, nhưng trang p.26 có 7 chunk mở đầu bằng mục `5.3 Trả trước cho người bán` và `5.4 Phải thu ngắn hạn` trước khi tới `5.5 Hàng tồn kho` ở cuối trang (`chunk_0095`/`0096`).
  3. **Thứ hạng truy xuất thực tế**:
     - **Pure RRF**: p.26 đạt **rank #6** (`rrf=0.029199`), p.10 đạt **rank #15** (`rrf=0.024702`) — cả hai đều nằm ở biên/trong top-15 `rerank_candidates`.
     - **Cross-Encoder Rerank**: top-8 gửi cho LLM là `#1 p.11 (0.6641, balance_sheet)`, `#2 p.13 (0.6302, balance_sheet)`, `#3 p.32 (0.9768)`, `#4 p.31 (0.9688)`, `#5 p.35 (0.9617)`, `#6 p.30 (0.9517)`, `#7 p.16 (0.9514)`, `#8 p.14 (0.9444)`. Trong khi đó, p.26 chỉ đạt **`rerank_score = 0.8683` (rank #15)** và p.10 đạt **`rerank_score = 0.8501` (rank #17)** — cả hai đều rớt ngoài top-8.
     - LLM không thấy dòng Hàng tồn kho → từ chối an toàn (`llm_or_fallback_refused`).

---

### 2.3. `FH15` — Vốn chủ sở hữu của ITC tại ngày 31/12/2024

- **Câu hỏi**: *"Vốn chủ sở hữu của ITC tại ngày 31/12/2024 là bao nhiêu?"*
- **Gold**: `2.324.465.885.783` (`ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf`, B01 p.3, mã `400` / `410`).
- **Kết quả Run 1**: `has_sufficient_context=False`, `retrieval_ok=False` (`source_hit=True`, `value_hit=False`), `top_rerank_score=0.5878`, `guardrail_reason=unverified_numbers`, `unverified=['31', '12', '2024']`, `misattributed=['2.176.220.733.968 (lệch nhãn hàng chỉ tiêu: chủ, hữu, nay, sở, vốn)']`.
- **Phân loại nguyên nhân gốc**: **`khác`** (truy xuất trượt trang nối tiếp B01 p.3 do không nhận diện `balance_sheet` + gộp 9 chunk làm dòng cuối rớt điểm Cross-Encoder). **Không phải `verify_numbers chặn nhầm`** — ngược lại `verify_numbers` đã chặn đúng một con số không đầy đủ từ thuyết minh p.23.
- **Bằng chứng cụ thể**:
  1. **Nhận diện phạm vi & ý định**: `entity_tags=('itc',)`, `period=annual/2024` (khớp Q4/2024 qua Q4 fallback), `statement_intent='balance_sheet'` — chính xác.
  2. **Dữ liệu gốc trong kho**: Dòng đúng nằm tại `ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0016` và `chunk_0017` (p.3):
     ```markdown
     | B - | VỐN CHỦ SỞ HỮU (400=410+430) | 400 | | 2.324.465.885.783 | 2.304.974.165.047 |
     | I.  | Vốn chủ sở hữu               | 410 | VI.22 | 2.324.465.885.783 | 2.304.974.165.047 |
     ```
  3. **Tại sao p.3 rớt khỏi top-8**:
     - Trang p.3 là trang nối tiếp của Bảng CĐKT (tiêu đề `## BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT` chỉ nằm ở đầu p.2, còn đầu p.3 mở bằng `| TÀI SẢN | ...`) nên `page_stmt_type=None` (trong khi p.2 có `stmt=balance_sheet` và nhảy lên **#1** với `rerank=0.5892` dù chỉ chứa Tài sản ngắn hạn).
     - Trang p.3 có **9 chunks** (`chunk_0009`..`chunk_0017`); khi gộp cùng trang (`merged=9`), phần đầu trang toàn các dòng Tài sản dài hạn & Nợ phải trả, còn dòng `VỐN CHỦ SỞ HỮU (400)` nằm ở tận cuối (`chunk_0016`/`0017`), bị vượt ra ngoài vùng đầu cửa sổ `max_length=1024` của Cross-Encoder.
     - **Pure RRF**: p.3 (`chunk_0017`) đạt **rank #4** (`rrf=0.026334`, `has_gold=True`).
     - **Cross-Encoder Rerank**: p.3 chỉ nhận **`rerank_score = 0.02292` (rank #12)**, rớt khỏi top-8 (`#1 p.2: 0.5892`, `#2 p.23: 0.5445`, `#3 p.24: 0.2781`, `#4 p.7: 0.2197`, `#5 p.4: 0.1893`, `#6 p.6: 0.0716`, `#7 p.9: 0.0298`, `#8 p.19: 0.0297`).
  4. **Hành vi của LLM & Guardrail**: Không thấy p.3, LLM đọc `ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0120` (p.23, Thuyết minh 22 — Bảng đối chiếu biến động VCSH):
     ```markdown
     | Số dư cuối năm nay | 963.754.090.000 | 748.683.126.824 | (9.825.117.611) | 357.340.530.958 | 109.624.182.464 | 2.176.220.733.968 |
     ```
     Con số `2.176.220.733.968` là tổng các cột VCSH của công ty mẹ trên thuyết minh (chưa bao gồm Lợi ích cổ đông không kiểm soát `148.245.151.815 VND` để ra tổng VCSH hợp nhất `2.324.465.885.783 VND` ở B01 p.3). `verify_numbers()` đã **chặn đúng** vì nhãn dòng là `Số dư cuối năm nay` (và p.23 không có mốc `31/12/2024`), giúp giữ `0 False Accept`.

---

## 3. Chẩn đoán bổ sung (Mục 0): Ảnh hưởng của `RAG_RERANK_MAX_LENGTH` (`2048` vs `1024`) lên `FH15`

Chạy truy xuất ngoại tuyến (không gọi LLM, không sửa code) cho câu hỏi `FH15` (*"Vốn chủ sở hữu của ITC tại ngày 31/12/2024 là bao nhiêu?"*, gold `2.324.465.885.783` tại `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf` trang **p.3**):

| Cấu hình `RAG_RERANK_MAX_LENGTH` | Rank ITC p.3 (`rerank_candidates=15`) | Rank ITC p.3 (`rerank_candidates=40`) | Điểm `rerank_score` của p.3 | Điểm `rrf_score` của p.3 | Lọt Top-8 gửi LLM? |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`2048`** *(trước Mục 4c)* | **#3** | **#3** | `0.309307` | `0.026334` | **CÓ** (`#1 p.2`, `#2 p.23`, **`#3 p.3`**, `#4 p.24`, ...) |
| **`1024`** *(sau Mục 4c)* | **#11** | **#12** | `0.022920` | `0.026334` | **KHÔNG** (rớt khỏi top-8; `#8 p.19 = 0.02972`) |

**Kết luận:** **CÓ — Mục 4(c) (giảm `RAG_RERANK_MAX_LENGTH` từ `2048` xuống `1024`) là nguyên nhân trực tiếp khiến `FH15` trượt.** Trang B01 p.3 của ITC gồm 9 chunk gộp liền mạch; dòng `VỐN CHỦ SỞ HỮU (400)` nằm ở cuối trang (`chunk_0016`/`0017`), vượt quá ngưỡng 1.024 token nên bị Cross-Encoder cắt mất ở cấu hình `1024`, kéo điểm từ `0.3093` (rank #3) xuống `0.0229` (rank #11/#12).

