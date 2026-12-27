# Nhật ký Quyết định Thiết kế & Cấu hình (`docs/DECISIONS.md`)

Ghi lại mọi quyết định mặc định, đánh đổi kỹ thuật và kết quả thực nghiệm (gắn nhãn `dev` theo R7) trong quá trình nâng cấp nhánh `feat/fact-store`.

---

## 1. PHA A2a — Giải quyết `period_end` từ tiêu đề trên chính trang báo cáo

- **Quy tắc**: Đọc ngày/quý báo cáo trực tiếp từ dòng tiêu đề ngoài bảng của chính trang BCTC (`Tại ngày DD tháng MM năm YYYY`, `Quý III năm YYYY`, `Qúy IV năm YYYY`, `Cho kỳ kế toán 9 tháng kết thúc ngày ...`), kế thừa sang trang nối tiếp cùng loại báo cáo; bỏ qua rõ ràng ngày ban hành Thông tư (`22/12/2014`) và ngày ký công văn (`Ngày 24 tháng 01 năm 2025`, `TP. HCM, ngày 30 tháng 10 năm 2024`). **Tuyệt đối không đoán kỳ từ tên tệp**.
- **Quy ước cột tương đối**:
  - B01: `Số cuối kỳ` = ngày cuối kỳ báo cáo; `Số đầu năm` = `31/12` năm trước (`annual`).
  - B02/B03: cột `Quý này`, `Quý cùng kỳ`, `Lũy kế năm nay`, `Lũy kế cùng kỳ` ánh xạ theo kỳ/quý của trang và năm trước tương ứng.
- **Kết quả (`period_end` trước → sau A2a)**:
  - `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf`: `32.3% (87/269)` → **`100.0% (269/269)`**
  - `SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf`: `28.0% (88/314)` → **`100.0% (314/314)`**
  - Toàn bộ 5 tệp có bảng còn lại (`BCTC-hop-nhat-2024`, `DMN`, `MWG Q1`, `MWG Q2`, `bctc-ifrs`): giữ nguyên **`100.0%`**.

---

## 2. PHA A2b — Sửa chữa bảng scan có kiểm chứng & chính sách `fact_store_enabled`

- **Nguyên tắc không sửa im lặng**:
  1. `ocr_corrupted_number`: chỉ ghi `value_vnd` khi đẳng thức kế toán bắt buộc duy nhất 1 giá trị nguyên **VÀ** mọi chữ số đọc được trong ô gốc trùng khớp theo đúng thứ tự với giá trị đó; luôn gắn cờ `repaired_by_identity` và giữ nguyên `raw_line`. (Minh chứng độ chặt: FPT IS p.8 mã `400` kỳ trước `1.649.003.432.66ćł` → `1.649.003.432.666` được chấp nhận; FPT IS p.8 mã `440` kỳ này `6.881.598.771:220` bị **từ chối sửa** vì chữ số `1` mâu thuẫn với tổng `6.881.598.773.220`.)
  2. `merged_multi_code_row`: chỉ tách khi số mã bằng đúng số giá trị hợp lệ trên mọi cột có dữ liệu và 100% đẳng thức liên quan PASS (`0` dòng trong kho hiện tại thỏa đồng thời 2 điều kiện nên giữ nguyên cờ lỗi).
  3. `transposed_table_ocr` (`MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` p.7–8): render bằng `pypdfium2` (250 DPI), xoay 270°, OCR bằng `ocrmac` (`vi-VT`), lưu riêng tại `data/facts_repair/` (**không** sửa `chunks.json` hay `data/qdrant_db/`). Chấp nhận `83` bản ghi B02 sau khi **16/16 đẳng thức trang PASS (`0 VND` sai lệch)**; mọi bản ghi đều mang cờ `repaired_by_identity` + `repaired_transposed_ocr`.
- **Chính sách `fact_store_enabled` (Cổng A2c)**:
  - Bật `true`: `ITC` (`100.0%`), `SVC` (`100.0%`), `bctc-ifrs` (`100.0%`), `DMN` (`100.0%` parse, `16/16` đẳng thức PASS).
  - Để `false` (rơi về đường RAG, không từ chối do thiếu bản ghi): `BCTC-hop-nhat-2024-1747907886.pdf` (`89.8% < 90%`), `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` (`81.7% < 90%`), `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` (`83.5% < 90%`), và `vinamilk_bctc-vas.pdf` (`0` bảng BCTC chính).
- **Quy tắc dùng bản ghi bị cờ ở PHA B**: Bản ghi có cờ bất kỳ (bao gồm `repaired_by_identity`, `ocr_corrupted_number`, `identity_violation:*`) sẽ **không** trả lời xác định từ Fact Store mà rơi về đường RAG (bảo thủ tối đa, ưu tiên `0 False Accept`).

---

## 3. PHA A2c — Quyết định `RAG_RERANK_MAX_LENGTH` trên 94 câu **dev** (không LLM)

> **Ghi chú minh bạch (R7 & A2c)**: Quyết định `max_length = 2048` được **chọn sau khi đã thấy lỗi `FH15` (dev)** trên tập phát triển 94 câu (`eval_questions` 45 + `eval_holdout_25` 25 + `eval_holdout_fresh` 24).

### 3.1. Tổng hợp 94 câu dev (`dtype=auto`, `rerank_candidates=15`)

| `RAG_RERANK_MAX_LENGTH` | `Hit@5` (dev) | `Hit@8` (dev) | `Val@8` (dev) | Hạng `FH15` p.3 (`chunk_0017`) | MPS rerank `p50 / p95` (94 câu) | CPU rerank `p50 / p95` (20 câu mẫu chuẩn) | CPU rerank (17 câu có chấm điểm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `67/67` (`100.0%`) | `67/67` (`100.0%`) | `64/67` (`95.52%`) | **#11** (`0.022920`, trượt top-8) | `533.0 / 662.3 ms` | `8,110.0 / 9,492.1 ms` | `8,327.2 / 9,661.6 ms` |
| `1536` | `67/67` (`100.0%`) | `67/67` (`100.0%`) | `64/67` (`95.52%`) | **#9** (`0.028550`, trượt top-8) | `772.8 / 1,015.0 ms` | `12,521.9 / 15,876.0 ms` | `12,659.7 / 15,948.0 ms` |
| **`2048`** | **`67/67` (`100.0%`)** | **`67/67` (`100.0%`)** | **`65/67` (`97.01%`)** | **#3 (`0.309307`, vào top-8)** | **`972.5 / 1,561.5 ms`** | **`12,531.2 / 19,802.2 ms`** | **`12,665.4 / 19,874.7 ms`** |

### 3.2. Phân rã theo nhóm câu hỏi trên 94 câu dev (`1024` / `1536` / `2048`)

| Nhóm (`category`) | Số câu dương | `Hit@5` | `Hit@8` | `Val@8` (`1024` / `1536` / `2048`) |
| :--- | :---: | :---: | :---: | :---: |
| `direct_lookup` | 25 | 25/25/25 | 25/25/25 | 25 / 25 / 25 |
| `cross_period_compare` | 12 | 12/12/12 | 12/12/12 | 12 / 12 / 12 |
| `period_column` | 5 | 5/5/5 | 5/5/5 | 5 / 5 / 5 |
| `qualitative` | 7 | 7/7/7 | 7/7/7 | 7 / 7 / 7 |
| `dmn_direct_lookup` | 10 | 10/10/10 | 10/10/10 | 8 / 8 / 8 (`FH01`, `FH02` trượt) |
| `dmn_negative_lookup` | 1 | 1/1/1 | 1/1/1 | 1 / 1 / 1 |
| `dmn_comparison_calc` | 1 | 1/1/1 | 1/1/1 | 1 / 1 / 1 |
| `corpus_unseen_lookup` | 5 | 5/5/5 | 5/5/5 | **4 / 4 / 5** (`FH15` chỉ vào top-8 ở `2048`) |
| `corpus_unseen_calc` | 1 | 1/1/1 | 1/1/1 | 1 / 1 / 1 |

### 3.3. Lựa chọn & phương án bảo toàn R2 đã chốt

- **Giá trị nhỏ nhất thỏa toàn bộ tiêu chí A2c** (`Hit@8` và `Val@8` không giảm, `FH15` vào top-8): **`RAG_RERANK_MAX_LENGTH = 2048`** (*chọn sau khi đã thấy lỗi `FH15` (dev)*).
- **Quyết định bảo toàn R2 tuyệt đối (theo xác nhận người dùng)**:
  - Giữ `DEFAULT_RERANK_MAX_LENGTH = 1024` trong `src/retrieval/hybrid_search.py` và **không** sửa `tests/test_rerank_optimizations.py` (tuân thủ R2 100%).
  - Cấu hình mặc định triển khai `RAG_RERANK_MAX_LENGTH=2048` trong `.env.example`, và dùng `RAG_RERANK_MAX_LENGTH=2048` cho cấu hình **`C3b` / `C4`** ở PHA D (đối chiếu trực tiếp với `C3a = 1024`).

---

## 4. Cờ kích hoạt Fact Store (`RAG_FACT_STORE`)

- Mặc định trong mã nguồn: `RAG_FACT_STORE=off` để bảo toàn tuyệt đối tương thích ngược và R5; đặt `RAG_FACT_STORE=on` để bật định tuyến kho dữ kiện ở PHA B.
