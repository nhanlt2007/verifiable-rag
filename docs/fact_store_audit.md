# Báo cáo Kiểm toán Kho Dữ kiện Có Cấu trúc (`data/facts.db`)

## Tổng quan

- **Tổng tệp kiểm toán**: `8` PDF (`4` tệp text-layer + `4` tệp scan OCR)
- **Tổng bản ghi dữ kiện (`facts`)**: `1496` dòng (trong đó `191` bản ghi có gắn cờ; `91` bản ghi sửa có kiểm chứng mang cờ `repaired_by_identity` = `8` ô OCR đơn + `83` ô từ bảng xoay ngang MWG Q2 p.7–8; **0 bản ghi sửa im lặng, giữ nguyên `raw_line`**)
- **Kiểm tra đẳng thức kế toán (`identity_checks`)**: **130/133 PASS** (`97.7%`), **3 FAIL**
- **Quy tắc dung sai**: `0 VND` tuyệt đối cho báo cáo đơn vị `VND`; dung sai làm tròn `±1.000.000 VND` (`±1 triệu VND`) cho báo cáo đơn vị `Triệu VND` (`bctc-ifrs.pdf` — thực tế toàn bộ 18/18 đẳng thức IFRS đạt sai lệch `0 VND`).
- **Quy ước Vốn chủ sở hữu**: mặc định `Vốn chủ sở hữu` là mã **`400`** (`von_chu_so_huu_tong`); lưu riêng mã **`410`** (`von_chu_so_huu_chi_tiet`) và các cấu phần (công ty mẹ, lợi ích cổ đông không kiểm soát `429`/`500`, nguồn kinh phí `430`).

## 1. Nhóm tệp Text-Layer (có lớp chữ nhúng gốc)

| Tệp PDF | Dòng dữ liệu | Parse được | Tỷ lệ parse | Bản ghi `facts` (gắn cờ) | Tỷ lệ có `period_end` | Đẳng thức PASS/Tổng (FAIL) | `fact_store_enabled` |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf` | 118 | 118 | **100.0%** | 269 (6) | **269/269** (100.0%) | **25/26** (1) | **`true`** |
| `SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf` | 136 | 136 | **100.0%** | 314 (10) | **314/314** (100.0%) | **24/26** (2) | **`true`** |
| `bctc-ifrs.pdf` | 102 | 102 | **100.0%** | 200 (4) | **200/200** (100.0%) | **18/18** (0) | **`true`** |
| `vinamilk_bctc-vas.pdf` | 0 | 0 | N/A (0 bảng BCTC) | 0 (0) | N/A | 0/0 (N/A) | `false` (RAG) |

> **Giải quyết kỳ báo cáo (A2a)**: `ITC` (B01/B03) và `SVC` (B01/B03) đã đọc ngày kỳ trực tiếp từ tiêu đề trên chính trang báo cáo (`Tại ngày 31 tháng 12 năm 2024`, `Tại ngày 30 tháng 09 năm 2024`, `Qúy IV năm 2024`, `Quý 3 năm 2024`) và kế thừa sang trang nối tiếp cùng báo cáo (bỏ qua ngày ký công văn và ngày Thông tư); **không đoán kỳ từ tên tệp**.

## 2. Nhóm tệp Scan OCR (không có lớp chữ gốc / hybrid scan)

| Tệp PDF | Dòng dữ liệu | Parse được | Tỷ lệ parse | Bản ghi `facts` (gắn cờ) | Tỷ lệ có `period_end` | Đẳng thức PASS/Tổng (FAIL) | `fact_store_enabled` |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `BCTC-hop-nhat-2024-1747907886.pdf` | 108 | 97 | **89.8%** | 192 (30) | **192/192** (100.0%) | **15/15** (0) | `false` (RAG) |
| `DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf` | 93 | 93 | **100.0%** | 184 (0) | **184/184** (100.0%) | **16/16** (0) | **`true`** |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | 82 | 67 | **81.7%** | 134 (16) | **134/134** (100.0%) | **12/12** (0) | `false` (RAG) |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | 91 | 76 | **83.5%** | 203 (125) | **203/203** (100.0%) | **20/20** (0) | `false` (RAG) |

> **Chính sách `fact_store_enabled` (Cổng A2c)**: tệp scan chỉ bật `true` khi tỷ lệ parse `≥ 90%` VÀ toàn bộ đẳng thức kiểm được đạt `100% PASS` (`DMN`: `100.0%`, `16/16 PASS` → `true`). Các tệp scan còn lại (`FPT IS` `89.8%`, `MWG Q1` `81.7%`, `MWG Q2` `83.5%`) để `false` để router rơi về đường RAG, không từ chối oan.

## 3. Phân tích nguyên nhân từng loại lỗi (các tệp có tỷ lệ parse < 95%)

### `BCTC-hop-nhat-2024-1747907886.pdf` (Scan OCR — tỷ lệ parse: **89.8%**, `11` dòng lỗi hoàn toàn, `9` dòng lỗi 1 phần cột)

| Loại lỗi (`error_type`) | Số dòng lỗi hoàn toàn | Số dòng lỗi 1 phần | Các trang bị ảnh hưởng | Mô tả nguyên nhân & dòng gốc tiêu biểu |
| :--- | :---: | :---: | :--- | :--- |
| `ocr_corrupted_number` | 3 | 6 | p.7, p.8, p.9, p.10 | Ký tự rác OCR lẫn trong chuỗi số (vd: `ćł`, `Ął`, `šŚ`, `:`, `°`, `Ż`, `¿`) — giữ nguyên không tự sửa số. Ví dụ (p.7): `\| 219 \| Dự phòng phải thu dài hạn khó đòi \| 9(b) \| (171.825.000.000łą \| \|` |
| `merged_multi_value_cell` | 3 | 3 | p.7, p.10 | Nhiều con số hoặc hai cột bị dính vào cùng 1 ô (vd: `225.938.746.851 (302.664.445.477)`, dấu `/`). Ví dụ (p.7): `\| 136 \| Phải thu ngắn hạn khác Dự phòng phải thu ngắn hạn khó đòi \| 8(a) 9(a) \| 225.938....` |
| `merged_multi_code_row` | 4 | 0 | p.10 | Docling/OCR gộp nhiều mã chỉ tiêu vào cùng 1 dòng/ô (vd: `110 112 131 132`, `31 32 33 ...`). Ví dụ (p.10): `\| 22 23 24 dài hạn khác \| \| Tiền chi cho vay, mua các công cụ nợ của đơn vị khác \| 140.9...` |
| `invalid_code_cell` | 1 | 0 | p.10 | Ô mã số chứa chuỗi lạ không khớp mã VAS chuẩn. Ví dụ (p.10): `\| 21 dài hạn khác \| LƯU CHUYỆN TIỀN TỪ HOẠT ĐỘNG ĐAU TƯ Tiền chi để mua sắm, xây dựng TSCĐ...` |

### `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` (Scan OCR — tỷ lệ parse: **81.7%**, `15` dòng lỗi hoàn toàn, `6` dòng lỗi 1 phần cột)

| Loại lỗi (`error_type`) | Số dòng lỗi hoàn toàn | Số dòng lỗi 1 phần | Các trang bị ảnh hưởng | Mô tả nguyên nhân & dòng gốc tiêu biểu |
| :--- | :---: | :---: | :--- | :--- |
| `merged_multi_code_row` | 10 | 0 | p.5, p.7, p.8 | Docling/OCR gộp nhiều mã chỉ tiêu vào cùng 1 dòng/ô (vd: `110 112 131 132`, `31 32 33 ...`). Ví dụ (p.5): `\| 120 123 130 \| Tài sản cố định 1. Tài sản cô định hữu hình \| 6 11 \| (267.331.780.013) 6...` |
| `ocr_corrupted_number` | 1 | 4 | p.5, p.7, p.8 | Ký tự rác OCR lẫn trong chuỗi số (vd: `ćł`, `Ął`, `šŚ`, `:`, `°`, `Ż`, `¿`) — giữ nguyên không tự sửa số. Ví dụ (p.5): `\| 153 \| Nguyên giá \| \| \| 22.028.684.523.096 (204.448.896.920) 664.536.081.09łł 481.240....` |
| `merged_multi_value_cell` | 3 | 2 | p.5, p.6, p.8 | Nhiều con số hoặc hai cột bị dính vào cùng 1 ô (vd: `225.938.746.851 (302.664.445.477)`, dấu `/`). Ví dụ (p.5): `\| \| B. TÀI SẢN DÀI HẠN \| \| \| 23.473.930.964 8.160.899.236.677 \|` |
| `column_count_mismatch` | 1 | 0 | p.9 | Số cột Markdown trong dòng không khớp số cột header bảng. Ví dụ (p.9): `\| (911.100.000) 11.251.588.904.100 (10.626.621.359.930) 624.056.444.170 (2.279.833.703.408)...` |

### `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` (Scan OCR — tỷ lệ parse: **83.5%**, `15` dòng lỗi hoàn toàn, `5` dòng lỗi 1 phần cột)

| Loại lỗi (`error_type`) | Số dòng lỗi hoàn toàn | Số dòng lỗi 1 phần | Các trang bị ảnh hưởng | Mô tả nguyên nhân & dòng gốc tiêu biểu |
| :--- | :---: | :---: | :--- | :--- |
| `merged_multi_code_row` | 8 | 0 | p.5, p.9, p.10 | Docling/OCR gộp nhiều mã chỉ tiêu vào cùng 1 dòng/ô (vd: `110 112 131 132`, `31 32 33 ...`). Ví dụ (p.5): `\| 112 120 123 130 131 135 136 140 141 149 \| Tiên và các khoản tương đương 1. Tiền 2. Các k...` |
| `merged_multi_value_cell` | 7 | 1 | p.5, p.6, p.9 | Nhiều con số hoặc hai cột bị dính vào cùng 1 ô (vd: `225.938.746.851 (302.664.445.477)`, dấu `/`). Ví dụ (p.5): `\| \| V. Tài sản ngắn hạn khác 1. Chi phí trả trước ngắn hạn 2. Thuế GTGT được khấu trừ 3. T...` |
| `ocr_corrupted_number` | 0 | 4 | p.6, p.7, p.9 | Ký tự rác OCR lẫn trong chuỗi số (vd: `ćł`, `Ął`, `šŚ`, `:`, `°`, `Ż`, `¿`) — giữ nguyên không tự sửa số. Ví dụ (p.6): `\| 319 \| 7. Phải trả ngắn hạn khác \| 23 \| 2.943.777.238.180 \| 1.316.566.967.01łł \|` |

## 3.5. Danh sách bản ghi sửa chữa có kiểm chứng (`repaired_by_identity`, giữ nguyên `raw_line`)

- **Sửa ô OCR đơn bằng đẳng thức duy nhất + khớp chữ số đọc được**: `8` bản ghi:

| Tệp PDF | Trang | Báo cáo | Mã số | Kỳ / Cột | Giá trị đã kiểm chứng (`value_vnd`) | Dòng gốc nguyên văn (`raw_line`) |
| :--- | :---: | :---: | :---: | :--- | ---: | :--- |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.8 | `B01` | `400` | `2023-12-31` / `prior` | `1.649.003.432.666` | `\| 400 \| VÓN CHỦ SỞ HỮU \| \| 1.874.970.663.401 \| 1.649.003.432.66ćł \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.9 | `B02` | `01` | `2023-12-31` / `prior` | `6.727.562.017.685` | `\| 01 \| Doanh thu bán hàng và cung cấp dịch vụ \| \| 7.513.770.842.377 \| 6.727.562.017.68šŚ \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.9 | `B02` | `02` | `2024-12-31` / `current` | `12.148.834.494` | `\| 02 \| Các khoản giảm trừ doanh thu \| \| 12.148.834.49Ąął \| 2.556.429.591 \|` |
| `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf` | p.4 | `B01` | `440` | `2024-12-31` / `current` | `4.050.279.135.298` | `\| TỔNG CỘNG NGƯỎN VÓN (440-300+400) \| 440 \| \| 4.050.279.135.29šęš \| 4.150.184.034.76źîš \|` |
| `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf` | p.4 | `B01` | `440` | `2023-12-31` / `prior` | `4.150.184.034.762` | `\| TỔNG CỘNG NGƯỎN VÓN (440-300+400) \| 440 \| \| 4.050.279.135.29šęš \| 4.150.184.034.76źîš \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.7 | `B02` | `52` | `2024-03-31` / `quarter_current` | `8.032.551.439` | `\| 52 \| 17. Chí phí thuế TNDN hoãn lại \| 28.3 \| 8.032.551.43šșîš \| 2.770.561.253 \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.7 | `B02` | `30` | `2024-06-30` / `cumulative_current` | `2.910.057.131.231` | `\| Lợi nhuận thuần từ hoạt động kinh doanh \| 30 \| \| 1.697.652.402.567 \| 2.910.057.131.231ł \| 189.371.325.822 \| 357.798.64...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.8 | `B02` | `62` | `2023-06-30` / `cumulative_prior` | `22.654.617` | `\| Lợi nhuận sau thuế của cổ đông không kiểm soát \| 62 \| \| 107.115.981 \| 643.520.868 \| 8.283.721 \| 22.654.61šź \|` |

- **Bảng scan xoay ngang 90° (`MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` p.7–8)**: render `pypdfium2` + xoay 270° + OCR `ocrmac`, lưu riêng tại `data/facts_repair/mwg_q2_b02_p7_p8_repaired.md` (**không** sửa `chunks.json` hay `qdrant_db`), chấp nhận `83` bản ghi B02 sau khi **16/16 đẳng thức trang PASS (0 VND sai lệch)** — mọi bản ghi đều mang cờ `repaired_by_identity` + `repaired_transposed_ocr`.

## 4. Kiểm chứng riêng FPT IS trang 8 — Mã `400` và `410` (cùng `430`, `440`)

Minh họa quy ước tách biệt mã **`400`** (*Vốn chủ sở hữu tổng = 410 + 430*) và mã **`410`** (*Vốn chủ sở hữu mục I*, chưa gồm mã `430` *Nguồn kinh phí và quỹ khác* = `2.750.000.000 VND`) trên `BCTC-hop-nhat-2024-1747907886.pdf` trang **8**:

| Mã số | Nhãn gốc (`label_raw`) | Nhãn chuẩn (`label_norm`) | Cột (`column_role`) | Kỳ (`period_end`) | Giá trị VND (`value_vnd`) | Cờ (`flags`) | Dòng gốc (`raw_line`) |
| :---: | :--- | :--- | :--- | :---: | ---: | :--- | :--- |
| **`400`** | VÓN CHỦ SỞ HỮU | `von_chu_so_huu_tong` | `current` | `2024-12-31` | `1.874.970.663.401` | — | `\| 400 \| VÓN CHỦ SỞ HỮU \| \| 1.874.970.663.401 \| 1.649.003.432.66ćł \|` |
| **`400`** | VÓN CHỦ SỞ HỮU | `von_chu_so_huu_tong` | `prior` | `2023-12-31` | `1.649.003.432.666` | `repaired_by_identity` | `\| 400 \| VÓN CHỦ SỞ HỮU \| \| 1.874.970.663.401 \| 1.649.003.432.66ćł \|` |
| **`410`** | Vốn chủ sở hữu | `von_chu_so_huu_chi_tiet` | `current` | `2024-12-31` | `1.872.220.663.401` | — | `\| 410 \| Vốn chủ sở hữu \| \| 1.872.220.663.401 \| 1.646.253.432.666 \|` |
| **`410`** | Vốn chủ sở hữu | `von_chu_so_huu_chi_tiet` | `prior` | `2023-12-31` | `1.646.253.432.666` | — | `\| 410 \| Vốn chủ sở hữu \| \| 1.872.220.663.401 \| 1.646.253.432.666 \|` |
| **`430`** | Nguồn kinh phí và quỹ khác | `nguon_kinh_phi_va_quy_khac` | `current` | `2024-12-31` | `2.750.000.000` | — | `\| 430 \| Nguồn kinh phí và quỹ khác \| \| 2.750.000.000 \| 2.750.000.000 \|` |
| **`430`** | Nguồn kinh phí và quỹ khác | `nguon_kinh_phi_va_quy_khac` | `prior` | `2023-12-31` | `2.750.000.000` | — | `\| 430 \| Nguồn kinh phí và quỹ khác \| \| 2.750.000.000 \| 2.750.000.000 \|` |
| **`440`** | TỔNG NGUỒN VÓN | `tong_cong_nguon_von` | `current` | `2024-12-31` | `NULL` | `ocr_corrupted_number` | `\| 440 \| TỔNG NGUỒN VÓN \| \| 6.881.598.771:220 \| 6.392.256.006.280 \|` |
| **`440`** | TỔNG NGUỒN VÓN | `tong_cong_nguon_von` | `prior` | `2023-12-31` | `6.392.256.006.280` | — | `\| 440 \| TỔNG NGUỒN VÓN \| \| 6.881.598.771:220 \| 6.392.256.006.280 \|` |

## 5. Chi tiết từng vi phạm đẳng thức kế toán (3 vi phạm)

### 5.1. `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf` — `B02` | `2024-12-31` / `cumulative_current` — `b02_60_eq_61_plus_62`

- **Công thức**: `60 = 61 + 62` (dung sai 0 VND)
- **Kỳ vọng vs. Thực tế**: `expected = 34,287,291,181 VND` | `actual = 34,287,291,182 VND` | **`diff = +1 VND`** (dung sai `±0 VND`)
- **Các bản ghi liên quan (đã gắn cờ, giữ nguyên số gốc)**:
  - Trang **p.6** (`ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0029`), mã `60`, giá trị `34.287.291.182`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 18. Lợi nhuận sau thuế TNDN (60 = 50 - 51 - 52) \| 60 \| \| 11.805.866.834 \| 64.428.387.424 \| 34.287.291.182 \| 87.961.741.896 \|`
  - Trang **p.6** (`ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0030`), mã `61`, giá trị `35.805.487.293`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| - Lợi nhuận sau thuế cổ đông Công ty mẹ \| 61 \| \| 12.070.933.919 \| 60.811.476.266 \| 35.805.487.293 \| 78.013.444.745 \|`
  - Trang **p.6** (`ITC_Baocaotaichinh_Q4_2024_Hopnhat_chunk_0031`), mã `62`, giá trị `-1.518.196.112`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| - Lợi nhuận sau thuế cổ đông không kiểm soát \| 62 \| \| (265.067.085) \| 3.616.911.158 \| (1.518.196.112) \| 9.948.297.151 \|`

### 5.2. `SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf` — `B02` | `2023-09-30` / `quarter_prior` — `b02_60_eq_61_plus_62`

- **Công thức**: `60 = 61 + 62` (dung sai 0 VND)
- **Kỳ vọng vs. Thực tế**: `expected = 8,612,078,123 VND` | `actual = 8,612,078,214 VND` | **`diff = +91 VND`** (dung sai `±0 VND`)
- **Các bản ghi liên quan (đã gắn cờ, giữ nguyên số gốc)**:
  - Trang **p.9** (`SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0033`), mã `60`, giá trị `8.612.078.214`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 18. Lợi nhuận sau thuế thu nhập doanh nghiệp (60 = 50 - 51 -52) \| 60 \| \| 25.433.298.130 \| 8.612.078.214 \| 120.019.787.700 \| 33.464.927.659 \|`
  - Trang **p.9** (`SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0034`), mã `61`, giá trị `2.843.928.174`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 19. Lợi nhuận sau thuế của công ty mẹ \| 61 \| \| 6.183.548.746 \| 2.843.928.174 \| 51.840.917.226 \| 11.461.511.208 \|`
  - Trang **p.9** (`SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0034`), mã `62`, giá trị `5.768.149.949`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 20. Lợi nhuận sau thuế của cổ đông không kiểm soát \| 62 \| \| 19.249.749.385 \| 5.768.149.949 \| 68.178.870.474 \| 22.003.416.451 \|`

### 5.3. `SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf` — `B02` | `2024-09-30` / `quarter_current` — `b02_60_eq_61_plus_62`

- **Công thức**: `60 = 61 + 62` (dung sai 0 VND)
- **Kỳ vọng vs. Thực tế**: `expected = 25,433,298,131 VND` | `actual = 25,433,298,130 VND` | **`diff = -1 VND`** (dung sai `±0 VND`)
- **Các bản ghi liên quan (đã gắn cờ, giữ nguyên số gốc)**:
  - Trang **p.9** (`SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0033`), mã `60`, giá trị `25.433.298.130`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 18. Lợi nhuận sau thuế thu nhập doanh nghiệp (60 = 50 - 51 -52) \| 60 \| \| 25.433.298.130 \| 8.612.078.214 \| 120.019.787.700 \| 33.464.927.659 \|`
  - Trang **p.9** (`SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0034`), mã `61`, giá trị `6.183.548.746`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 19. Lợi nhuận sau thuế của công ty mẹ \| 61 \| \| 6.183.548.746 \| 2.843.928.174 \| 51.840.917.226 \| 11.461.511.208 \|`
  - Trang **p.9** (`SVC_Baocaotaichinh_Q3_2024_Hopnhat_chunk_0034`), mã `62`, giá trị `19.249.749.385`, cờ `['identity_violation:b02_60_eq_61_plus_62']` — dòng gốc: `\| 20. Lợi nhuận sau thuế của cổ đông không kiểm soát \| 62 \| \| 19.249.749.385 \| 5.768.149.949 \| 68.178.870.474 \| 22.003.416.451 \|`

## 6. Danh sách bản ghi lỗi ô số (giữ `value_vnd = NULL` & gắn cờ, không sửa số) — 47 bản ghi

| Tệp PDF | Trang | Báo cáo | Mã số | Cột | Cờ lỗi | Dòng gốc (`raw_line`) |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.7 | `B01` | `136` | `current` | `merged_multi_value_cell` | `\| 136 \| Phải thu ngắn hạn khác Dự phòng phải thu ngắn hạn khó đòi \| 8(a) 9(a) \| 225.938.746.851 (302.664.445.477) \| 189.002.600.805 ...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.7 | `B01` | `136` | `prior` | `merged_multi_value_cell` | `\| 136 \| Phải thu ngắn hạn khác Dự phòng phải thu ngắn hạn khó đòi \| 8(a) 9(a) \| 225.938.746.851 (302.664.445.477) \| 189.002.600.805 ...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.7 | `B01` | `219` | `current` | `ocr_corrupted_number` | `\| 219 \| Dự phòng phải thu dài hạn khó đòi \| 9(b) \| (171.825.000.000łą \| \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.7 | `B01` | `240` | `prior` | `ocr_corrupted_number` | `\| 240 \| Tài sản dở dang dài hạn \| \| 30.908.975.873 \| 7.963.528.41ął \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.7 | `B01` | `261` | `prior` | `ocr_corrupted_number` | `\| 261 \| Chi phí trả trước dài hạn \| 11 (b) \| 97.211.383.067 \| 87.952.552.81 \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.8 | `B01` | `312` | `prior` | `ocr_corrupted_number` | `\| 312 \| Người mua trả tiền trước ngắn hạn \| 17 \| 354.816.589.723 \| 463.636.395.885ł \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.8 | `B01` | `321` | `prior` | `ocr_corrupted_number` | `\| 321 \| Dự phòng phải trả ngắn hạn \| 22(a) \| 10.259.519.594 \| 17.370.808.90Ął \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.8 | `B01` | `440` | `current` | `ocr_corrupted_number` | `\| 440 \| TỔNG NGUỒN VÓN \| \| 6.881.598.771:220 \| 6.392.256.006.280 \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.9 | `B02` | `62` | `current` | `ocr_corrupted_number` | `\| 62 \| Cổ đông không kiểm soát \| \| (1.095.702.481) EOD. IS \| 11.407.035 \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `prior` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| Lợi nhuận kể toán trước thuế \| Lợi nhuận kể toán trước thuế \| 111.288.174.377 \| 88.124.563.046 5.559.621.075 \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `current` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| Điều chỉnh cho các khoản: Khẩu hao tài sản cỗ định ("TSCĐ) Các khoàn dự phòng \| Điều chỉnh cho các khoản: Khẩu hao tài sản cỗ định...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `prior` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| Điều chỉnh cho các khoản: Khẩu hao tài sản cỗ định ("TSCĐ) Các khoàn dự phòng \| Điều chỉnh cho các khoản: Khẩu hao tài sản cỗ định...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `current` | `missing_line_code`, `ocr_corrupted_number`, `unmapped_label` | `\| \| \| Lỗ/(lãi) chênh lệch tỷ giá hối đoái do đánh giá lại các \| 1.731.707.74šîŚś \| (561.821.796) (168.423.431.118) \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `prior` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| \| Lỗ/(lãi) chênh lệch tỷ giá hối đoái do đánh giá lại các \| 1.731.707.74šîŚś \| (561.821.796) (168.423.431.118) \|` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `current` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| khoản mục tiền tệ có gốc ngoại tệ Lãi từ hoạt động đầu tư \| khoản mục tiền tệ có gốc ngoại tệ Lãi từ hoạt động đầu tư \| (126.673....` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `11` | `current` | `merged_multi_value_cell` | `\| 11 \| Lợi nhuận từ hoạt động kinh doanh trước những thay đổi vốn lưu động \| Lợi nhuận từ hoạt động kinh doanh trước những thay đổi vố...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `11` | `prior` | `ocr_corrupted_number` | `\| 11 \| Lợi nhuận từ hoạt động kinh doanh trước những thay đổi vốn lưu động \| Lợi nhuận từ hoạt động kinh doanh trước những thay đổi vố...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `25` | `current` | `merged_multi_value_cell` | `\| 25 \| (Tăng)/giảm các khoản phải thu Giảm hàng tôn kho Tăng/(giảm) các khoản phải trả Tiện chi đầu tư góp vốn vào đơn vị khác \| Tiền ...` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `current` | `missing_line_code`, `ocr_corrupted_number`, `unmapped_label` | `\| \| \| \| T I5 [ẩn tên] \| \|` |
| `ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf` | p.8 | `B03` | `34` | `cumulative_prior` | `ocr_corrupted_number` | `\| 4. Tiền chi trả nợ gốc vay \| 34 \| (461.638.858.794) \| (413.313.580.677łł \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.5 | `B01` | `153` | `prior` | `ocr_corrupted_number` | `\| 153 \| Nguyên giá \| \| \| 22.028.684.523.096 (204.448.896.920) 664.536.081.09łł 481.240.961.302 159.821.188.825 \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.5 | `B01` | `200` | `prior` | `code_inferred_from_label`, `merged_multi_value_cell` | `\| \| B. TÀI SẢN DÀI HẠN \| \| \| 23.473.930.964 8.160.899.236.677 \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.5 | `B01` | `223` | `current` | `merged_multi_value_cell` | `\| 223 \| \| 14 \| 90.297.772.827 (22.815.704.442) \| \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.6 | `B01` | `440` | `current` | `merged_multi_value_cell` | `\| 440 \| TỔNG CỘNG NGUÔN VÓN \| \| 63.543.531 169.5982 60.111.237.212.724 \| 63.543.531 169.5982 60.111.237.212.724 \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.6 | `B01` | `440` | `prior` | `merged_multi_value_cell` | `\| 440 \| TỔNG CỘNG NGUÔN VÓN \| \| 63.543.531 169.5982 60.111.237.212.724 \| 63.543.531 169.5982 60.111.237.212.724 \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.7 | `B02` | `70` | `quarter_current` | `ocr_corrupted_number` | `\| 70 \| 21. Lãi cơ bản trên cổ phiếu \| 29 \| ‚880°61Ż \| 15 \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.7 | `B02` | `71` | `quarter_current` | `ocr_corrupted_number` | `\| 71 \| 22. Lãi suy giảm trên cổ phiếu \| 29 \| ¿ 617 \| 15 \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.8 | `B03` | `01` | `quarter_prior` | `ocr_corrupted_number` | `\| 01 \| LƯU CHUYỄN TIỀN TỪ HOẠT ĐỘNG KINH DOANH Lợi nhuận kể toán trước thuế \| \| 1.206.203.265.181 \| 158.966.581.661ł \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.8 | `B03` | `03` | `quarter_current` | `ocr_corrupted_number` | `\| 03 \| Hoàn nhập các khoán dự phòng \| \| 62.882.883.09ąśł \| (52.001.853.088) \|` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.8 | `B03` | `04` | `quarter_current` | `merged_multi_value_cell` | `\| 04 \| Lỗ chênh lệch tỷ giá hồi đoái do đánh giá lại các khoản mục tiền tệ có gốc ngoại tệ \| \| 101.838.393.807 (519.356.600.752) \| (...` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.8 | `B03` | `12` | `quarter_prior` | `merged_multi_value_cell` | `\| 12 \| Giảm chi phí trá trước \| \| 65.416.753.793 \| 76.243.066.094 (270.518.576.762) \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `current` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| V. Tài sản ngắn hạn khác 1. Chi phí trả trước ngắn hạn 2. Thuế GTGT được khấu trừ 3. Thuế và các khoản khác phải thu Nhà nướn II. T...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `229` | `prior` | `merged_multi_value_cell` | `\| 229 \| Nguyên gia Giá trị hao mòn lũy kế 1. Chi phí xây dựng cơ bản \| 13 \| \| 286.632.252.729 460.000.000.000 \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `270` | `current` | `merged_multi_value_cell` | `\| 270 \| \| \| 2.238.802.674 170.269.788.395 \| \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `current` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| IV. Đầu tư tài chính dài hạn 1. Đầu tư vào công ty liên doanh \| 18 6.2 \| 409.735.189.099 239.465.400.704 \| (21.477.537.026) 4.49...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `prior` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| IV. Đầu tư tài chính dài hạn 1. Đầu tư vào công ty liên doanh \| 18 6.2 \| 409.735.189.099 239.465.400.704 \| (21.477.537.026) 4.49...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `current` | `merged_multi_value_cell`, `missing_line_code`, `unmapped_label` | `\| \| \| \| 106.210.361.028 214.871.552.412 \| 101.088.939.200 \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.6 | `B01` | `319` | `prior` | `ocr_corrupted_number` | `\| 319 \| 7. Phải trả ngắn hạn khác \| 23 \| 2.943.777.238.180 \| 1.316.566.967.01łł \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.6 | `B01` | `429` | `current` | `ocr_corrupted_number` | `\| 429 \| 6. Lợi ích cổ đông không kiểm soát \| 25.1 \| 354.529.877.22ął 6300731995 \| 13.401.030.472 \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.6 | `B01` | `440` | `current` | `merged_multi_value_cell` | `\| 440 \| TỔNG CỘNG NGUÔN VÔN \| \| 65.869.825.037.160 / 60:111.237.212.724 CỔ PHẨN \| 65.869.825.037.160 / 60:111.237.212.724 CỔ PHẨN \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.6 | `B01` | `440` | `prior` | `merged_multi_value_cell` | `\| 440 \| TỔNG CỘNG NGUÔN VÔN \| \| 65.869.825.037.160 / 60:111.237.212.724 CỔ PHẨN \| 65.869.825.037.160 / 60:111.237.212.724 CỔ PHẨN \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.7 | `B02` | `22` | `cumulative_prior` | `ocr_corrupted_number` | `\| Chi phí tài chính \| 22 \| 27 \| (293.717.254.558) \| (668.953.020.083) \| (396.875.094.839) \| (692.654.322.784łą \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `03` | `cumulative_current` | `ocr_corrupted_number` | `\| 03 \| Trích lập (hoàn nhập) dự phòng \| \| 73.603.003.09łł \| (89.740.226.100) \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `04` | `cumulative_current` | `merged_multi_value_cell` | `\| 04 \| Lỗ (lãi) chênh lệch tỷ giá hỗi đoái do đánh giá lại các khoản mục tiền tệ có gốc ngoại tệ \| \| 146.624.758.616 (792.512.515.061...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `04` | `cumulative_prior` | `ocr_corrupted_number` | `\| 04 \| Lỗ (lãi) chênh lệch tỷ giá hỗi đoái do đánh giá lại các khoản mục tiền tệ có gốc ngoại tệ \| \| 146.624.758.616 (792.512.515.061...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `09` | `cumulative_current` | `merged_multi_value_cell` | `\| 09 \| lưu động (Tăng) giảm các khoản phải thu \| \| 4.057.747.811.250 (245.357.085.900) \| 1.789.246.161.636 503.209.874.540 \|` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `09` | `cumulative_prior` | `merged_multi_value_cell` | `\| 09 \| lưu động (Tăng) giảm các khoản phải thu \| \| 4.057.747.811.250 (245.357.085.900) \| 1.789.246.161.636 503.209.874.540 \|` |

## 7. Danh sách nhãn / mã chưa ánh xạ (14 mục duy nhất)

| Tệp PDF | Trang | Báo cáo | Mã số | Nhãn gốc (`label_raw`) |
| :--- | :---: | :---: | :---: | :--- |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.7 | `B01` | `—` | `Phải thu theo tiến độ kế hoạch hợp đồng` |
| `BCTC-hop-nhat-2024-1747907886.pdf` | p.10 | `B03` | `—` | `` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.8 | `B03` | `—` | `kiểm soát` |
| `MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf` | p.8 | `B03` | `—` | `và các tài sản dài hạn khác Tiền thu do thanh lý, nhượng bán TSCĐ` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `IV. Đầu tư tài chính dài hạn 1. Đầu tư vào công ty liên doanh` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.5 | `B01` | `—` | `V. Tài sản ngắn hạn khác 1. Chi phí trả trước ngắn hạn 2. Thuế GTGT được khấu trừ 3. Thuế và các khoản khác...` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `—` | `` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.9 | `B03` | `—` | `thể thương mại)` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.10 | `B03` | `—` | `Lưu chuyển tiền thuần (sử dụng vào) từ hoạt động tài chính` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.10 | `B03` | `—` | `Mua lại cổ phiếu của doanh nghiệp đã phát hành` |
| `MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf` | p.10 | `B03` | `—` | `Tiền chi trả nợ gốc vay` |
| `bctc-ifrs.pdf` | p.3 | `IFRS_CF` | `IFRS_CF_UNLABELED_SUBTOTAL` | `(Cộng trước lãi vay & thuế TNDN)` |
