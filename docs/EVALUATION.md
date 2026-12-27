# Phương pháp Đánh giá & Minh bạch Kết quả (`dev` vs Giữ kín)

Tài liệu giải thích rõ giao thức đánh giá của dự án Verifiable RAG, lý do tồn tại sự chênh lệch giữa con số **giữ kín lần 1 (`18/25 = 72,0%`)** và con số trên **tập phát triển (`dev`, 94 câu)**, cách đọc các kiểm định thống kê, và quy trình tự đánh giá độc lập.

---

## 1. Phân loại các bộ dữ liệu đánh giá (Quy tắc R7)

| Tập dữ liệu | Vị trí | Cỡ mẫu (`+` / `-`) | Vai trò hiện tại | Có từng dùng để tinh chỉnh? |
| :--- | :--- | :---: | :--- | :--- |
| `holdout-v1` *(lần chạy đầu của `eval_holdout_25.json`)* | Lịch sử (`docs/eval_results_holdout_25.json`) | 25 (19 / 6) | **Giữ kín lần 1 (mù)** | **Không** tại thời điểm đo (`18/25 = 72,0%`) |
| `eval_45` | `data/eval_questions.json` | 45 (30 / 15) | **Tập phát triển (`dev`)** | **Có** (từ vòng v1 → v2 → Fact Store) |
| `holdout_25` *(sau v1)* | `data/eval_holdout_25.json` | 25 (19 / 6) | **Tập phát triển (`dev`)** | **Có** (từ sau khi phân tích lỗi holdout-v1) |
| `holdout_fresh_24` | `data/eval_holdout_fresh.json` | 24 (18 / 6) | **Tập phát triển (`dev`)** | **Có** (dùng phát hiện lỗi `FH01`, `FH02`, `FH15` và chọn `max_length=2048`) |
| `adversarial-v1.0` | `data/eval_adversarial.json` | 56 (9 / 47) | **Bộ test hồi quy offline** | **Có** (thiết kế nhắm các ca lỗi đã biết của `verify_numbers`) |
| **Tập giữ kín độc lập của người dùng** | *Ngoài repo* (`$HOME/verifiable-rag-external-eval/`) | Do người dùng tự chọn | **Tập giữ kín thật (held-out)** | **Tuyệt đối không** (tác giả/AI bị cấm đọc hoặc mở thư mục này) |

> **Nguyên tắc kỷ luật**: Một khi đã nhìn lỗi của một tập câu hỏi để sửa code, đổi siêu tham số (`max_length=2048`), hoặc bổ sung từ đồng nghĩa, tập đó **không còn là holdout mù nữa** mà trở thành **`dev`**. Vì vậy toàn bộ 94 câu trong repo (`45 + 25 + 24`) đều bắt buộc gắn nhãn **`dev`**.

---

## 2. Vì sao số giữ kín lần 1 (`18/25 = 72,0%`) khác số `dev` hiện tại (`93/94 = 98,94%`)?

Sự chênh lệch giữa **`72,0%` (`holdout-v1`)** và **`98,94%` (`C4` trên 94 câu `dev`)** đến từ **hai nguồn khác nhau cần tách bạch rõ**:

1. **Cải tiến kỹ thuật có thật và tổng quát hơn**:
   - Chuyển từ regex hardcode sang `EntityRegistry` động (`ITC`, `SVC`, `DMN` không bị sót khi lọc phạm vi).
   - Bổ sung gộp chunk cùng trang ưu tiên dòng tổng cuối bảng (`page_merger.py`), Q4 fallback cho câu hỏi cuối năm, và mở rộng `RAG_RERANK_MAX_LENGTH=2048`.
   - Sửa lỗi tầng `verify_numbers` (so khớp nhãn dòng bảng gốc với chỉ tiêu câu hỏi trước khi kết luận `misattributed`, hỗ trợ số âm ngoặc đơn, cột kỳ và quy đổi đơn vị).
   - Bổ sung **Fact Store xác định (`data/facts.db`)** với kiểm tra đẳng thức kế toán (`130/133` PASS), loại bỏ lỗi OCR tiêu đề và lỗi sinh số của LLM trên 4 tệp đủ chuẩn.

2. **Thiên lệch tối ưu trên tập phát triển (in-sample / dev optimism)**:
   - Ba vòng sửa lỗi sau `holdout-v1` được dẫn hướng trực tiếp bởi các ca lỗi trên chính `eval_holdout_25.json` và `eval_holdout_fresh.json` (ví dụ `FH01`, `FH02`, `FH15`).
   - Từ điển đồng nghĩa (`config/metric_synonyms.yaml`) và cấu hình `max_length=2048` được tinh chỉnh khi đã biết các câu hỏi trong tập 94 câu `dev`.
   - Do đó, con số `98,94%` trên `dev` **là cận trên lạc quan (dev upper bound)**; hiệu năng tổng quát thực tế trên câu hỏi mới chưa thấy sẽ thấp hơn và **chỉ được xác định bằng tập giữ kín độc lập do người dùng tự soạn**.

---

## 3. Thống kê áp dụng trong báo cáo

- **Khoảng tin cậy Wilson 95% (`wilson_ci_95`)**: được dùng thay cho khoảng chuẩn `p ± 1.96*SE` vì cỡ mẫu nhỏ (`n <= 94`) và tỉ lệ gần biên (`0%` hoặc `95–100%`). Ví dụ: `0/27` False Accept có Wilson 95% CI là `[0,0%, 12,46%]` — nhắc nhở rằng `0/27` là tín hiệu an toàn mạnh trên mẫu nhỏ, không đồng nghĩa xác suất lỗi bằng `0%` tuyệt đối.
- **Kiểm định McNemar chính xác 2 phía (`exact binomial`)**: dùng để so sánh cặp hai cấu hình trên cùng tập câu hỏi:
  - `C2` (RRF) vs `C3b` (Rerank `2048`) trên `Val@8` (`n = 67`): `b = 2`, `c = 12`, **`p = 0,012939 < 0,05`** → cải thiện có ý nghĩa thống kê trên `dev`.
  - `C3b` (RAG) vs `C4` (RAG + Fact Store) trên `Pass` (`n = 94`) và `Value Correct` (`n = 67`): `b = 0`, `c = 4`, **`p = 0,125 >= 0,05`** → **chưa đạt ý nghĩa thống kê** ở `α = 0,05` (cần ít nhất `c >= 6` khi `b = 0`), dù cải thiện rõ rệt về độ trễ `p50`, loại bỏ hoàn toàn `False Refusal` (`4/67 → 0/67`) và giữ `False Accept = 0/27`.

---

## 4. Giao thức kiểm thử trên tập giữ kín độc lập

Sử dụng [`scripts/run_external_eval.py`](../scripts/run_external_eval.py) trên bộ câu hỏi do người dùng tự biên soạn đặt ngoài repo:
1. **Không dùng cache/replay**: script cưỡng bức `RAG_LLM_RECORD=0` và `RAG_LLM_REPLAY=0` ở từng lượt chạy.
2. **Đo nhiễu lặp 3 lần (`--runs 3`)**: báo cáo từng lần chạy, trung bình và biên độ dao động (`min–max`), danh sách `case_id` đổi trạng thái giữa các lần (flapping), và breakdown theo `answer_mode` (`fact_store` vs `rag`).
3. **Không rò rỉ dữ liệu đề thi**: báo cáo JSON/Markdown và stdout chỉ ghi `case_id`, nhóm `category`, `guardrail_reason`, và chỉ số tổng hợp — tuyệt đối không in chuỗi `query`.
4. **Đánh giá công bằng hai chế độ**: khuyến nghị chạy cả `RAG_FACT_STORE=off` (`C3b`) và `RAG_FACT_STORE=on` (`C4`) trên cùng bộ câu hỏi giữ kín để đo chính xác đóng góp tổng quát của Fact Store.
