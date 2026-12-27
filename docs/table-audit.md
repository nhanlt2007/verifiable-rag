# Đối chiếu dữ liệu mẫu

Bản gốc có 1.357 đoạn từ 8 báo cáo. Bản công khai dùng 367 đoạn ở các trang liên quan và một mục chỉ chứa siêu dữ liệu cho tệp không có bảng chính. Tệp `demo/scan.json` ghi phương thức đọc của từng báo cáo. Bản trích này không thay thế bộ PDF hoặc chỉ mục vector.

Chạy `python -m demo.rebuild` để dựng SQLite tạm từ bảng và chạy kiểm tra. So sánh hai lần dựng từ dữ liệu gốc và dữ liệu mẫu cho cùng 1.496 bản ghi, 133 kiểm tra và 8 trạng thái tệp. Trong 1.496 bản ghi, 191 bản ghi có cờ. Bộ định tuyến không lấy số có cờ để trả lời trực tiếp.

## Ba dòng cần chú ý

Ở bảng kết quả kinh doanh, lấy dòng 60 trừ tổng hai dòng 61 và 62. Đơn vị là đồng. Số trong ngoặc được đọc là số âm. Kiểm tra trực tiếp trang PDF cho thấy các số này khớp với số đã trích xuất.

| Báo cáo | Trang PDF | Cột | 60 | 61 | 62 | Chênh lệch |
|---|---:|---|---:|---:|---:|---:|
| ITC | 6 | Lũy kế 2024 | 34.287.291.182 | 35.805.487.293 | −1.518.196.112 | +1 |
| SVC | 9 | Quý 3/2023 | 8.612.078.214 | 2.843.928.174 | 5.768.149.949 | +91 |
| SVC | 9 | Quý 3/2024 | 25.433.298.130 | 6.183.548.746 | 19.249.749.385 | −1 |

Dung sai ở đơn vị VND vẫn bằng 0. Mỗi sai lệch là một lần kiểm tra không đạt. Chưa xác định nguyên nhân chênh lệch trong báo cáo. [Mã kiểm tra](../demo/rebuild.py) báo lỗi nếu danh sách sai lệch thay đổi hoặc mất cờ. [Bảng gốc trích xuất](../demo/tables.json) và [chữ ký các tệp](../data/ingest_manifest.json) dùng để đối chiếu.

## Phạm vi

Các bảng là số liệu lịch sử phục vụ thử nghiệm kỹ thuật. Phần mềm không cung cấp khuyến nghị đầu tư. Báo cáo gốc thuộc đơn vị phát hành. Giấy phép mã nguồn không cấp quyền đối với tài liệu của bên thứ ba. Các số đo Gemini và RAG trước đây trong thư mục docs là kết quả lưu lại. Phiên bản này chỉ chạy lại đường tra bảng và kiểm thử ngoại tuyến. [Cổng kiểm tra](release_gate.md) vẫn công bố các mục tiêu chất lượng chưa đạt.

Bản công khai lược bỏ các dòng liên hệ và ẩn tên trong dòng OCR lẫn chữ ký với số liệu. Dòng số bị lỗi vẫn nằm trong mẫu số khi tính tỷ lệ trích xuất. Bỏ cả dòng đó sẽ làm thay đổi quyết định cho phép dùng tệp FPT IS.
