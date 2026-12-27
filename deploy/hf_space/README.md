---
title: Verifiable RAG — Vietnamese Financial QA
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Deterministic Fact Store + Verifiable RAG cho BCTC Việt Nam (0 False Accept trên dev)
---

# Verifiable RAG — Hugging Face Space Demo

Demo trực quan cho hệ thống **Verifiable RAG** (hỏi-đáp Báo cáo Tài chính Việt Nam VAS & IFRS) với hai chế độ rõ ràng:

1. **Chế độ `"kết quả tính sẵn"` (`demo/examples.json`)**:
   - Gồm **10 câu hỏi mẫu** (tra cứu số gốc `exact`, so sánh 2 kỳ `derived`, chỉ tiêu mơ hồ có công bố đầy đủ, chuẩn IFRS, và từ chối ngoài BCTC) được tính trước bằng **Kho dữ kiện xác định (`Fact Store`)**, **0 LLM**.
   - Hoạt động tức thì trên CPU mà không cần khóa API hay chỉ mục vector lớn.
2. **Chế độ chạy thật (`POST /api/query`)**:
   - Nếu gắn `data/facts.db`: trả lời xác định trực tiếp cho các câu hỏi thuộc 4 tệp BCTC đủ chuẩn (`~6–20 ms`, 0 LLM) và từ chối xác định các chỉ tiêu ngoài BCTC.
   - Với các câu hỏi cần gọi đường **RAG + LLM** mà Space chưa cấu hình `GEMINI_API_KEY` / `OPENAI_API_KEY`: giao diện hiển thị rõ trạng thái **`"LLM chưa bật"`** (không trả lỗi 500, không bịa số).

## Chạy thử cục bộ bằng Docker

```bash
# Từ thư mục gốc của repo:
docker build -f deploy/hf_space/Dockerfile -t verifiable-rag-hf-demo .
docker run --rm -p 7860:7860 verifiable-rag-hf-demo
# Mở http://localhost:7860/
```

Để bật chế độ chạy thật đầy đủ trên Docker/Space:
- Mount `data/facts.db` (tạo bằng `python -m src.facts.build_facts`) để chạy đường Fact Store thật không cần LLM.
- *(Tùy chọn)* Đặt Secret `GEMINI_API_KEY` (hoặc `OPENAI_API_KEY`) và mount `data/qdrant_db/` (kèm cài đầy đủ `requirements.txt` nếu bật đường RAG).
