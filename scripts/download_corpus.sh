#!/usr/bin/env bash
# ==============================================================================
# Verifiable RAG — Corpus Source Manifest, Download & SHA-256 Verification
# ==============================================================================
# LƯU Ý BẢN QUYỀN & ĐIỀU KHOẢN SỬ DỤNG:
#   - Kho mã nguồn này KHÔNG phân phối lại các tệp PDF báo cáo tài chính gốc
#     và KHÔNG commit `data/raw/` hay `data/qdrant_db/` lên Git.
#   - Toàn bộ báo cáo tài chính thuộc bản quyền của doanh nghiệp phát hành và
#     các cổng công bố thông tin chính thức (HOSE/HNX/UPCoM/IR doanh nghiệp/
#     Vietstock...). Người dùng tự tải trực tiếp từ nguồn hợp pháp và tuân thủ
#     nghiêm ngặt bản quyền, điều khoản sử dụng và giới hạn truy cập (rate
#     limit / robots / ToS) của từng trang nguồn.
#
# Cách dùng:
#   bash scripts/download_corpus.sh --list       # Liệt kê 8 file, nguồn và SHA-256
#   bash scripts/download_corpus.sh --download   # Tải file có URL công khai (bỏ qua TODO)
#   bash scripts/download_corpus.sh --verify     # Đối chiếu SHA-256 các file trong data/raw/
# ==============================================================================

set -euo pipefail

RAW_DIR="${RAG_RAW_DIR:-data/raw}"
MODE="${1:---list}"

# Định dạng mỗi dòng: "<filename>|<sha256>|<url_or_TODO>|<description>"
CORPUS_ENTRIES=(
  "BCTC-hop-nhat-2024-1747907886.pdf|55a28f8ab2ad7537d97fdf0a9a83e55f74a5632c10e7fde4069e63ed9754a21f|TODO|Công ty TNHH FPT IS — BCTC hợp nhất năm 2024 (VAS)"
  "DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf|89b857c5d2d2cdb07995d138340704ecec49a4696cb1e04c116563d78c51f027|https://static2.vietstock.vn/data/UPCOM/2024/BCTC/VN/NAM/DMN_Baocaotaichinh_2024_Kiemtoan_Hopnhat.pdf|CTCP Domenal (DMN) — BCTC hợp nhất kiểm toán năm 2024 (VAS)"
  "ITC_Baocaotaichinh_Q4_2024_Hopnhat.pdf|157e71fdb1350aedbaa17527a488b9ef1b0779dcd17d5523d6c89ebfe171908c|TODO|CTCP Đầu tư - Kinh doanh Nhà (INTRESCO / ITC) — BCTC hợp nhất Q4/2024 (VAS)"
  "MWG_Baocaotaichinh_Q1_2024_Hopnhat.pdf|e2203947c44a5e56762dccaad75e1e7793f8ded670d0db0b18fbbbf919787d6b|TODO|CTCP Đầu tư Thế Giới Di Động (MWG) — BCTC hợp nhất Q1/2024 (VAS)"
  "MWG_Baocaotaichinh_Q2_2024_Hopnhat.pdf|9c824454dda78bfa9d885f4c5dedd5d8e1502f93e337eb0872fcf80a8b525cac|TODO|CTCP Đầu tư Thế Giới Di Động (MWG) — BCTC hợp nhất Q2/2024 (VAS)"
  "SVC_Baocaotaichinh_Q3_2024_Hopnhat.pdf|6af6ee90f5d72d17c4d2b0c4504657e3503a325eee06d90b87f11b9dc7417d3b|TODO|CTCP Dịch vụ Tổng hợp Sài Gòn (SAVICO / SVC) — BCTC hợp nhất Q3/2024 (VAS)"
  "bctc-ifrs.pdf|63418ef4dd2cd9ff0e4e18764dbe5932604679e832a4a6b6863a18b333b13bb5|TODO|CTCP Sữa Việt Nam (Vinamilk / VNM) — Trích đoạn BCTC hợp nhất năm 2024 (IFRS)"
  "vinamilk_bctc-vas.pdf|6bc48a82ee65b3c3dbf81843c0028b3efd84468c02a7fac7ee44eb591f51f3cc|TODO|CTCP Sữa Việt Nam (Vinamilk / VNM) — Trích 2 trang BCTC năm 2024 (VAS)"
)

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    echo "ERROR: Không tìm thấy sha256sum hoặc shasum." >&2
    exit 1
  fi
}

print_list() {
  echo "=== Danh sách 8 BCTC chuẩn của corpus (SHA-256 từ data/ingest_manifest.json) ==="
  echo "Thư mục đích: ${RAW_DIR}"
  echo "Lưu ý: Tôn trọng bản quyền và điều khoản sử dụng của nguồn công bố thông tin."
  echo ""
  local entry fname expected url desc
  for entry in "${CORPUS_ENTRIES[@]}"; do
    IFS='|' read -r fname expected url desc <<< "$entry"
    echo "- ${fname}"
    echo "  Mô tả  : ${desc}"
    echo "  Nguồn  : ${url}"
    echo "  SHA-256: ${expected}"
  done
}

verify_corpus() {
  local ok=0 missing=0 mismatch=0
  local entry fname expected url desc target actual
  echo "=== Đối chiếu SHA-256 trong ${RAW_DIR} ==="
  for entry in "${CORPUS_ENTRIES[@]}"; do
    IFS='|' read -r fname expected url desc <<< "$entry"
    target="${RAW_DIR}/${fname}"
    if [[ ! -f "$target" ]]; then
      echo "[MISSING ] ${fname} (nguồn: ${url})"
      missing=$((missing + 1))
      continue
    fi
    actual="$(sha256_file "$target")"
    if [[ "$actual" == "$expected" ]]; then
      echo "[OK      ] ${fname}"
      ok=$((ok + 1))
    else
      echo "[MISMATCH] ${fname}"
      echo "           expected: ${expected}"
      echo "           actual  : ${actual}"
      mismatch=$((mismatch + 1))
    fi
  done
  echo ""
  echo "Tổng kết: OK=${ok}/${#CORPUS_ENTRIES[@]}, MISSING=${missing}, MISMATCH=${mismatch}"
  if [[ "$missing" -gt 0 || "$mismatch" -gt 0 ]]; then
    return 1
  fi
}

download_corpus() {
  mkdir -p "$RAW_DIR"
  local entry fname expected url desc target actual
  for entry in "${CORPUS_ENTRIES[@]}"; do
    IFS='|' read -r fname expected url desc <<< "$entry"
    target="${RAW_DIR}/${fname}"
    if [[ -f "$target" ]]; then
      actual="$(sha256_file "$target")"
      if [[ "$actual" == "$expected" ]]; then
        echo "[SKIP    ] ${fname} (đã tồn tại và khớp SHA-256)"
        continue
      fi
      echo "[WARN    ] ${fname} đã tồn tại nhưng sai SHA-256 — không tự ghi đè; hãy kiểm tra lại."
      continue
    fi
    if [[ "$url" == "TODO" ]]; then
      echo "[MANUAL  ] ${fname} — nguồn URL chưa có sẵn (TODO); tải thủ công từ cổng IR/HOSE/HNX và đặt vào ${target}"
      continue
    fi
    echo "[FETCH   ] ${fname} <- ${url}"
    curl -fL --retry 2 --max-time 120 "$url" -o "${target}.tmp"
    actual="$(sha256_file "${target}.tmp")"
    if [[ "$actual" != "$expected" ]]; then
      rm -f "${target}.tmp"
      echo "[ERROR   ] SHA-256 không khớp cho ${fname}: expected=${expected}, actual=${actual}" >&2
      exit 1
    fi
    mv "${target}.tmp" "$target"
    echo "[OK      ] Đã tải và xác minh SHA-256: ${target}"
  done
}

case "$MODE" in
  --list)
    print_list
    ;;
  --verify)
    verify_corpus
    ;;
  --download)
    download_corpus
    ;;
  -h|--help)
    print_list
    ;;
  *)
    echo "Cách dùng: $0 [--list | --download | --verify]" >&2
    exit 2
    ;;
esac
