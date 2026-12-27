# Báo cáo đánh giá 5 chỉ số trên Corpus 8 PDF / 1.357 Chunks

- **Thời điểm chạy (UTC)**: `2026-12-16T16:44:19.354408+00:00`
- **Git commit / branch**: `65bae62` (`feat/production-upgrade`)
- **Corpus**: `8 PDF` / `1357 chunks` (`corpus_signature=f74bf3eb6f0804e2dc3b8f990291e09e228a8b4890af0e175bd338992c1a2379`)
- **Cấu hình**: `provider=gemini`, `model=gemini-2.5-flash`, `embedding=intfloat/multilingual-e5-base`, `reranker=BAAI/bge-reranker-v2-m3`, `threshold=0.50`, `cache_disabled=True`

## Bảng 5 chỉ số tách riêng theo từng tập đánh giá

| Tập đánh giá | Phiên bản | Tổng câu | Độ đúng truy xuất (`retrieval`) | Độ đúng số liệu (`numeric`) | Trích dẫn (`citation`) | Từ chối sai (`false refusal`) | Chấp nhận sai (`false accept`) | Latency p50 / p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eval_45` | `legacy-v2` | 45 (30+/15-) | **30/30** (100.0%) | **24/30** (80.0%) | **28/30** (93.3%) | **2/30** (6.7%) | **0/15** (0.0%) | 2327 / 10839 ms |
| `holdout_25` | `legacy-v2` | 25 (19+/6-) | **19/19** (100.0%) | **17/19** (89.5%) | **19/19** (100.0%) | **0/19** (0.0%) | **0/6** (0.0%) | 2462 / 24418 ms |
| `holdout_fresh_24` | `holdout-fresh-v1.0` | 24 (18+/6-) | **15/18** (83.3%) | **15/18** (83.3%) | **15/18** (83.3%) | **3/18** (16.7%) | **0/6** (0.0%) | 6381 / 15142 ms |

## Ghi chú các câu chưa đạt (nếu có)

- `eval_45/C01` (cross_period_compare): ret=True, num=False, cite=True, suff=True/True, reason=`None`, missing=`['2.760.754']`, unverified=`[]`, misattributed=`[]`
- `eval_45/C04` (cross_period_compare): ret=True, num=False, cite=True, suff=True/True, reason=`None`, missing=`['36.831.322.443']`, unverified=`[]`, misattributed=`[]`
- `eval_45/C05` (cross_period_compare): ret=True, num=False, cite=False, suff=False/True, reason=`missing_or_invalid_citations`, missing=`['902.973.572.442', '21.281.314.442']`, unverified=`[]`, misattributed=`[]`
- `eval_45/C06` (cross_period_compare): ret=True, num=False, cite=True, suff=True/True, reason=`None`, missing=`['4.380.679.827.118']`, unverified=`[]`, misattributed=`[]`
- `eval_45/C07` (cross_period_compare): ret=True, num=False, cite=False, suff=False/True, reason=`llm_or_fallback_refused`, missing=`['1.326.890', '89.829.559.000']`, unverified=`[]`, misattributed=`[]`
- `eval_45/C08` (cross_period_compare): ret=True, num=False, cite=True, suff=True/True, reason=`None`, missing=`['1.872.220.663.401']`, unverified=`[]`, misattributed=`[]`
- `holdout_25/H18` (cross_period_compare): ret=True, num=False, cite=True, suff=True/True, reason=`None`, missing=`['663.133']`, unverified=`[]`, misattributed=`[]`
- `holdout_25/H19` (cross_period_compare): ret=True, num=False, cite=True, suff=True/True, reason=`None`, missing=`['1.498.116.259.112']`, unverified=`[]`, misattributed=`[]`
- `holdout_fresh_24/FH01` (dmn_direct_lookup): ret=False, num=False, cite=False, suff=False/True, reason=`llm_or_fallback_refused`, missing=`['318.266.412.492']`, unverified=`[]`, misattributed=`[]`
- `holdout_fresh_24/FH02` (dmn_direct_lookup): ret=False, num=False, cite=False, suff=False/True, reason=`llm_or_fallback_refused`, missing=`['105.218.022.584']`, unverified=`[]`, misattributed=`[]`
- `holdout_fresh_24/FH15` (corpus_unseen_lookup): ret=False, num=False, cite=False, suff=False/True, reason=`unverified_numbers`, missing=`['2.324.465.885.783']`, unverified=`['31', '12', '2024']`, misattributed=`['2.176.220.733.968 (lệch nhãn hàng chỉ tiêu: chủ, hữu, nay, sở, vốn)']`
