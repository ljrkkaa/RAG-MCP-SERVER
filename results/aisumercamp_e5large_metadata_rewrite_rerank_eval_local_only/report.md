# AISumerCamp E5 Metadata Rewrite Rerank Report

- evaluation_date: `2026-05-27`
- index_status: `valid`
- chunk_collection: `aisumercamp_e5large_metadata_rewrite_rerank_v1`
- doc_collection: `aisumercamp_docs_e5_meta_rewrite_rerank_v1`
- sample_count: `118`
- executed_experiments: `E5M-H0, E5M-H1, E5M-H3`

## Summary

- Best experiment: `E5M-H0` with Recall@10=0.864407 and MRR@10=0.685247.
- Full chain `E5M-H4` vs baseline `E5M-H0`: Recall@10 delta=N/A, MRR delta=N/A.
- same_company_confusion_count: baseline=16, full_chain=N/A.

## Experiment Summary

| Exp | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | DocR@10 | CandR@30 | RewriteRate | RewriteHelp | RewriteHurt | RerankRescue | RerankDamage | Fallback | SameCompany | TotalP95(ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5M-H0 | 0.610169 | 0.737288 | 0.771186 | 0.864407 | 0.685247 | 0.727656 | 0.410169 | 0.0 | 0.957627 | 0.0 | 0 | 0 | 0 | 0 | 0 | 16 | 252.906 |
| E5M-H1 | 0.508475 | 0.610169 | 0.618644 | 0.627119 | 0.555438 | 0.573412 | 0.390678 | 0.661017 | 0.652542 | 0.0 | 0 | 0 | 0 | 0 | 0 | 44 | 464.689 |
| E5M-H3 | 0.491525 | 0.584746 | 0.627119 | 0.652542 | 0.546432 | 0.572196 | 0.376271 | 0.661017 | 0.652542 | 0.0 | 0 | 0 | 3 | 0 | 0 | 41 | 599.226 |

## Required Answers

1. 是否优于旧 E5-large baseline：当前 full chain 结论为 `N/A`，依据是 `E5M-H4` 相对 `E5M-H0` 的 Recall@10 与 MRR 差值；若 `E5M-H4` 未执行则该项不可判定。
2. 主要收益来源：hierarchy ΔR@10=-0.237288，rewrite ΔR@10=N/A，rerank ΔR@10=0.025423；仅对已执行组做有效比较。
3. 最大退化点：badcases=101，doc_stage_failures=11，结合 `rewrite_hurt_count` / `rerank_damaged@10` 判断是候选问题还是排序问题。
4. 是否建议保留 `qwen-plus` rewrite 默认开启：`E5M-H2` rewrite_helped=N/A，rewrite_hurt=N/A；`E5M-H4` rewrite_helped=N/A，rewrite_hurt=N/A。
5. 下一步优先级：若 `global_fallback_count` 高则先修 doc profile；若 rewrite hurt 高则先修 trigger；若 rerank damage 高则先修 blending。当前 best=`E5M-H0`。
