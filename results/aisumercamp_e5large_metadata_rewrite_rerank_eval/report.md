# AISumerCamp E5 Metadata Rewrite Rerank Report

- evaluation_date: `2026-05-27`
- index_status: `valid`
- chunk_collection: `aisumercamp_e5large_metadata_rewrite_rerank_v1`
- doc_collection: `aisumercamp_docs_e5_meta_rewrite_rerank_v1`
- sample_count: `118`
- executed_experiments: `E5M-H0, E5M-H1, E5M-H3`
- blocked_experiments: `E5M-H2, E5M-H4`

## Summary

- Best experiment: `E5M-H0` with Recall@10=0.864407 and MRR@10=0.689484.
- `E5M-H1` vs `E5M-H0`: hierarchy causes Recall@10 `-0.237288` and MRR `-0.134046`.
- `E5M-H3` vs `E5M-H1`: rerank causes Recall@10 `0.025423` and MRR `-0.009006`.
- `same_company_confusion_count`: `E5M-H0=16`, `E5M-H1=44`, `E5M-H3=41`.
- Rewrite groups were not executed: `E5M-H2, E5M-H4`. Reason: `Configured query rewrite would send workspace queries/prompts to a non-local service (provider=openai, model=qwen-plus, base_url=https://dashscope.aliyuncs.com/compatible-mode/v1) and execution is policy-blocked.`.

## Experiment Summary

| Exp | Status | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | DocR@10 | CandR@30 | RewriteRate | RewriteHelp | RewriteHurt | RerankRescue | RerankDamage | Fallback | SameCompany | TotalP95(ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5M-H0 | completed | 0.618644 | 0.737288 | 0.771186 | 0.864407 | 0.689484 | 0.730783 | 0.414407 | 0.0 | 0.957627 | 0.0 | 0 | 0 | 0 | 0 | 0 | 16 | 245.694 |
| E5M-H1 | completed | 0.508475 | 0.610169 | 0.618644 | 0.627119 | 0.555438 | 0.573412 | 0.390678 | 0.661017 | 0.652542 | 0.0 | 0 | 0 | 0 | 0 | 0 | 44 | 464.897 |
| E5M-H2 | blocked_policy | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| E5M-H3 | completed | 0.491525 | 0.584746 | 0.627119 | 0.652542 | 0.546432 | 0.572196 | 0.377119 | 0.661017 | 0.652542 | 0.0 | 0 | 0 | 3 | 0 | 0 | 41 | 610.284 |
| E5M-H4 | blocked_policy | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## External Controls

| Control | Source row | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | SameCompany |
| --- | --- | --- | --- | --- | --- | --- |
| E5L-H0 | retrieval_metrics.csv:A06B-Q1 | 0.779661 | 0.547289 | 0.602041 | 0.304237 | 26 |
| E5H-R1 | rerank_metrics.csv:E5L-R1 | 0.855932 | 0.588539 | 0.651904 | 0.363559 | N/A |

## Required Answers

1. 是否优于旧 E5-large baseline： `E5M-H0` 相对外部对照 `E5L-H0` 的 Recall@10 差值为 `0.084746`， MRR 差值为 `0.142195`， same_company_confusion 差值为 `-10`。
2. 主要收益来源：hierarchy ΔR@10=-0.237288，rewrite ΔR@10=N/A，rerank ΔR@10=0.025423；仅对已执行组做有效比较。
3. 最大退化点：badcases=101，doc_stage_failures=11，结合 `rewrite_hurt_count` / `rerank_damaged@10` 判断是候选问题还是排序问题。
4. 是否建议保留 `qwen-plus` rewrite 默认开启：当前不能下正式结论； `E5M-H2/H4` 状态为 `E5M-H2, E5M-H4`，缺少可执行证据。
5. 下一步优先级：若 `global_fallback_count` 高则先修 doc profile；若 rewrite hurt 高则先修 trigger；若 rerank damage 高则先修 blending。当前 best=`E5M-H0`。

## Blocker

- Blocking condition: `Configured query rewrite would send workspace queries/prompts to a non-local service (provider=openai, model=qwen-plus, base_url=https://dashscope.aliyuncs.com/compatible-mode/v1) and execution is policy-blocked.`