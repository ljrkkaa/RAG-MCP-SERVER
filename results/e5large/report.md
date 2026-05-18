# AISumerCamp MinerU + Multilingual-E5-Large Baseline Report

## Executive Summary

本轮 E5-large baseline 使用 `MinerU cached loader + recursive chunking + jeffh/intfloat-multilingual-e5-large-instruct:f16`，只评估检索，不运行 PdfLoader、rerank、hierarchical retrieval 或 generation。

结论：E5-large 的 Hybrid RRF 是目前三组 MinerU baseline 里最强的一组。`E5L-Q1` 的 Recall@10 达到 `0.779661`，高于 0.6B MinerU hybrid 的 `0.720339`，也高于 Qwen3 4B MinerU hybrid 的 `0.694915`。MRR@10、nDCG@10、Context Precision@10 也同步提升。

需要注意：E5-large 的 pure dense 表现不算突出，Recall@10 `0.618644`，略低于 0.6B dense 的 `0.627119`，但 Hybrid 后提升明显，说明这个模型在当前财报任务里更适合作为 dense 语义召回的一路信号，而不是单独承担排序。

## Index Validation

| Item                    |     Value |
| ----------------------- | --------: |
| Status                  | `valid` |
| Chroma vectors          |  `6265` |
| BM25 docs               |  `6263` |
| Indexed PDFs            |   `132` |
| Embedding dimension     |  `1024` |
| Missing train filenames |     `0` |

执行中没有重跑 MinerU，复用 `data/mineru/aisumercamp_qwen3e06b_mineru`。正式 collection 为 `aisumercamp_e5large_r512_b16_mineru`。

补充说明：全量 ingestion 先完成 131/132，广联达 `数字建筑全生命周期解决方案领军者` 报告在 pipeline batch 阶段出现 `102 chunks / 101 vectors` 的瞬时向量数不一致。后续对该 PDF 逐 chunk embedding 严格补录，102/102 chunk 全部得到 1024 维向量，并写入 Chroma 与 BM25；最终 validation 为 `valid`。

## Retrieval Metrics

脚本输出仍使用 `A06B-Q0/A06B-Q1` 标签；本报告按实验计划重命名为 `E5L-Q0/E5L-Q1`。

* [ ] ExperimentModeR@1R@3R@5R@10MRR@10nDCG@10CtxPrec@10E5L-Q0Dense0.3474580.4067800.4830510.6186440.4078090.4565500.230508E5L-Q1Hybrid RRF0.4576270.5932200.6610170.7796610.5472890.6020410.304237

Hybrid 相对 Dense：Recall@10 +0.161017，MRR@10 +0.139480，Context Precision@10 +0.073729。

## Baseline Comparison

| Baseline          | Mode   |     R@10 |   MRR@10 |  nDCG@10 | CtxPrec@10 |
| ----------------- | ------ | -------: | -------: | -------: | ---------: |
| Qwen3 0.6B MinerU | Dense  | 0.627119 | 0.451688 | 0.492377 |   0.222881 |
| Qwen3 0.6B MinerU | Hybrid | 0.720339 | 0.537130 | 0.580145 |   0.294068 |
| Qwen3 4B MinerU   | Dense  | 0.576271 | 0.399549 | 0.441408 |   0.231356 |
| Qwen3 4B MinerU   | Hybrid | 0.694915 | 0.479479 | 0.529901 |   0.275424 |
| E5-large MinerU   | Dense  | 0.618644 | 0.407809 | 0.456550 |   0.230508 |
| E5-large MinerU   | Hybrid | 0.779661 | 0.547289 | 0.602041 |   0.304237 |

E5-large Hybrid 是当前最佳检索配置：相对 0.6B Hybrid，Recall@10 +0.059322，MRR@10 +0.010159，nDCG@10 +0.021896，Context Precision@10 +0.010169。

## Latency

| Experiment    |  Avg ms | Median ms |   P95 ms |   Max ms | Samples/s |
| ------------- | ------: | --------: | -------: | -------: | --------: |
| E5L-Q0 Dense  | 230.372 |   230.229 |  242.735 |  292.971 |     4.341 |
| E5L-Q1 Hybrid | 936.994 |   947.140 | 1039.090 | 1654.168 |     1.067 |

Hybrid 延迟约为 Dense 的 4 倍，主要来自 dense + sparse + RRF 融合检索链路。当前离线评估可接受；如果进入在线问答，需要缓存 query embedding、优化 BM25 join 或减少候选数。

## Bad Cases

| Mode   | ranking_error | retrieval_miss | same-company confusion |
| ------ | ------------: | -------------: | ---------------------: |
| Dense  |            31 |             14 |                     45 |
| Hybrid |            16 |             10 |                     26 |

Hybrid 显著减少 badcase，但剩余错误仍高度集中在“同公司多报告混淆”：

| Gold report                                       | Dense badcases | Hybrid badcases |
| ------------------------------------------------- | -------------: | --------------: |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线 |             20 |              10 |
| 广联达-深度跟踪报告数字建筑一体化领军             |              8 |               6 |
| 千味央厨-千寻百味乘势而上                         |              8 |               5 |
| 千味央厨-厨之道央泱食材中有千味结                 |              4 |               3 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头  |              3 |               1 |

同公司多报告混淆的具体含义：query 能召回同一家公司、同一主题附近的报告，但不是标注文件。例如广联达问题常把 `再谈广联达当前时点下如何看待其三条增长曲线` 混到 `造价筑底施工决胜`、`数字建筑全生命周期解决方案领军者`、`走在修复的道路上` 等同公司报告。模型理解了公司和业务语义，但缺少报告级年份、标题、页码和图表定位约束。

## Recommendation

E5-large 值得作为下一轮主检索 embedding，默认使用 Hybrid RRF，不建议只用 Dense。

下一步优先做 metadata-aware retrieval：在 query 和 chunk scoring 中显式加入文件名、公司名、报告标题、年份、页码区间约束，先解决同公司多报告混淆。rerank 可以作为第二优先级，重点验证它能否把同公司候选中的正确报告排到 top-3；hierarchical retrieval 暂时不是第一优先级，除非先把 doc-stage 的报告级 metadata 做稳。
