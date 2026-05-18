# AISumerCamp MinerU + Qwen3-Embedding-4B Baseline 评估报告

## 1. Executive Summary

- Index status: `valid`; Chroma vectors=5345，BM25 docs=5345，Indexed PDFs=132，embedding dimension=2560。
- 本轮只执行 MinerU 4B retrieval-only baseline；未运行 PdfLoader baseline、rerank、hierarchical retrieval 或 generation/judge。
- M4B-Q0 / dense: Recall@10=0.576271，MRR@10=0.399549，Context Precision@10=0.231356。
- M4B-Q1 / hybrid: Recall@10=0.694915，MRR@10=0.479479，Context Precision@10=0.275424。
- 与 0.6B MinerU hybrid baseline 相比，4B hybrid Recall@10 下降 0.025424，MRR@10 下降 0.057651，Context Precision@10 下降 0.018644。
- Bad cases: ranking_error=44，retrieval_miss=42；高频失败仍集中在广联达、千味央厨系列报告。
- 结论：本轮 4B embedding 没有超过 0.6B MinerU baseline，暂不建议基于 4B 继续 rerank 或 hierarchical 扩展。

## 2. Experiment Setup

| Item | Value |
| --- | --- |
| Dataset | `AISumerCamp_multiModal_RAG/datas/train.json` |
| Sample count | 118 |
| Loader | `mineru_cached` |
| Embedding | `dengcao/Qwen3-Embedding-4B:Q4_K_M` |
| Embedding dimension | 2560 |
| Collection | `aisumercamp_qwen3e4b_mineru` |
| Output directory | `results/qwen3_4b/` |
| Dense top-k | 50 |
| Sparse top-k | 50 |
| Fusion top-k | 30 |
| Final top-k | 10 |

> 当前复用的评估脚本内部仍输出 `A06B-Q0` / `A06B-Q1`。本报告按计划将它们解读为 `M4B-Q0` / `M4B-Q1`。

## 3. Index Validation

| Check | Result |
| --- | --- |
| Chroma count > 0 | passed |
| Embedding dimension = 2560 | passed |
| BM25 num_docs > 0 | passed |
| Train PDF coverage | passed |
| BM25 chunk id can join Chroma | passed |

## 4. Retrieval Metrics

| Exp | Mode | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | CtxRecall@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4B-Q0 | dense | 0.322034 | 0.457627 | 0.500000 | 0.576271 | 0.399549 | 0.441408 | 0.231356 | 0.576271 |
| M4B-Q1 | hybrid | 0.389831 | 0.533898 | 0.576271 | 0.694915 | 0.479479 | 0.529901 | 0.275424 | 0.694915 |

## 5. Comparison With 0.6B MinerU Baseline

| Mode | Metric | 4B | 0.6B baseline | Delta |
| --- | --- | ---: | ---: | ---: |
| dense | Recall@10 | 0.576271 | 0.627119 | -0.050848 |
| dense | MRR@10 | 0.399549 | 0.451688 | -0.052139 |
| dense | nDCG@10 | 0.441408 | 0.492377 | -0.050969 |
| dense | Context Precision@10 | 0.231356 | 0.222881 | 0.008475 |
| hybrid | Recall@10 | 0.694915 | 0.720339 | -0.025424 |
| hybrid | MRR@10 | 0.479479 | 0.537130 | -0.057651 |
| hybrid | nDCG@10 | 0.529901 | 0.580145 | -0.050244 |
| hybrid | Context Precision@10 | 0.275424 | 0.294068 | -0.018644 |

## 6. Latency

| Exp | Mode | Avg ms | Median ms | P95 ms | Max ms |
| --- | --- | ---: | ---: | ---: | ---: |
| M4B-Q0 | dense | 171.498 | 171.230 | 187.232 | 216.603 |
| M4B-Q1 | hybrid | 1052.846 | 1055.607 | 1140.651 | 1632.827 |

## 7. Bad Case Analysis

按错误类型：

| Error | Count |
| --- | ---: |
| ranking_error | 44 |
| retrieval_miss | 42 |

高频失败文件：

| Filename | Count |
| --- | ---: |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 41 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 23 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 11 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 10 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf | 1 |

## 8. Recommendation

1. 本轮不建议继续投入 4B rerank / hierarchical 扩展，因为 4B hybrid 主指标低于 0.6B MinerU baseline。
2. 当前更值得保留的候选路线仍是 0.6B MinerU hybrid 或此前最佳的 PdfLoader + qwen3_0_6b rerank。
3. 高频 badcase 仍集中在同公司多报告场景，后续优化重点应放在 metadata-aware retrieval、candidate expansion、score blending rerank，而不是单纯增大 embedding 模型。
