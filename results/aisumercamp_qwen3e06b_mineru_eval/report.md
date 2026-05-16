# AISumerCamp MinerU + Qwen3-Embedding-0.6B Evaluation Report

## 1. Executive Summary

本报告记录 `aisumercamp_qwen3e06b_mineru` 新库在 AISumerCamp train 集上的检索评估结果。实验分支为
`exp/mineru2026.5.16`，评估日期为 2026-05-16。

本轮只执行 retrieval-only 评估，没有执行生成和 LLM-as-judge。评估过程中使用 `/tmp` 下的 Chroma/BM25
快照读取索引，实验输出写入 `results/aisumercamp_qwen3e06b_mineru_eval/`，没有对原始数据库执行 ingest、
preparse、force rebuild、delete 或覆盖操作。

核心结论：

- MinerU 索引校验通过：132 个 PDF 覆盖完整，Chroma/BM25 文档数均为 5375，embedding 维度为 1024。
- Hybrid RRF 是本轮 MinerU 链路中最好的检索方式：Filename Recall@10 为 0.720339，MRR@10 为 0.537130。
- 与 PdfLoader baseline 相比，MinerU hybrid 的 Recall@10 小幅提升 0.008475，MRR@10 提升 0.041996。
- MinerU dense 单路检索低于 PdfLoader dense，说明 MinerU 更依赖 sparse/dense 融合来释放收益。
- Context Precision@10 低于 baseline，提示 MinerU chunk 数更少但 top-10 中同文件 chunk 占比仍不够高，下一步应看 chunk 粒度、BM25 分词和重排。

## 2. Experiment Setup

| Item | Value |
| --- | --- |
| Dataset | `AISumerCamp_multiModal_RAG/datas/train.json` |
| Sample count | 118 |
| Source PDFs | `AISumerCamp_multiModal_RAG/datas/财报数据库` |
| Collection | `aisumercamp_qwen3e06b_mineru` |
| Loader | `mineru_cached` |
| Embedding | `qwen3-embedding:0.6b` |
| Embedding dimension | 1024 |
| Chroma snapshot | `/tmp/aisumercamp_mineru_eval_snapshot.Y4RO4L/chroma/aisumercamp_qwen3e06b_mineru` |
| BM25 snapshot | `/tmp/aisumercamp_mineru_eval_snapshot.Y4RO4L/bm25/aisumercamp_qwen3e06b_mineru/aisumercamp_qwen3e06b_mineru_bm25.json` |
| Output directory | `results/aisumercamp_qwen3e06b_mineru_eval/` |
| Baseline directory | `results/aisumercamp_qwen3e06b_eval/` |

本轮固定检索配置：

| Parameter | Value |
| --- | ---: |
| Dense top-k | 50 |
| Sparse top-k | 50 |
| Fusion top-k | 30 |
| RRF k | 60 |
| Final evaluated top-k | 10 |

## 3. Index Validation

索引状态为 `valid`，可执行 dense 和 hybrid 检索。

| Check | Result |
| --- | --- |
| Chroma count > 0 | passed |
| Embedding dimension = 1024 | passed |
| BM25 num_docs > 0 | passed |
| Train PDF coverage | passed |
| BM25 chunk id can join Chroma | passed |

索引规模：

| Metric | Value |
| --- | ---: |
| Chroma vector count | 5375 |
| BM25 num_docs | 5375 |
| Indexed PDF count | 132 |
| Missing train filenames | 0 |

对比 PdfLoader baseline：

| Index | Chroma vectors | BM25 docs | Indexed PDFs |
| --- | ---: | ---: | ---: |
| MinerU cached | 5375 | 5375 | 132 |
| PdfLoader baseline | 16365 | 16337 | 132 |

MinerU 索引的 chunk 数约为 PdfLoader baseline 的 32.8%。这意味着 MinerU 解析和 semantic chunking 后的 chunk
更少，检索上下文更紧凑，但也可能导致部分细粒度答案所在页面被合并或排序靠后。

## 4. Retrieval Metrics

### 4.1 MinerU Results

| Experiment | Mode | Status | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Context Precision@10 | Context Recall@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A06B-Q0 | dense | completed | 0.398305 | 0.466102 | 0.525424 | 0.627119 | 0.451688 | 0.492377 | 0.222881 | 0.627119 |
| A06B-Q1 | hybrid | completed | 0.474576 | 0.559322 | 0.627119 | 0.720339 | 0.537130 | 0.580145 | 0.294068 | 0.720339 |

Hybrid 相比 dense 的提升：

| Metric | Delta |
| --- | ---: |
| Recall@1 | +0.076271 |
| Recall@3 | +0.093220 |
| Recall@5 | +0.101695 |
| Recall@10 | +0.093220 |
| MRR@10 | +0.085442 |
| nDCG@10 | +0.087768 |
| Context Precision@10 | +0.071187 |

结论：MinerU 链路下 sparse 信号有明显补充作用，Hybrid RRF 应作为下一轮默认检索方式。

### 4.2 Baseline Comparison

| Mode | Metric | MinerU | PdfLoader baseline | Delta |
| --- | --- | ---: | ---: | ---: |
| dense | Recall@10 | 0.627119 | 0.669492 | -0.042373 |
| dense | MRR@10 | 0.451688 | 0.458949 | -0.007261 |
| dense | Context Precision@10 | 0.222881 | 0.279661 | -0.056780 |
| hybrid | Recall@10 | 0.720339 | 0.711864 | +0.008475 |
| hybrid | MRR@10 | 0.537130 | 0.495134 | +0.041996 |
| hybrid | Context Precision@10 | 0.294068 | 0.314407 | -0.020339 |

解读：

- MinerU dense 不如 PdfLoader dense，说明只靠 query embedding 时，MinerU chunk 对部分问题的语义匹配不稳定。
- MinerU hybrid 的 Recall@10 和 MRR@10 均超过 baseline，说明 MinerU 文本结构配合 BM25/RRF 后能把正确文件排得更靠前。
- MinerU hybrid 的 Context Precision@10 仍低于 baseline，说明虽然正确文件更容易进入 top-10，但 top-10 中混入的其他文件仍偏多。
- 当前最值得继续优化的是排序质量，而不是索引覆盖率；覆盖率已经完整，主要问题出在正确文件命中位置和上下文噪声。

## 5. Latency

| Experiment | Mode | Samples | Avg latency ms | Median ms | P95 ms | Max ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A06B-Q0 | dense | 118 | 158.55 | 158.31 | 172.50 | 198.07 |
| A06B-Q1 | hybrid | 118 | 920.85 | 913.46 | 982.06 | 1486.04 |

Hybrid 平均耗时约为 dense 的 5.8 倍。考虑到 hybrid 带来 Recall@10 +0.093220、MRR@10 +0.085442 的提升，
离线评估和高准确率场景可以接受该成本；如果要用于交互式查询，需要进一步优化 BM25 检索、并行调度或缓存 query embedding。

## 6. Bad Case Analysis

本轮共生成 236 条 retrieval prediction 记录，对应 dense 和 hybrid 各 118 条；bad case 共 77 条。

按检索方式统计：

| Mode | Bad cases |
| --- | ---: |
| dense | 44 |
| hybrid | 33 |

按错误类型统计：

| Error type | Count | Meaning |
| --- | ---: | --- |
| ranking_error | 55 | 正确文件被召回，但未进入 top-10 |
| retrieval_miss | 22 | 正确文件未被召回 |

bad case 集中在少数文件：

| Filename | Bad case count |
| --- | ---: |
| `广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf` | 26 |
| `千味央厨-千寻百味乘势而上-22122726页.pdf` | 21 |
| `广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf` | 15 |
| `千味央厨-厨之道央泱食材中有千味结-21090631页.pdf` | 10 |
| `千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf` | 4 |
| `伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf` | 1 |

解读：

- `ranking_error` 多于 `retrieval_miss`，说明索引不是主要瓶颈；正确文件经常已经在候选集中，但排序没有进 top-10。
- hybrid bad case 少于 dense，说明 BM25 对这些金融研报问题有实质帮助。
- bad case 高度集中在广联达、千味央厨等多报告同主题文件上，可能是同公司、同业务线、同财务指标导致跨文件相似度过高。
- 后续应重点检查这些高频失败文件的 top sources，确认是公司同名报告混淆、页级信息丢失，还是 chunk 文本噪声造成。

## 7. Generation Status

本轮生成阶段未执行：

| Experiment | Status |
| --- | --- |
| A06B-G1 | generation_skipped |

原因：本次先按计划完成 retrieval-only 验证，避免在检索质量尚未稳定前消耗 LLM 调用。下一轮可在 MinerU hybrid
基础上启用 `--generate --judge`，对答案准确率、忠实性、引用文件正确率做端到端评估。

## 8. Artifacts

主要输出文件：

| File | Description |
| --- | --- |
| `index_validation.json` | 索引只读校验结果 |
| `train_manifest.json` | 118 条样本的文件存在性与索引覆盖信息 |
| `retrieval_metrics.csv` | dense/hybrid 检索指标 |
| `latency_metrics.csv` | 每条 query 的检索耗时 |
| `predictions.jsonl` | 每个样本的 top-10 检索结果 |
| `badcases.jsonl` | 检索失败或排序失败样本 |
| `generation_metrics.csv` | 生成阶段状态 |
| `configs/` | 本次评估使用的配置快照 |

## 9. Recommendations

优先级建议：

1. 默认采用 MinerU hybrid 作为下一轮检索配置，因为它在 Recall@10 和 MRR@10 上优于 PdfLoader baseline。
2. 针对高频 bad case 文件做 top-10 sources 诊断，尤其是广联达和千味央厨系列报告，确认是否存在同公司多报告混淆。
3. 增加 rerank 实验，例如在 hybrid top-30 后使用 cross-encoder 或 LLM rerank，把正确文件从候选集推入 top-10。
4. 检查 MinerU chunk 粒度：当前 chunk 数显著少于 baseline，可能需要对表格、标题层级、页边界做更细的 chunk 策略。
5. 在 rerank 或 chunk 策略优化后，再运行 `--generate --judge`，避免生成指标被检索排序问题主导。

最终判断：MinerU 版本的索引是有效的，hybrid 检索已经略超 PdfLoader baseline 的文件级 Recall@10，并明显提升 MRR@10；
但 Context Precision@10 和 bad case 分布表明，它还没有达到可直接定稿的状态，下一步应围绕排序和同主题文件区分继续优化。
