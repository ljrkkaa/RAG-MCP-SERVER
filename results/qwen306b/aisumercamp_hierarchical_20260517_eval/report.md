# AISumerCamp Hierarchical Retrieval 评估报告

## 1. Executive Summary

- Index validation status: `valid`; doc index、chunk index、BM25 index、MinerU cache 均通过只读校验。
- 文档级粗筛集合：`aisumercamp_docs`，132 份文档，embedding dimension=1024。
- Chunk 检索集合：`aisumercamp_hierarchical_20260517`，5373 个向量，BM25 docs=5373。
- HIER-DOC: Recall@10=0.813559，MRR@10=0.548026，nDCG@10=0.611043。
- HIER-CHUNK: Recall@10=0.728814，MRR@10=0.515315，Context Precision@10=0.316949。
- FLAT-HYBRID baseline: Recall@10=0.720339，MRR@10=0.532456，Context Precision@10=0.293220。
- 多级检索相对 flat hybrid 提升 Recall@10 +0.008475、Context Precision@10 +0.023729，但总延迟从 1018.078ms 上升到 1932.868ms。
- 主要剩余问题是 doc_stage_miss=22；chunk_stage_miss=9；filter_damage=1。
- 建议保留文档级粗筛作为提升上下文纯度的方向，但下一轮优先降低 doc stage 漏召和 chunk stage 延迟。

## 2. Experiment Setup

- dataset: `AISumerCamp_multiModal_RAG/datas/train.json`
- sample count: `118`
- branch: `Hierarchical-retrieval`
- evaluation date: `2026-05-17`
- output directory: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/results/aisumercamp_hierarchical_20260517_eval`
- mode: `merged`
- doc_top_k: `10`; dense_top_k: `50`; sparse_top_k: `50`; fusion_top_k: `30`; final_top_k: `10`
- doc collection: `aisumercamp_docs`
- chunk collection: `aisumercamp_hierarchical_20260517`
- filter mode: `dense pre-filter + sparse post-filter`

## 3. Read-only Index Validation

> 本轮报告基于已有结果文件整理，没有执行 ingest、preparse、force rebuild、delete 或覆盖索引操作。

| Index | Status | Collection / Path | Vectors / Docs | Indexed PDFs | Missing train | Dimension |
| --- | --- | --- | --- | --- | --- | --- |
| doc | valid | aisumercamp_docs | 132 | 132 | 0 | 1024 |
| chunk | valid | aisumercamp_hierarchical_20260517 | 5373 | 132 | 0 | 1024 |
| bm25 | valid | data/db/bm25/aisumercamp_hierarchical_20260517/aisumercamp_hierarchical_20260517_bm25.json | 5373 | 132 | 0 |  |
| mineru_cache | valid | data/mineru/aisumercamp_qwen3e06b_mineru |  | 132 | 0 |  |

Doc profile checks:

| Check | Status |
| --- | --- |
| document_title | passed |
| abstract | passed |
| key_metrics | passed |
| profile_version | passed |

## 4. Retrieval Metrics

### 4.1 Doc Retrieval

| Exp | Sample | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Avg Latency ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HIER-DOC | 118 | 0.440678 | 0.610169 | 0.694915 | 0.813559 | 0.548026 | 0.611043 | 138.844 |

### 4.2 Chunk Retrieval

| Exp | Sample | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | CtxRecall@10 | Avg Chunk ms | Avg Total ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HIER-CHUNK | 118 | 0.432203 | 0.542373 | 0.635593 | 0.728814 | 0.515315 | 0.565982 | 0.316949 | 0.728814 | 1787.562 | 1932.868 |
| FLAT-HYBRID | 118 | 0.457627 | 0.559322 | 0.644068 | 0.720339 | 0.532456 | 0.577100 | 0.293220 | 0.720339 | 1018.078 | 1018.078 |

## 5. Lift Over Flat Hybrid Baseline

| Metric | HIER-CHUNK | FLAT-HYBRID | Delta |
| --- | --- | --- | --- |
| R@1 | 0.432203 | 0.457627 | -0.025424 |
| R@3 | 0.542373 | 0.559322 | -0.016949 |
| R@5 | 0.635593 | 0.644068 | -0.008475 |
| R@10 | 0.728814 | 0.720339 | 0.008475 |
| MRR@10 | 0.515315 | 0.532456 | -0.017141 |
| nDCG@10 | 0.565982 | 0.577100 | -0.011118 |
| CtxPrec@10 | 0.316949 | 0.293220 | 0.023729 |
| Avg Total Latency ms | 1932.868 | 1018.078 | 914.790 |

## 6. Latency and Cost

| Exp | Doc avg ms | Chunk avg ms | Total avg ms | Total P95 ms | Total max ms |
| --- | --- | --- | --- | --- | --- |
| HIER-CHUNK | 145.306 | 1787.562 | 1932.868 | 2329.617 | 3205.642 |
| FLAT-HYBRID | 0.000 | 1018.078 | 1018.078 | 1083.392 | 1731.902 |

当前 hierarchical 方案的主要成本来自 chunk stage。文档级粗筛本身平均约 145ms，但带 filter 的 chunk 检索平均约 1788ms，导致总延迟约为 flat hybrid 的 1.90 倍。

## 7. Bad Case Analysis

按错误类型：

| Error | Count |
| --- | --- |
| doc_stage_miss | 22 |
| chunk_stage_miss | 9 |
| filter_damage | 1 |

按关键诊断项：

| Case group | Count | Interpretation |
| --- | --- | --- |
| doc_stage_hit | 96 | 文档级 top-10 命中 |
| chunk_stage_hit | 86 | hierarchical chunk top-10 命中 |
| flat_hit | 85 | flat hybrid top-10 命中 |
| hier_rescued | 12 | flat miss 但 hierarchical hit |
| doc_to_chunk_drop | 10 | doc stage 命中但 chunk stage 丢失 |
| filter_damage | 1 | doc stage 命中、flat 命中，但 hierarchical 过滤后丢失 |

高频失败文件 top-6：

| Filename | Count |
| --- | --- |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 10 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 9 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 6 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf | 3 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 2 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 2 |

## 8. Generation Status

| Exp | Status |
| --- | --- |
| HIER-GEN | generation_skipped |

## 9. Recommendations

1. 建议保留 `aisumercamp_docs` 文档级粗筛：HIER-DOC Recall@10=0.813559，足以作为后续上下文纯度优化的基础。
2. 当前默认可继续使用 `dense pre-filter + sparse post-filter`，因为 filter_damage 仅 1 例，过滤损伤不明显。
3. 下一轮优先提升 doc stage：doc_stage_miss=22 是最大漏召来源，可尝试 doc_top_k=20、文档画像字段增强、query rewrite 或 company/date-aware metadata。
4. chunk stage 需要单独优化延迟：HIER-CHUNK 总延迟比 FLAT-HYBRID 多 914.790ms，可评估 BM25 级别 pre-filter、缓存 doc candidates 或减少 filtered sparse over-fetch。
5. hierarchical 的 Recall@10 只小幅领先 flat hybrid，但 Context Precision@10 明显更好；若目标是生成质量，应进入 `--generate --judge` 验证上下文纯度是否转化为答案收益。
6. 广联达、千味央厨等同公司多报告场景仍是主要 badcase，应加入 filename/company/report-date/report-type-aware rerank 或过滤特征。
