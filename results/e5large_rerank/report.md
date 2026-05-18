# AISumerCamp E5-Large Rerank 评估报告

## 1. Executive Summary

- E5-large index status: `valid`.
- Rerank 模型可用性：minilm=available, bge_m3=available, qwen3_0_6b=available。
- 最优 rerank 组：`E5L-R2` / `qwen3_0_6b`，Recall@10=0.779661，MRR@10=0.585334。
- No-rerank baseline：Recall@10=0.779661，MRR@10=0.547289。
- rescued=22，damaged=26，candidate_miss=30。
- 是否进入 generation/judge 取决于最优组相对 E5L-H0 的 Recall/MRR lift 与 latency 成本。

## 2. Experiment Setup

- dataset: `AISumerCamp_multiModal_RAG/datas/train.json`
- sample count: `118`
- branch: `Hierarchical-retrieval`
- evaluation date: `2026-05-18`
- output directory: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/results/e5large_rerank`
- snapshot directory: `/tmp/aisumercamp_e5large_rerank_eval_snapshot.20260518_231024`
- source Chroma: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/data/db/chroma/aisumercamp_e5large_r512_b16_mineru`
- source BM25: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/data/db/bm25/aisumercamp_e5large_r512_b16_mineru/aisumercamp_e5large_r512_b16_mineru_bm25.json`
- collection: `aisumercamp_e5large_r512_b16_mineru`
- retriever parameters: dense_top_k=50, sparse_top_k=50, fusion_top_k=30, rrf_k=60
- rerank candidate top-k: `30`; final top-k: `10`

## 3. Read-only Index Validation

> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。

| Status | Chroma vectors | BM25 docs | Indexed PDFs | Missing train | Dimension |
| --- | --- | --- | --- | --- | --- |
| valid | 6265 | 6263 | 132 | 0 | 1024 |

## 4. Model Validation

| Model | Status | Load ms | Predict ms | Provider | Device | Error |
| --- | --- | --- | --- | --- | --- | --- |
| minilm | available | 2827.023 | 239.47 | cross_encoder | cuda:0 |  |
| bge_m3 | available | 3712.552 | 20.325 | cross_encoder | cuda:0 |  |
| qwen3_0_6b | available | 1672.614 | 147.222 | cross_encoder | cuda:0 |  |

## 5. Rerank Metrics

| Exp | Loader | Model | CandR@30 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | rescued | damaged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | mineru_cached | minilm | 0.915254 | 0.330508 | 0.525424 | 0.618644 | 0.754237 | 0.453202 | 0.524637 | 0.232203 | 7 | 10 |
| E5L-R1 | mineru_cached | bge_m3 | 0.915254 | 0.440678 | 0.59322 | 0.627119 | 0.771186 | 0.533259 | 0.58918 | 0.294068 | 8 | 9 |
| E5L-R2 | mineru_cached | qwen3_0_6b | 0.915254 | 0.5 | 0.652542 | 0.720339 | 0.779661 | 0.585334 | 0.632117 | 0.327119 | 7 | 7 |

## 6. Lift Over E5-large No-rerank Baseline

| Exp | Loader | Model | Delta R@10 | Delta MRR | Delta nDCG | Delta CtxPrec | Rescued-Damaged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | mineru_cached | minilm | -0.025424 | -0.094087 | -0.077404 | -0.072034 | -3 |
| E5L-R1 | mineru_cached | bge_m3 | -0.008475 | -0.01403 | -0.012861 | -0.010169 | -1 |
| E5L-R2 | mineru_cached | qwen3_0_6b | 0.0 | 0.038045 | 0.030076 | 0.022882 | 0 |

## 7. Latency and Cost

| Exp | Model | Loader | Retrieval avg ms | Rerank avg ms | Total avg ms | P95 rerank ms | SPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | minilm | mineru_cached | 940.79 | 46.747 | 987.537 | 57.238 | 1.01262 |
| E5L-R1 | bge_m3 | mineru_cached | 940.79 | 80.838 | 1021.628 | 92.174 | 0.97883 |
| E5L-R2 | qwen3_0_6b | mineru_cached | 940.79 | 239.136 | 1179.925 | 252.998 | 0.847511 |

## 8. Bad Case Analysis

按错误类型：
| Error | Count |
| --- | --- |
| same_company_confusion | 109 |
| context_noise | 99 |
| candidate_miss | 30 |
| rerank_damage | 26 |
| rerank_ranking_error | 26 |

按实验组：
| Experiment | Count |
| --- | --- |
| E5L-R0 | 98 |
| E5L-R1 | 97 |
| E5L-R2 | 95 |

高频失败文件 top-10：
| Filename | Count |
| --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 147 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 45 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 42 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 25 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 21 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf | 9 |
| 凌云股份-公司深度研究报告热成型电池盒双轮驱动传感器加速布局-25071427页.pdf | 1 |

高频混淆 pair top-10：
| Gold | Top reranked source | Count |
| --- | --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 57 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-造价筑底施工决胜-22041233页.pdf | 15 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 千味央厨-千寻百味乘势而上-22122726页.pdf | 13 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 12 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-二次创业关键节点短中长期看好公司价值-21102062页.pdf | 12 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-公司深度报告走在修复的道路上-25062521页.pdf | 8 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-造价云化成果显著数字施工行稳致远-22112854页.pdf | 7 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 公司研究广联达-波士顿产品矩阵接力成长-2020082139页.pdf | 7 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-深度复盘系列三乘云而上再谱华章历史行情复盘-22060933页.pdf | 5 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页.pdf | 5 |

| Case group | No-rerank status | Rerank status | Count | Interpretation |
| --- | --- | --- | --- | --- |
| rescued | miss | hit | 22 | rerank 有效修复 |
| damaged | hit | miss | 26 | rerank 造成退化 |

广联达相关 badcase: 192
千味央厨相关 badcase: 72

## 9. Recommendations

1. 当前最佳组为 `E5L-R2` / `qwen3_0_6b`，Recall@10 lift=0.0。
2. 如果 lift 为正且 damaged 可控，建议进入 generation/judge；如果 lift 很小，优先做 metadata-aware retrieval。
3. candidate_miss=30，这部分 rerank 无法修复，应优化 hybrid candidate pool、query rewrite 或 metadata filter。
4. damaged=26，若退化明显，应尝试 score blending，而不是完全用 rerank score 覆盖原排序。
5. 广联达/千味央厨等同公司多报告场景建议加入 filename/company/date-aware rerank 特征。
