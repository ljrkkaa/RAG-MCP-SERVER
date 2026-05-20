# AISumerCamp E5-Large Rerank 评估报告

## 1. Executive Summary

- E5-large index status: `valid`.
- Rerank 模型可用性：minilm=available, bge_m3=available, qwen3_0_6b=available。
- 最优 rerank 组：`E5L-R2` / `qwen3_0_6b`，Recall@10=0.745763，MRR@10=0.54542。
- No-rerank baseline：Recall@10=0.720339，MRR@10=0.541953。
- rescued=22，damaged=29，candidate_miss=51。
- 是否进入 generation/judge 取决于最优组相对 E5L-H0 的 Recall/MRR lift 与 latency 成本。

## 2. Experiment Setup

- dataset: `AISumerCamp_multiModal_RAG/datas/train.json`
- sample count: `118`
- branch: `improve`
- evaluation date: `2026-05-20`
- output directory: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/results/aisumercamp_three_collection_eval/e5large_semantic_1000_b32_rerank`
- snapshot directory: `/tmp/aisumercamp_three_collection_eval_rerank_snapshot.20260520_161003`
- source Chroma: `/tmp/aisumercamp_three_collection_eval_snapshot.20260520_160230/chroma/aisumercamp_e5large_semantic_1000_b32`
- source BM25: `/tmp/aisumercamp_three_collection_eval_snapshot.20260520_160230/bm25/aisumercamp_e5large_semantic_1000_b32/aisumercamp_e5large_semantic_1000_b32_bm25.json`
- collection: `aisumercamp_e5large_semantic_1000_b32`
- retriever parameters: dense_top_k=50, sparse_top_k=50, fusion_top_k=30, rrf_k=60
- rerank candidate top-k: `30`; final top-k: `10`

## 3. Read-only Index Validation

> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。

| Status | Chroma vectors | BM25 docs | Indexed PDFs | Missing train | Dimension |
| --- | --- | --- | --- | --- | --- |
| valid | 5810 | 5845 | 132 | 0 | 1024 |

## 4. Model Validation

| Model | Status | Load ms | Predict ms | Provider | Device | Error |
| --- | --- | --- | --- | --- | --- | --- |
| minilm | available | 2789.077 | 204.964 | cross_encoder | cuda:0 |  |
| bge_m3 | available | 3360.561 | 26.024 | cross_encoder | cuda:0 |  |
| qwen3_0_6b | available | 1524.779 | 127.651 | cross_encoder | cuda:0 |  |

## 5. Rerank Metrics

| Exp | Loader | Model | CandR@30 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | rescued | damaged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | mineru_cached | minilm | 0.855932 | 0.29661 | 0.423729 | 0.516949 | 0.644068 | 0.394888 | 0.453953 | 0.214407 | 6 | 15 |
| E5L-R1 | mineru_cached | bge_m3 | 0.855932 | 0.440678 | 0.601695 | 0.661017 | 0.711864 | 0.528995 | 0.573287 | 0.279661 | 7 | 8 |
| E5L-R2 | mineru_cached | qwen3_0_6b | 0.855932 | 0.474576 | 0.567797 | 0.652542 | 0.745763 | 0.54542 | 0.592318 | 0.29322 | 9 | 6 |

## 6. Lift Over E5-large No-rerank Baseline

| Exp | Loader | Model | Delta R@10 | Delta MRR | Delta nDCG | Delta CtxPrec | Rescued-Damaged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | mineru_cached | minilm | -0.076271 | -0.147065 | -0.129464 | -0.065254 | -9 |
| E5L-R1 | mineru_cached | bge_m3 | -0.008475 | -0.012958 | -0.01013 | 0.0 | -1 |
| E5L-R2 | mineru_cached | qwen3_0_6b | 0.025424 | 0.003467 | 0.008901 | 0.013559 | 3 |

## 7. Latency and Cost

| Exp | Model | Loader | Retrieval avg ms | Rerank avg ms | Total avg ms | P95 rerank ms | SPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | minilm | mineru_cached | 255.933 | 51.136 | 307.07 | 59.406 | 3.256591 |
| E5L-R1 | bge_m3 | mineru_cached | 255.933 | 104.519 | 360.452 | 112.939 | 2.774294 |
| E5L-R2 | qwen3_0_6b | mineru_cached | 255.933 | 416.494 | 672.427 | 476.866 | 1.48715 |

## 8. Bad Case Analysis

按错误类型：
| Error | Count |
| --- | --- |
| same_company_confusion | 103 |
| context_noise | 83 |
| candidate_miss | 51 |
| rerank_damage | 29 |
| rerank_ranking_error | 26 |

按实验组：
| Experiment | Count |
| --- | --- |
| E5L-R0 | 99 |
| E5L-R2 | 97 |
| E5L-R1 | 96 |

高频失败文件 top-10：
| Filename | Count |
| --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 146 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 45 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 42 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 26 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 21 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf | 9 |
| 凌云股份-公司深度研究报告热成型电池盒双轮驱动传感器加速布局-25071427页.pdf | 3 |

高频混淆 pair top-10：
| Gold | Top reranked source | Count |
| --- | --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 54 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-跟踪报告数字建筑龙头五问五答-21120815页.pdf | 13 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 13 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-造价筑底施工决胜-22041233页.pdf | 10 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-造价云化成果显著数字施工行稳致远-22112854页.pdf | 9 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 千味央厨-千寻百味乘势而上-22122726页.pdf | 8 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 广联达-造价云化成果显著数字施工行稳致远-22112854页.pdf | 8 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 千味央厨-公司深度报告打造央厨之道服务千万餐饮-22121364页.pdf | 6 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 公司研究广联达-首次覆盖造价施工业务为基向建筑信息化龙头平台迈进-2020093033页.pdf | 5 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-二次创业关键节点短中长期看好公司价值-21102062页.pdf | 5 |

| Case group | No-rerank status | Rerank status | Count | Interpretation |
| --- | --- | --- | --- | --- |
| rescued | miss | hit | 22 | rerank 有效修复 |
| damaged | hit | miss | 29 | rerank 造成退化 |

广联达相关 badcase: 191
千味央厨相关 badcase: 72

## 9. Recommendations

1. 当前最佳组为 `E5L-R2` / `qwen3_0_6b`，Recall@10 lift=0.025424。
2. 如果 lift 为正且 damaged 可控，建议进入 generation/judge；如果 lift 很小，优先做 metadata-aware retrieval。
3. candidate_miss=51，这部分 rerank 无法修复，应优化 hybrid candidate pool、query rewrite 或 metadata filter。
4. damaged=29，若退化明显，应尝试 score blending，而不是完全用 rerank score 覆盖原排序。
5. 广联达/千味央厨等同公司多报告场景建议加入 filename/company/date-aware rerank 特征。
