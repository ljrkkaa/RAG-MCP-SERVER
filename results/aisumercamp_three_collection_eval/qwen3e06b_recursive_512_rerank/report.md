# AISumerCamp E5-Large Rerank 评估报告

## 1. Executive Summary

- E5-large index status: `valid`.
- Rerank 模型可用性：minilm=available, bge_m3=available, qwen3_0_6b=available。
- 最优 rerank 组：`E5L-R0` / `minilm`，Recall@10=0.754237，MRR@10=0.391253。
- No-rerank baseline：Recall@10=0.779661，MRR@10=0.530387。
- rescued=24，damaged=41，candidate_miss=15。
- 是否进入 generation/judge 取决于最优组相对 E5L-H0 的 Recall/MRR lift 与 latency 成本。

## 2. Experiment Setup

- dataset: `AISumerCamp_multiModal_RAG/datas/train.json`
- sample count: `118`
- branch: `improve`
- evaluation date: `2026-05-20`
- output directory: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/results/aisumercamp_three_collection_eval/qwen3e06b_recursive_512_rerank`
- snapshot directory: `/tmp/aisumercamp_three_collection_eval_rerank_snapshot.20260520_161216`
- source Chroma: `/tmp/aisumercamp_three_collection_eval_snapshot.20260520_160230/chroma/aisumercamp_qwen3e06b_recursive_512`
- source BM25: `/tmp/aisumercamp_three_collection_eval_snapshot.20260520_160230/bm25/aisumercamp_qwen3e06b_recursive_512/aisumercamp_qwen3e06b_recursive_512_bm25.json`
- collection: `aisumercamp_qwen3e06b_recursive_512`
- retriever parameters: dense_top_k=50, sparse_top_k=50, fusion_top_k=30, rrf_k=60
- rerank candidate top-k: `30`; final top-k: `10`

## 3. Read-only Index Validation

> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。

| Status | Chroma vectors | BM25 docs | Indexed PDFs | Missing train | Dimension |
| --- | --- | --- | --- | --- | --- |
| valid | 6163 | 6163 | 131 | 0 | 1024 |

## 4. Model Validation

| Model | Status | Load ms | Predict ms | Provider | Device | Error |
| --- | --- | --- | --- | --- | --- | --- |
| minilm | available | 2315.714 | 252.43 | cross_encoder | cuda:0 |  |
| bge_m3 | available | 3805.877 | 26.792 | cross_encoder | cuda:0 |  |
| qwen3_0_6b | available | 2047.635 | 142.079 | cross_encoder | cuda:0 |  |

## 5. Rerank Metrics

| Exp | Loader | Model | CandR@30 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | rescued | damaged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | mineru_cached | minilm | 0.957627 | 0.262712 | 0.466102 | 0.559322 | 0.754237 | 0.391253 | 0.476041 | 0.211864 | 12 | 15 |
| E5L-R1 | mineru_cached | bge_m3 | 0.957627 | 0.415254 | 0.559322 | 0.576271 | 0.711864 | 0.500464 | 0.550024 | 0.279661 | 6 | 14 |
| E5L-R2 | mineru_cached | qwen3_0_6b | 0.957627 | 0.491525 | 0.601695 | 0.661017 | 0.728814 | 0.562604 | 0.602347 | 0.310169 | 6 | 12 |

## 6. Lift Over E5-large No-rerank Baseline

| Exp | Loader | Model | Delta R@10 | Delta MRR | Delta nDCG | Delta CtxPrec | Rescued-Damaged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | mineru_cached | minilm | -0.025424 | -0.139134 | -0.111582 | -0.083899 | -3 |
| E5L-R1 | mineru_cached | bge_m3 | -0.067797 | -0.029923 | -0.037599 | -0.016102 | -8 |
| E5L-R2 | mineru_cached | qwen3_0_6b | -0.050847 | 0.032217 | 0.014724 | 0.014406 | -6 |

## 7. Latency and Cost

| Exp | Model | Loader | Retrieval avg ms | Rerank avg ms | Total avg ms | P95 rerank ms | SPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E5L-R0 | minilm | mineru_cached | 224.797 | 46.25 | 271.047 | 51.741 | 3.689396 |
| E5L-R1 | bge_m3 | mineru_cached | 224.797 | 80.26 | 305.057 | 88.808 | 3.278081 |
| E5L-R2 | qwen3_0_6b | mineru_cached | 224.797 | 242.962 | 467.758 | 255.993 | 2.137856 |

## 8. Bad Case Analysis

按错误类型：
| Error | Count |
| --- | --- |
| context_noise | 102 |
| same_company_confusion | 95 |
| rerank_damage | 41 |
| rerank_ranking_error | 39 |
| candidate_miss | 15 |

按实验组：
| Experiment | Count |
| --- | --- |
| E5L-R0 | 98 |
| E5L-R1 | 97 |
| E5L-R2 | 97 |

高频失败文件 top-10：
| Filename | Count |
| --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 147 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 45 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 42 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 27 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 21 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf | 9 |
| 凌云股份-公司深度研究报告热成型电池盒双轮驱动传感器加速布局-25071427页.pdf | 1 |

高频混淆 pair top-10：
| Gold | Top reranked source | Count |
| --- | --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 53 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-造价筑底施工决胜-22041233页.pdf | 15 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-二次创业关键节点短中长期看好公司价值-21102062页.pdf | 15 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 14 |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 广联达-公司深度报告开启新增长极-22022246页.pdf | 12 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 千味央厨-千寻百味乘势而上-22122726页.pdf | 9 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 千味央厨-公司深度报告打造央厨之道服务千万餐饮-22121364页.pdf | 6 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 广联达-公司深度报告四小龙有望成为施工百亿市场增长引擎-24050531页.pdf | 6 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 广联达-深度跟踪报告设计助推数字建筑一体化落地-22031838页.pdf | 6 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 千味央厨-公司深度报告打造央厨之道服务千万餐饮-22121364页.pdf | 5 |

| Case group | No-rerank status | Rerank status | Count | Interpretation |
| --- | --- | --- | --- | --- |
| rescued | miss | hit | 24 | rerank 有效修复 |
| damaged | hit | miss | 41 | rerank 造成退化 |

广联达相关 badcase: 192
千味央厨相关 badcase: 72

## 9. Recommendations

1. 当前最佳组为 `E5L-R0` / `minilm`，Recall@10 lift=-0.025424。
2. 如果 lift 为正且 damaged 可控，建议进入 generation/judge；如果 lift 很小，优先做 metadata-aware retrieval。
3. candidate_miss=15，这部分 rerank 无法修复，应优化 hybrid candidate pool、query rewrite 或 metadata filter。
4. damaged=41，若退化明显，应尝试 score blending，而不是完全用 rerank score 覆盖原排序。
5. 广联达/千味央厨等同公司多报告场景建议加入 filename/company/date-aware rerank 特征。
