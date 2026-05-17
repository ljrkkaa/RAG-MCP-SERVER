# AISumerCamp 双库 Rerank 评估报告

## 1. Executive Summary

- PdfLoader index status: `valid`; MinerU index status: `valid`.
- Rerank 模型可用性：minilm=available, bge_m3=available, qwen3_0_6b=available。
- PdfLoader 最优组：`P06B-R2`，Recall@10=0.779661，MRR@10=0.55115。
- MinerU 最优组：`M06B-R2`，Recall@10=0.762712，MRR@10=0.556743。
- 全局最佳组合：`P06B-R2` / `PdfLoader` / `qwen3_0_6b`。
- rescued=68，damaged=51；剩余 badcase 中 candidate_miss=69。
- 建议先基于最佳 rerank 组合进入下一轮 `--generate --judge`，同时继续分析 candidate_miss 与同公司多报告混淆。

## 2. Experiment Setup

- dataset: `AISumerCamp_multiModal_RAG/datas/train.json`
- sample count: `118`
- branch: `exp/rerank2026.5.17`
- evaluation date: `2026-05-17`
- output directory: `/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/results/aisumercamp_qwen3e06b_rerank_eval`
- snapshot directory: `/tmp/aisumercamp_rerank_eval_snapshot.20260517_004454`
- retriever parameters: dense_top_k=50, sparse_top_k=50, fusion_top_k=30, rrf_k=60
- rerank candidate top-k: `30`; final top-k: `10`

## 3. Read-only Index Validation

> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。

| Index | Status | Chroma vectors | BM25 docs | Indexed PDFs | Missing train | Dimension |
| --- | --- | --- | --- | --- | --- | --- |
| pdfloader | valid | 16365 | 16337 | 132 | 0 | 1024 |
| mineru | valid | 5375 | 5375 | 132 | 0 | 1024 |

## 4. Model Validation

| Model | Status | Load ms | Predict ms | Provider | Device | Error |
| --- | --- | --- | --- | --- | --- | --- |
| minilm | available | 2565.888 | 218.243 | cross_encoder | cuda:0 |  |
| bge_m3 | available | 4481.901 | 30.627 | cross_encoder | cuda:0 |  |
| qwen3_0_6b | available | 1876.64 | 164.363 | cross_encoder | cuda:0 |  |

## 5. Rerank Metrics

| Exp | Loader | Model | CandR@30 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | CtxPrec@10 | rescued | damaged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P06B-R0 | PdfLoader | minilm | 0.898305 | 0.288136 | 0.483051 | 0.59322 | 0.728814 | 0.405956 | 0.482513 | 0.270339 | 13 | 11 |
| P06B-R1 | PdfLoader | bge_m3 | 0.898305 | 0.5 | 0.610169 | 0.669492 | 0.762712 | 0.57118 | 0.616311 | 0.310169 | 12 | 6 |
| P06B-R2 | PdfLoader | qwen3_0_6b | 0.898305 | 0.466102 | 0.576271 | 0.686441 | 0.779661 | 0.55115 | 0.605284 | 0.331356 | 13 | 5 |
| M06B-R0 | mineru_cached | minilm | 0.90678 | 0.254237 | 0.355932 | 0.483051 | 0.686441 | 0.347333 | 0.425581 | 0.20678 | 10 | 14 |
| M06B-R1 | mineru_cached | bge_m3 | 0.90678 | 0.449153 | 0.533898 | 0.610169 | 0.720339 | 0.512096 | 0.560362 | 0.274576 | 9 | 9 |
| M06B-R2 | mineru_cached | qwen3_0_6b | 0.90678 | 0.483051 | 0.576271 | 0.644068 | 0.762712 | 0.556743 | 0.604843 | 0.297458 | 11 | 6 |

## 6. Lift Over No-rerank Baseline

| Exp | Loader | Model | Delta R@10 | Delta MRR | Delta nDCG | Delta CtxPrec | Rescued-Damaged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P06B-R0 | PdfLoader | minilm | 0.01695 | -0.089178 | -0.063295 | -0.044068 | 2 |
| P06B-R1 | PdfLoader | bge_m3 | 0.050848 | 0.076046 | 0.070503 | -0.004238 | 6 |
| P06B-R2 | PdfLoader | qwen3_0_6b | 0.067797 | 0.056016 | 0.059476 | 0.016949 | 8 |
| M06B-R0 | mineru_cached | minilm | -0.033898 | -0.189797 | -0.154564 | -0.088135 | -4 |
| M06B-R1 | mineru_cached | bge_m3 | 0.0 | -0.025034 | -0.019783 | -0.020339 | 0 |
| M06B-R2 | mineru_cached | qwen3_0_6b | 0.042373 | 0.019613 | 0.024698 | 0.002543 | 5 |

## 7. Latency and Cost

| Exp | Model | Loader | Retrieval avg ms | Rerank avg ms | Total avg ms | P95 rerank ms | SPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P06B-R0 | minilm | PdfLoader | 1709.382 | 62.364 | 1771.746 | 79.262 | 0.564415 |
| P06B-R1 | bge_m3 | PdfLoader | 1709.382 | 108.506 | 1817.888 | 117.578 | 0.550089 |
| P06B-R2 | qwen3_0_6b | PdfLoader | 1709.382 | 582.591 | 2291.973 | 686.641 | 0.436305 |
| M06B-R0 | minilm | mineru_cached | 880.493 | 56.801 | 937.293 | 74.99 | 1.066902 |
| M06B-R1 | bge_m3 | mineru_cached | 880.493 | 105.014 | 985.506 | 113.462 | 1.014707 |
| M06B-R2 | qwen3_0_6b | mineru_cached | 880.493 | 533.952 | 1414.445 | 668.941 | 0.706991 |

## 8. Bad Case Analysis

按错误类型：
| Error | Count |
| --- | --- |
| same_company_confusion | 210 |
| context_noise | 190 |
| candidate_miss | 69 |
| rerank_ranking_error | 64 |
| rerank_damage | 51 |

按实验组：
| Experiment | Count |
| --- | --- |
| M06B-R0 | 99 |
| P06B-R0 | 97 |
| P06B-R1 | 97 |
| P06B-R2 | 97 |
| M06B-R1 | 97 |
| M06B-R2 | 97 |

高频失败文件 top-10：
| Filename | Count |
| --- | --- |
| 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf | 294 |
| 广联达-深度跟踪报告数字建筑一体化领军-21082339页.pdf | 90 |
| 千味央厨-千寻百味乘势而上-22122726页.pdf | 84 |
| 伊利股份-公司深度报告王者荣耀行稳致远-22021459页.pdf | 54 |
| 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf | 42 |
| 千味央厨-兼具确定性与成长性的速冻面米制品B端龙头-22042629页.pdf | 18 |
| 凌云股份-公司深度研究报告热成型电池盒双轮驱动传感器加速布局-25071427页.pdf | 2 |

| Case group | No-rerank status | Rerank status | Count | Interpretation |
| --- | --- | --- | --- | --- |
| rescued | miss | hit | 68 | rerank 有效修复 |
| damaged | hit | miss | 51 | rerank 造成退化 |

广联达相关 badcase: 384
千味央厨相关 badcase: 144

## 9. Recommendations

1. 默认推荐 `PdfLoader` + `qwen3_0_6b`，以当前 Recall@10/MRR 综合最优为准。
2. 若该组合相对 no-rerank 明显提升，下一步运行生成和 LLM-as-judge。
3. candidate_miss=69，如果仍高，应优化 hybrid candidate pool、query rewrite 或 metadata filter。
4. damaged=51，如果退化明显，应考虑 score blending，而不是完全用 rerank score 覆盖原排序。
5. 广联达/千味央厨等同公司多报告场景建议加入 filename/company/date-aware rerank 特征。
