# AISumerCamp 两库只读评测结果报告

## 1. 执行摘要

- 两个 collection 均完成 retrieval-only 与 rerank 评估；评估读取 `/tmp` 快照，结果写入 `results/aisumercamp_two_collection_eval/`。
- 两个 chunk collection 均为 6163 vectors、BM25 6163 docs、embedding dimension 1024，train 标注样本 `missing_train_filenames=0`。
- `hier_meta_union` 的 doc-stage collection 存在且 count=132，但专用 hierarchical evaluator 因 doc profile `profile_version` 校验失败提前停止；本轮不能证明 hierarchical retrieval 有效。
- no-rerank 阶段 Recall@10 最高的是 `hier_meta_union` 的普通 Hybrid 兼容路径，Recall@10=0.90678。
- no-rerank 阶段 MRR@10 最高的是 `hier_meta_union` 的普通 Hybrid 兼容路径，MRR@10=0.733942。
- rerank 阶段 MRR@10 最高的是 `e5large_hier_meta_union` / `qwen3_0_6b`，MRR@10=0.643123。
- 不建议直接用 rerank top-10 替代 no-rerank top-10：两个库的 Qwen3 reranker 均出现 damaged@10 大于 rescued@10。
- 建议进入生成评估的主线是 `hier_meta_union` 的 no-rerank Hybrid 兼容路径；主要风险是 hierarchical 路径未被本轮验证。

## 2. 只读合规记录

- 评估快照目录：`/tmp/aisumercamp_two_collection_eval_snapshot.20260520_190321`。
- 原始 Chroma 路径：`data/db/chroma/aisumercamp_e5large_hier_meta_union`、`data/db/chroma/aisumercamp_e5large_contextual_main`。
- 原始 BM25 路径：`data/db/bm25/aisumercamp_e5large_hier_meta_union/..._bm25.json`、`data/db/bm25/aisumercamp_e5large_contextual_main/..._bm25.json`。
- 输出目录：`results/aisumercamp_two_collection_eval/`。
- ingestion 进程检查：两次进程检查仅命中当前 `ps`/`rg` 检查命令本身，未发现真实 ingestion 进程。
- 本轮未运行 `scripts/ingest.py`，未运行 `scripts/run_aisumercamp_experiment_ingestions.sh`，未重建 collection，未修改 Chroma、BM25、MinerU cache 或 image index。

## 3. 索引校验结果

| collection | Chroma chunk vectors | doc-stage vectors | BM25 docs | indexed PDFs | missing train filenames | validation status | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aisumercamp_e5large_hier_meta_union | 6163 | 132 | 6163 | 131 | 0 | valid | doc-stage 存在，但 hierarchical evaluator 因 profile_version 未通过 |
| aisumercamp_e5large_contextual_main | 6163 | 不适用 | 6163 | 131 | 0 | valid | chunk 侧 131/132，train 不受影响 |

`hier_meta_union` 的 doc-stage count 为 132。两个 chunk collection 的 indexed PDFs 都是 131，缺失文件为 `广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页.pdf`；由于两个 train manifest 的 `missing_train_filenames=0`，本轮 train 集不受该 coverage 缺口影响。

## 4. 配置差异与实验假设

`contextual_main` 是普通 chunk-level Hybrid baseline：E5-large embedding、MinerU cache、recursive 512/80 chunk、Dense + BM25 + RRF。`hier_meta_union` 的配置目标是在同样 embedding、loader 和 chunk 参数上增加 doc-stage + chunk-stage 的层级检索：先用文档 profile/metadata 定位候选报告，再在候选报告中做 chunk 检索，并通过 `candidate_union` 保留文档阶段候选。

`restrict_to_candidate_docs` 旨在减少同公司多报告混淆；`candidate_union` 旨在避免只看 chunk 分数漏掉 doc-stage 命中的报告；`per_doc_cap` 控制单文档候选占比；`doc_candidate_boost` 给 doc-stage 命中文档轻量加权。本轮由于 hierarchical evaluator 未通过 profile_version 校验，最终指标只能代表该 collection 在普通 Hybrid 兼容路径下的表现。

## 5. no-rerank 检索结果

| collection | retrieval mode | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | Context Precision@10 | Context Recall@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aisumercamp_e5large_hier_meta_union | hybrid-compatible | 0.652542 | 0.79661 | 0.855932 | 0.90678 | 0.733942 | 0.775509 | 0.430508 | 0.90678 |
| aisumercamp_e5large_contextual_main | hybrid | 0.415254 | 0.567797 | 0.627119 | 0.762712 | 0.51932 | 0.577094 | 0.305085 | 0.762712 |

Top-10 覆盖方面，`hier_meta_union` 普通 Hybrid 兼容路径 Recall@10=0.90678，高于 `contextual_main` 的 0.762712。这意味着在不生成答案时，前者更稳定地把正确报告放入生成上下文候选。

MRR 方面，`hier_meta_union` MRR@10=0.733942，高于 `contextual_main` 的 0.51932。这说明正确文件不仅更常出现，而且更靠前，对后续截断到较少上下文时更有利。

Context Precision 方面，`hier_meta_union` 为 0.430508，高于 `contextual_main` 的 0.305085。这意味着 top-10 中来自正确文件的 chunk 占比更高，后续生成阶段受到无关报告干扰的风险更低。

## 6. 层级检索诊断

本轮没有可用的 `hierarchical_diagnostics.csv`。专用 hierarchical evaluator 读取快照后确认 `aisumercamp_docs_e5_meta` count=132、embedding dimension=1024，但因 doc profile `profile_version` 校验未通过而返回 `invalid_doc_profile`。因此本轮只能说明 `hier_meta_union` collection 在当前普通 Hybrid 兼容路径下的检索表现，不能证明 hierarchical retrieval 或 candidate_union 有效。

缺失诊断导致以下结论不能得出：`doc_stage_recall@20`、`doc_stage_rank` 分布、`candidate_union_gain@10`、`fallback_count`。同公司混淆只能从普通 Hybrid badcase 观察：`hier_meta_union` hybrid badcase 中同公司混淆 11 条，代表样本：train-0051 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0068 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0070 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；`contextual_main` hybrid badcase 中同公司混淆 28 条，代表样本：train-0022 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0026 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0029 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf。

## 7. Rerank 结果

| collection | reranker | candidate_recall@30 | R@1 | R@10 | MRR@10 | nDCG@10 | Context Precision@10 | rescued@10 | damaged@10 | rerank_avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e5large_hier_meta_union | minilm | 0.957627 | 0.423729 | 0.779661 | 0.522747 | 0.583342 | 0.361017 | 2 | 17 | 39.59 |
| e5large_hier_meta_union | bge_m3 | 0.957627 | 0.483051 | 0.855932 | 0.588539 | 0.651904 | 0.363559 | 3 | 9 | 73.878 |
| e5large_hier_meta_union | qwen3_0_6b | 0.957627 | 0.516949 | 0.881356 | 0.643123 | 0.700993 | 0.398305 | 3 | 6 | 224.737 |
| e5large_contextual_main | minilm | 0.932203 | 0.313559 | 0.745763 | 0.440705 | 0.513149 | 0.231356 | 12 | 14 | 40.853 |
| e5large_contextual_main | bge_m3 | 0.932203 | 0.432203 | 0.737288 | 0.515614 | 0.567376 | 0.29322 | 5 | 8 | 75.631 |
| e5large_contextual_main | qwen3_0_6b | 0.932203 | 0.483051 | 0.737288 | 0.56785 | 0.609047 | 0.311017 | 6 | 9 | 226.338 |

MRR@10 最高的 reranker 是 `e5large_hier_meta_union` / `qwen3_0_6b`，MRR@10=0.643123。R@10 最高的 rerank 组合也是 `e5large_hier_meta_union` / `qwen3_0_6b`，R@10=0.881356。

Rerank 没有带来 top-10 覆盖净收益：`hier_meta_union` 的 Qwen3 reranker rescued@10=3、damaged@10=6；`contextual_main` 的 Qwen3 reranker rescued@10=6、damaged@10=9。Qwen3 能提高排序信号，但在两个库中都降低了 Recall@10，因此可用于提高排序或辅助 score blending，不宜直接作为唯一 top-10 裁剪依据。

## 8. 与前三库结果对比

| group | collection | stage | best model / mode | R@10 | MRR@10 | nDCG@10 | comment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 前三库最佳 no-rerank R@10 | aisumercamp_qwen3e06b_recursive_512 | hybrid_no_rerank | hybrid | 0.779661 | 0.530387 | 0.587623 | 旧结果 Recall@10 参考线 |
| 前三库最佳 no-rerank MRR | aisumercamp_e5large_semantic_1000_b32 | hybrid_no_rerank | hybrid | 0.720339 | 0.541953 | 0.583417 | 旧结果 MRR 参考线 |
| 前三库最佳 rerank MRR | aisumercamp_e5large_hybrid_main | rerank | qwen3_0_6b | 0.737288 | 0.565026 | 0.606763 | 旧 rerank 参考线 |
| 两库最佳 no-rerank | aisumercamp_e5large_hier_meta_union | hybrid_no_rerank | hybrid-compatible | 0.90678 | 0.733942 | 0.775509 | 超过前三库 no-rerank Recall@10 和 MRR@10 |
| 两库最佳 rerank | aisumercamp_e5large_hier_meta_union | rerank | qwen3_0_6b | 0.881356 | 0.643123 | 0.700993 | MRR 高于旧 rerank，但低于本轮 no-rerank best |

`hier_meta_union` no-rerank Hybrid 兼容路径的 Recall@10=0.90678，超过前三库最佳 no-rerank Recall@10=0.779661；MRR@10=0.733942，也超过前三库最佳 no-rerank MRR@10=0.541953。前三库最佳 rerank MRR@10=0.565026，本轮最佳 rerank MRR@10=0.643123，但仍低于本轮 no-rerank `hier_meta_union` 的 0.733942。

## 9. Badcase 分类

| 类别 | 数量 | 代表样本 |
| --- | --- | --- |
| candidate miss / no-rerank top10 miss: hier_meta_union | 11 | train-0051 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0068 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0070 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| candidate miss / no-rerank top10 miss: contextual_main | 28 | train-0022 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0026 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0029 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| doc-stage miss | 不可计算 | hierarchical_diagnostics.csv 缺失 |
| ranking error | 不可精确计算 | 需要 top-30 与 top-10 分离诊断；本轮普通 badcases 只记录 top-10 miss |
| same-company confusion: hier_meta_union | 11 | train-0051 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0068 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0070 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| same-company confusion: contextual_main | 28 | train-0022 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0026 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0029 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| coverage miss | 0 | train_manifest 中 source_pdf_indexed=false 为 0 |
| rerank rescued: hier_meta_union | 8 | train-0051 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0086 千味央厨-厨之道央泱食材中有千味结-21090631页.pdf；train-0051 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| rerank damaged: hier_meta_union | 32 | train-0026 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0047 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0058 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| rerank rescued: contextual_main | 23 | train-0026 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0029 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0030 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |
| rerank damaged: contextual_main | 31 | train-0046 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0047 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf；train-0058 广联达-再谈广联达当前时点下如何看待其三条增长曲线-220217131页.pdf |

## 10. 推荐结论

- 最高 Recall@10：推荐 `aisumercamp_e5large_hier_meta_union` 的 no-rerank Hybrid 兼容路径，Recall@10=0.90678。
- 最高 MRR@10：推荐 `aisumercamp_e5large_hier_meta_union` 的 no-rerank Hybrid 兼容路径，MRR@10=0.733942；rerank 最高 MRR@10 只有 0.643123。
- 覆盖最稳：两个 chunk collection 的 train 覆盖均为 118/118；`hier_meta_union` 额外有 doc-stage 132，但 chunk indexed PDFs 仍为 131。
- 进入生成评估：优先 `hier_meta_union` no-rerank Hybrid 兼容路径；如果要验证层级收益，先修正 hierarchical evaluator 对现有 doc profile 版本的兼容校验，再单独跑 hierarchical path。
- 不推荐组合：不推荐直接用任一 reranker 的 top-10 作为唯一上下文，原因是 Qwen3、BGE、MiniLM 在两库中均有 damaged@10，且 `hier_meta_union` no-rerank Recall@10 高于所有 rerank 结果。

## 11. 下一步

- 不急于补齐 `contextual_main` 缺失 PDF，因为本轮 train 集缺失样本数为 0；如进入全量业务评测，再补齐 `广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页.pdf`。
- 需要单独实现或修正 hierarchical eval runner：当前 `profile_version == filename_ollama_v1` 的硬校验阻止了已有 doc-stage collection 的评估。
- 建议先用 `hier_meta_union` no-rerank Hybrid 兼容路径进入 generation + judge，作为当前最高召回和最高 MRR 的主线。
- 建议把 best retrieval config 固化为正式实验配置，同时保留 top-30 candidate 给后续 score blending，而不是 rerank 后直接裁成 top-10。
