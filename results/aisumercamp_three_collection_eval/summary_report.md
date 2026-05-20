# AISumerCamp 三库只读评测结果报告

## 1. 执行摘要

本轮按照 `docs/aisumercamp-three-collection-readonly-evaluation-plan.md` 对 3 个已入库 collection 做了只读评测：

- `aisumercamp_e5large_hybrid_main`
- `aisumercamp_e5large_semantic_1000_b32`
- `aisumercamp_qwen3e06b_recursive_512`

评测分两阶段完成：

1. Hybrid no-rerank：使用 Dense + BM25 + RRF 的混合检索，评估 top-10 文件级命中质量。
2. Hybrid + rerank：在 Hybrid RRF top-30 候选池上分别使用 MiniLM、BGE v2-m3、Qwen3-Reranker-0.6B 做重排，再评估 top-10。

本轮没有运行 ingestion，没有执行 `scripts/ingest.py`，没有执行 `scripts/run_aisumercamp_experiment_ingestions.sh`，也没有改原始 Chroma / BM25 数据库。评测时先把索引复制到 `/tmp` 快照，再让评测脚本读取快照目录。

主要结论：

- 如果只看 Hybrid no-rerank 的 `Filename Recall@10`，`aisumercamp_qwen3e06b_recursive_512` 最好，达到 `0.779661`。
- 如果只看 Hybrid no-rerank 的 `MRR@10`，`aisumercamp_e5large_semantic_1000_b32` 最好，达到 `0.541953`。
- 如果看 rerank 后的 `MRR@10`，`aisumercamp_e5large_hybrid_main + qwen3_0_6b` 最好，达到 `0.565026`。
- Qwen3 reranker 在三个 collection 上都给出了最高的 rerank 后 `MRR@10`，但并没有全面提升 `Filename Recall@10`。
- `aisumercamp_qwen3e06b_recursive_512` 虽然索引覆盖为 131/132 个 PDF，但 `missing_train_filenames = 0`，说明缺失的 PDF 不在本轮 train 标注样本中，本轮指标不受该缺失影响。

## 2. 只读合规记录

本轮评测遵守“不改数据库”的约束。

原始索引目录没有被评测脚本直接作为写入目标：


| 类型   | 原始路径                                                                                             |
| -------- | ------------------------------------------------------------------------------------------------------ |
| Chroma | `data/db/chroma/aisumercamp_e5large_hybrid_main`                                                     |
| Chroma | `data/db/chroma/aisumercamp_e5large_semantic_1000_b32`                                               |
| Chroma | `data/db/chroma/aisumercamp_qwen3e06b_recursive_512`                                                 |
| BM25   | `data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json`             |
| BM25   | `data/db/bm25/aisumercamp_e5large_semantic_1000_b32/aisumercamp_e5large_semantic_1000_b32_bm25.json` |
| BM25   | `data/db/bm25/aisumercamp_qwen3e06b_recursive_512/aisumercamp_qwen3e06b_recursive_512_bm25.json`     |

统一使用的第一阶段快照目录：

```text
/tmp/aisumercamp_three_collection_eval_snapshot.20260520_160230
```

结果输出目录：

```text
results/aisumercamp_three_collection_eval/
```

汇总结果文件：

```text
results/aisumercamp_three_collection_eval/summary_metrics.csv
results/aisumercamp_three_collection_eval/summary_report.md
```

评测结束后检查过运行进程，没有遗留的 `run_aisumercamp_qwen3e06b_eval.py`、`run_aisumercamp_e5large_rerank_eval.py`、`scripts/ingest.py` 或 `run_aisumercamp_experiment_ingestions.sh` 进程。

## 3. 评测数据与指标口径

评测样本固定为：

```text
AISumerCamp_multiModal_RAG/datas/train.json
```

本轮样本数为 118 条。

由于不同 collection 使用的 chunking 策略不同，chunk 粒度和页码 metadata 不一定完全可比，所以主指标采用文件级命中：

- `Filename Recall@1`：top-1 是否包含正确 PDF 文件。
- `Filename Recall@3`：top-3 是否包含正确 PDF 文件。
- `Filename Recall@5`：top-5 是否包含正确 PDF 文件。
- `Filename Recall@10`：top-10 是否包含正确 PDF 文件。
- `MRR@10`：正确 PDF 首次出现位置的倒数均值，越高说明正确文件越靠前。
- `nDCG@10`：文件级相关性排序质量。
- `Context Precision@10`：top-10 chunk 中来自正确 PDF 的比例。
- `Context Recall@10`：当前文件级标注下等价于 `Filename Recall@10`。

Rerank 阶段额外关注：

- `candidate_recall@30`：Hybrid RRF top-30 候选池是否包含正确 PDF。
- `rescued@10`：no-rerank 没命中、rerank 后命中的样本数。
- `damaged@10`：no-rerank 命中、rerank 后反而未命中的样本数。
- `rerank_avg_latency_ms`：每条样本平均 rerank 耗时。

## 4. 索引校验结果

三个 collection 都通过了基础只读校验：

- Chroma count > 0。
- embedding dimension = 1024。
- BM25 num_docs > 0。
- BM25 chunk id 可以回查 Chroma。
- train 集标注文件覆盖检查通过。


| Collection                              | Chroma vectors | BM25 docs | Indexed PDFs | Missing train filenames | 校验状态 |
| ----------------------------------------- | ---------------: | ----------: | -------------: | ------------------------: | ---------- |
| `aisumercamp_e5large_hybrid_main`       |           6265 |      6264 |          132 |                       0 | valid    |
| `aisumercamp_e5large_semantic_1000_b32` |           5810 |      5845 |          132 |                       0 | valid    |
| `aisumercamp_qwen3e06b_recursive_512`   |           6163 |      6163 |          131 |                       0 | valid    |

需要注意的是，`aisumercamp_qwen3e06b_recursive_512` 的 indexed PDF 数量为 131，不是完整的 132。缺失的是之前检查出的：

```text
广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页
```

但该文件没有出现在本轮 train 标注所需文件中，因此 `missing_train_filenames = 0`。所以本轮评测可以把它纳入横向比较，但后续如果要做全量数据质量验收，仍然需要单独处理这个缺口。

## 5. Hybrid no-rerank 结果


| Collection                              | Indexed PDFs |      R@1 |      R@3 |      R@5 |     R@10 |   MRR@10 |  nDCG@10 | CtxPrec@10 |
| ----------------------------------------- | -------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----------: |
| `aisumercamp_e5large_hybrid_main`       |          132 | 0.406780 | 0.559322 | 0.635593 | 0.762712 | 0.511199 | 0.570900 |   0.307627 |
| `aisumercamp_e5large_semantic_1000_b32` |          132 | 0.483051 | 0.567797 | 0.593220 | 0.720339 | 0.541953 | 0.583417 |   0.279661 |
| `aisumercamp_qwen3e06b_recursive_512`   |          131 | 0.457627 | 0.542373 | 0.627119 | 0.779661 | 0.530387 | 0.587623 |   0.295763 |

### 5.1 结果解读

`aisumercamp_qwen3e06b_recursive_512` 的 `Recall@10` 最高，为 `0.779661`。这说明如果只关心 top-10 里是否能找到正确文件，它是三者里最强的 no-rerank 配置。

`aisumercamp_e5large_semantic_1000_b32` 的 `Recall@1` 和 `MRR@10` 最高，分别为 `0.483051` 和 `0.541953`。这说明它更容易把正确文件排在靠前位置，但 top-10 覆盖不如 `qwen3e06b_recursive_512`。

`aisumercamp_e5large_hybrid_main` 的 `Context Precision@10` 最高，为 `0.307627`。这说明它 top-10 中来自正确 PDF 的 chunk 比例略高，适合作为更稳的完整覆盖 baseline。

### 5.2 第一阶段结论

如果后续不使用 rerank：

- 追求最高 top-10 命中率：优先选 `aisumercamp_qwen3e06b_recursive_512`。
- 追求正确文件更靠前：优先看 `aisumercamp_e5large_semantic_1000_b32`。
- 追求完整 132/132 PDF 覆盖和较稳定的 context precision：优先选 `aisumercamp_e5large_hybrid_main`。

## 6. Rerank 结果

本轮对每个 collection 的 Hybrid RRF top-30 候选池做 rerank，评估 3 个 reranker：

- `minilm`：`cross-encoder/ms-marco-MiniLM-L-6-v2`
- `bge_m3`：`BAAI/bge-reranker-v2-m3`
- `qwen3_0_6b`：`Qwen/Qwen3-Reranker-0.6B`


| Collection                              | Reranker     | CandR@30 |      R@1 |     R@10 |   MRR@10 |  nDCG@10 | CtxPrec@10 | Rescued | Damaged | Rerank ms |
| ----------------------------------------- | -------------- | ---------: | ---------: | ---------: | ---------: | ---------: | -----------: | --------: | --------: | ----------: |
| `aisumercamp_e5large_hybrid_main`       | `minilm`     | 0.932203 | 0.305085 | 0.745763 | 0.432775 | 0.506876 |   0.230508 |      12 |      14 |    47.766 |
| `aisumercamp_e5large_hybrid_main`       | `bge_m3`     | 0.932203 | 0.423729 | 0.720339 | 0.509598 | 0.559202 |   0.289831 |       4 |       9 |    80.895 |
| `aisumercamp_e5large_hybrid_main`       | `qwen3_0_6b` | 0.932203 | 0.483051 | 0.737288 | 0.565026 | 0.606763 |   0.310169 |       6 |       9 |   242.782 |
| `aisumercamp_e5large_semantic_1000_b32` | `minilm`     | 0.855932 | 0.296610 | 0.644068 | 0.394888 | 0.453953 |   0.214407 |       6 |      15 |    51.136 |
| `aisumercamp_e5large_semantic_1000_b32` | `bge_m3`     | 0.855932 | 0.440678 | 0.711864 | 0.528995 | 0.573287 |   0.279661 |       7 |       8 |   104.519 |
| `aisumercamp_e5large_semantic_1000_b32` | `qwen3_0_6b` | 0.855932 | 0.474576 | 0.745763 | 0.545420 | 0.592318 |   0.293220 |       9 |       6 |   416.494 |
| `aisumercamp_qwen3e06b_recursive_512`   | `minilm`     | 0.957627 | 0.262712 | 0.754237 | 0.391253 | 0.476041 |   0.211864 |      12 |      15 |    46.250 |
| `aisumercamp_qwen3e06b_recursive_512`   | `bge_m3`     | 0.957627 | 0.415254 | 0.711864 | 0.500464 | 0.550024 |   0.279661 |       6 |      14 |    80.260 |
| `aisumercamp_qwen3e06b_recursive_512`   | `qwen3_0_6b` | 0.957627 | 0.491525 | 0.728814 | 0.562604 | 0.602347 |   0.310169 |       6 |      12 |   242.962 |

### 6.1 Rerank 总体观察

Qwen3 reranker 在三个 collection 上都拿到了最高的 `MRR@10`：


| Collection                              | 最好 reranker | Rerank MRR@10 |
| ----------------------------------------- | --------------- | --------------: |
| `aisumercamp_e5large_hybrid_main`       | `qwen3_0_6b`  |      0.565026 |
| `aisumercamp_e5large_semantic_1000_b32` | `qwen3_0_6b`  |      0.545420 |
| `aisumercamp_qwen3e06b_recursive_512`   | `qwen3_0_6b`  |      0.562604 |

这说明 Qwen3 reranker 对“把正确文件排得更靠前”有稳定帮助。

但 rerank 对 `Recall@10` 的提升并不稳定：


| Collection                              | Hybrid R@10 | Qwen3 rerank R@10 |      变化 |
| ----------------------------------------- | ------------: | ------------------: | ----------: |
| `aisumercamp_e5large_hybrid_main`       |    0.762712 |          0.737288 | -0.025424 |
| `aisumercamp_e5large_semantic_1000_b32` |    0.720339 |          0.745763 | +0.025424 |
| `aisumercamp_qwen3e06b_recursive_512`   |    0.779661 |          0.728814 | -0.050847 |

也就是说，rerank 更像是在改善排序质量，而不是稳定扩大 top-10 命中覆盖。

### 6.2 Candidate recall 解读

Hybrid top-30 候选池的 `candidate_recall@30` 分别是：


| Collection                              | Candidate Recall@30 |
| ----------------------------------------- | --------------------: |
| `aisumercamp_e5large_hybrid_main`       |            0.932203 |
| `aisumercamp_e5large_semantic_1000_b32` |            0.855932 |
| `aisumercamp_qwen3e06b_recursive_512`   |            0.957627 |

`aisumercamp_qwen3e06b_recursive_512` 的 candidate recall 最高，说明它召回候选池质量很好，正确文件进入 top-30 的概率最高。但 rerank 后 R@10 下降，说明问题不在候选池，而在 reranker 把部分原本 top-10 内的正确文件排出去了。

`aisumercamp_e5large_semantic_1000_b32` 的 candidate recall 最低，但 Qwen3 rerank 仍然能把 R@10 从 `0.720339` 提升到 `0.745763`，说明它的候选池虽然窄一些，但 rerank 对已有候选排序有正向作用。

### 6.3 Rescued / Damaged 解读

`rescued@10` 表示 rerank 修复了多少 no-rerank 未命中的样本，`damaged@10` 表示 rerank 破坏了多少 no-rerank 已命中的样本。

Qwen3 reranker 的表现：


| Collection                              | Rescued | Damaged | 净变化 |
| ----------------------------------------- | --------: | --------: | -------: |
| `aisumercamp_e5large_hybrid_main`       |       6 |       9 |     -3 |
| `aisumercamp_e5large_semantic_1000_b32` |       9 |       6 |     +3 |
| `aisumercamp_qwen3e06b_recursive_512`   |       6 |      12 |     -6 |

这和 R@10 变化一致：只有 `aisumercamp_e5large_semantic_1000_b32` 在 Qwen3 rerank 后净收益为正。

## 7. 横向推荐

### 7.1 如果目标是最高 Recall@10

推荐：

```text
aisumercamp_qwen3e06b_recursive_512，Hybrid no-rerank
```

理由：

- Hybrid R@10 = `0.779661`，三库最高。
- Candidate Recall@30 = `0.957627`，候选池覆盖最好。
- 缺失的 1 个 indexed PDF 不在 train 标注中，本轮指标不受影响。

风险：

- Indexed PDF 只有 131/132，后续如果评估集扩大，可能暴露 coverage 缺口。
- Rerank 后 R@10 下降，不建议直接在该 collection 上启用 Qwen3 rerank 作为默认 top-10 输出。

### 7.2 如果目标是更好的排序位置

推荐：

```text
aisumercamp_e5large_hybrid_main + qwen3_0_6b rerank
```

理由：

- Rerank 后 MRR@10 = `0.565026`，本轮所有组合最高。
- Rerank 后 R@1 = `0.483051`，与最高组接近。
- Indexed PDFs = 132/132，覆盖完整。
- Context Precision@10 = `0.310169`，rerank 组合中并列最高。

风险：

- Rerank 后 R@10 从 `0.762712` 降到 `0.737288`，说明它会让部分原本 top-10 命中的样本掉出 top-10。
- 如果最终系统更重视“答案生成时一定包含正确文件”，需要谨慎使用 rerank 后 top-10 作为唯一上下文。

### 7.3 如果目标是 rerank 后净收益

推荐：

```text
aisumercamp_e5large_semantic_1000_b32 + qwen3_0_6b rerank
```

理由：

- Hybrid R@10 = `0.720339`。
- Qwen3 rerank R@10 = `0.745763`。
- R@10 净提升 `+0.025424`。
- Rescued = 9，Damaged = 6，净修复为正。

风险：

- Candidate Recall@30 = `0.855932`，三库最低，说明候选池漏召回更明显。
- Ingestion history 中曾有 1 条 failed，虽然本轮 Chroma 覆盖和 train 覆盖均通过，但作为长期 baseline 仍建议保留该风险备注。
- [ ] 8. 结论

本轮最重要的结论是：三个 collection 都可以用于当前 train 集 retrieval 评测，但它们适合的目标不同。

综合建议如下：


| 使用目标                   | 推荐方案                                             |
| ---------------------------- | ------------------------------------------------------ |
| 最高 no-rerank top-10 命中 | `aisumercamp_qwen3e06b_recursive_512` Hybrid         |
| 完整覆盖 + 最好 rerank MRR | `aisumercamp_e5large_hybrid_main + qwen3_0_6b`       |
| rerank 后 R@10 有正收益    | `aisumercamp_e5large_semantic_1000_b32 + qwen3_0_6b` |
| 稳定 baseline              | `aisumercamp_e5large_hybrid_main` Hybrid             |

如果下一步要进入生成评估，建议优先选择两条线并行：

1. `aisumercamp_qwen3e06b_recursive_512` Hybrid no-rerank：验证最高 Recall@10 是否能带来更好的答案覆盖。
2. `aisumercamp_e5large_hybrid_main + qwen3_0_6b`：验证最高 MRR@10 是否能带来更好的生成准确性和引用质量。

如果只能选一条更稳的主线，建议先选 `aisumercamp_e5large_hybrid_main`。它覆盖完整，风险最小；再根据生成评估结果决定是否引入 Qwen3 rerank。
