# AISumerCamp 两库只读评测计划

## 1. 实验目标

本计划在不修改已有 Chroma、BM25、MinerU cache 和图片索引的前提下，评测以下两个刚完成入库的 E5-large collection：

| Collection | 配置定位 | 当前数据状态 | 评测目的 |
| --- | --- | --- | --- |
| `aisumercamp_e5large_hier_meta_union` | 层级检索 + 文档元信息 candidate union | chunk vectors 6163；doc-stage vectors 132；source 覆盖 132/132；BM25 6163 | 验证文档级召回 + chunk 检索是否缓解同公司多报告混淆 |
| `aisumercamp_e5large_contextual_main` | 普通 E5-large contextual / hybrid baseline | chunk vectors 6163；source 覆盖 131/132；BM25 6163 | 验证 512 recursive chunk 的普通 Hybrid baseline 效果 |

核心问题：

1. `aisumercamp_e5large_hier_meta_union` 的层级检索是否优于普通 chunk-level Hybrid。
2. `aisumercamp_e5large_contextual_main` 作为普通 Hybrid baseline，是否能达到或超过之前三库评测中的最佳 no-rerank 表现。
3. `hier_meta_union` 的 doc-stage 是否提升同公司多报告场景下的文件级命中率和排序位置。
4. `contextual_main` 缺失 1 个 source PDF 是否影响 train 集覆盖和主指标。
5. 如果 rerank 接入，这两个 collection 是否仍然受益于 Qwen3-Reranker-0.6B，还是 rerank 会把正确文件排出 top-10。

本轮只做 retrieval + rerank 评估，不运行答案生成和 LLM-as-judge。原因是这两个库刚完成入库，首要目标是确认索引可用性、检索质量和与前三库结果的可比性。

## 2. 强制约束

本实验是严格只读评估。执行阶段只允许读取已有索引和 cache，并把评测结果写到新的 `results/` 子目录。

### 2.1 禁止操作

- 禁止运行 `scripts/run_aisumercamp_experiment_ingestions.sh`。
- 禁止运行 `scripts/ingest.py`。
- 禁止运行 `scripts/preparse_mineru.py` 或任何 MinerU CLI。
- 禁止使用 `--force` 重建 collection。
- 禁止删除、覆盖或移动以下目录：
  - `data/db/chroma/aisumercamp_e5large_hier_meta_union`
  - `data/db/chroma/aisumercamp_e5large_contextual_main`
  - `data/db/bm25/aisumercamp_e5large_hier_meta_union`
  - `data/db/bm25/aisumercamp_e5large_contextual_main`
  - `data/mineru/aisumercamp_qwen3e06b_mineru`
  - `data/images`
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改 Chroma / BM25 / MinerU cache / image index。

### 2.2 允许操作

- 读取两个目标 Chroma / BM25 索引。
- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru` 做 cache 覆盖诊断。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 读取 `results/aisumercamp_three_collection_eval/summary_metrics.csv` 作为前三库对照。
- 将 Chroma / BM25 复制到 `/tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/` 后从快照读取。
- 写入新的结果目录：

```text
results/aisumercamp_two_collection_eval/
```

正式评估必须优先从 `/tmp` 快照读取，避免 Chroma client 对原始 persist directory 产生锁文件、临时文件或其他副作用。

## 3. 数据范围

评估文件固定为：

```text
AISumerCamp_multiModal_RAG/datas/train.json
```

当前样本数按评估脚本读取结果为 118 条。每条样本字段：

| 字段 | 含义 |
| --- | --- |
| `filename` | 标准来源 PDF 文件名 |
| `page` | 标准来源页码 |
| `question` | 问题 |
| `answer` | 参考答案 |

主指标使用文件级标注，因为层级检索、普通 recursive chunk、rerank 后 top-k 都不保证 chunk 粒度完全一致。

评估 manifest 必须记录：

- `sample_id`
- `filename`
- `page`
- `question`
- `answer`
- `answer_length`
- `source_pdf_exists`
- `source_pdf_indexed`
- `mineru_cache_exists`
- `coverage_warning`

## 4. 待评测 collection

| 实验组 | Collection | Config | BM25 文件 | Loader | Embedding | 检索形态 |
| --- | --- | --- | --- | --- | --- | --- |
| `E5HM-H0` | `aisumercamp_e5large_hier_meta_union` | `config/experiments/aisumercamp_e5large_hier_meta_union.yaml` | `data/db/bm25/aisumercamp_e5large_hier_meta_union/aisumercamp_e5large_hier_meta_union_bm25.json` | `mineru_cached` | E5-large | hierarchical + candidate_union |
| `E5C-H0` | `aisumercamp_e5large_contextual_main` | `config/experiments/aisumercamp_e5large_contextual_main.yaml` | `data/db/bm25/aisumercamp_e5large_contextual_main/aisumercamp_e5large_contextual_main_bm25.json` | `mineru_cached` | E5-large | chunk-level hybrid |

已知覆盖差异：

```text
aisumercamp_e5large_contextual_main 缺失源 PDF:
data/mineru/aisumercamp_qwen3e06b_mineru/广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页/hybrid_auto/广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页_origin.pdf
```

`aisumercamp_e5large_hier_meta_union` 当前 source 覆盖为 132/132，但 ingestion history 可能因为后续 force 或脚本退出状态无法完整反映入库状态，因此以 Chroma source 覆盖、BM25、doc-stage collection 和评测 manifest 为准。

## 5. 配置说明

### 5.1 `aisumercamp_e5large_contextual_main`

该配置是普通 E5-large Hybrid baseline：

```yaml
embedding:
  provider: "ollama"
  model: "jeffh/intfloat-multilingual-e5-large-instruct:f16"
  dimensions: 1024

ingestion:
  loader: "mineru_cached"
  chunk_size: 512
  chunk_overlap: 80
  splitter: "recursive"

retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60
```

它要验证的是：在 MinerU cache、512 recursive chunk、E5-large embedding 的组合下，普通 Dense + BM25 + RRF 是否已经足够强。

### 5.2 `aisumercamp_e5large_hier_meta_union`

该配置在普通 E5-large Hybrid 基础上启用了层级检索：

```yaml
hierarchical_retrieval:
  enabled: true
  doc_stage:
    collection_name: "aisumercamp_docs_e5_meta"
    top_k: 20
    extractor_mode: "rule_first"
    use_llm_fallback: true
  chunk_stage:
    use_existing_hybrid_search: true
    restrict_to_candidate_docs: true
    mode: "candidate_union"
    global_fallback_top_k: 10
    doc_candidate_boost: 0.05
    per_doc_cap: 2
```

它要验证的是：

- 先用文档级 profile / metadata 找候选报告。
- 再在候选报告范围内做 chunk-level Hybrid 检索。
- 用 `candidate_union` 合并文档阶段和 chunk 阶段候选，减少同公司多报告混淆。
- 如果 doc-stage 为空，允许 global chunk search fallback，避免没有结果。

## 6. 索引前置检查

每个 collection 正式评测前都做只读校验。任何校验失败都不得自动修复。

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| Chroma persist directory 存在 | 是 | `invalid_index` |
| Chroma collection 存在 | 是 | `invalid_index` |
| Chroma count > 0 | 是 | `invalid_index` |
| embedding dimension = 1024 | 是 | `invalid_dimension` |
| 抽样 chunk `loader == mineru_cached` | 是 | `invalid_loader` |
| BM25 文件存在 | 是 | `invalid_sparse_index` |
| BM25 `num_docs` > 0 | 是 | `invalid_sparse_index` |
| BM25 sample chunk id 可回查 Chroma | 是 | `invalid_sparse_join` |
| train PDF 覆盖完整 | 记录并报告 | `coverage_warning` |
| hier doc-stage collection 存在 | `hier_meta_union` 必须存在 | `invalid_doc_stage` |
| hier doc-stage count > 0 | `hier_meta_union` 必须满足 | `invalid_doc_stage` |

`aisumercamp_e5large_contextual_main` 允许出现 `coverage_warning`，但报告必须列出受影响的 train 样本数。如果缺失 PDF 不在 train 标注中，可以继续参与主表对比；如果在 train 标注中，必须同时报告“全量 118 条”和“排除缺失源 PDF 后”的敏感性指标。

## 7. 实验设计

### 7.1 固定检索参数

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

final_context:
  top_k: 10
```

说明：

- `contextual_main` 按普通 Hybrid RRF top-30 评估。
- `hier_meta_union` 同时报告层级检索模式和普通 Hybrid 兼容路径；如果脚本只支持普通 Hybrid，则必须在报告中标记“未触发 hierarchical query path”。
- 必须保存 top-30 候选，便于区分 `candidate_miss`、`doc_stage_miss` 和 `ranking_error`。

### 7.2 第一阶段：Hybrid / Hier no-rerank

| 实验组 | Collection | Retrieval | 输出 top-k | 目的 |
| --- | --- | --- | ---: | --- |
| `E5HM-H0` | `aisumercamp_e5large_hier_meta_union` | Hierarchical doc-stage + chunk candidate_union | 10 | 验证层级检索效果 |
| `E5C-H0` | `aisumercamp_e5large_contextual_main` | Hybrid RRF top-30 | 10 | 验证普通 contextual baseline |

### 7.3 第二阶段：Rerank

如果第一阶段两个 collection 都能完成，则对每个 collection 继续评估同一组 rerank 模型：

| Rerank ID | Provider | 模型名 | 角色 |
| --- | --- | --- | --- |
| `minilm` | `cross_encoder` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 默认轻量 baseline |
| `bge_m3` | `cross_encoder` | `BAAI/bge-reranker-v2-m3` | 中文/多语言主对照 |
| `qwen3_0_6b` | `cross_encoder` 或专用 adapter | `Qwen/Qwen3-Reranker-0.6B` | 中文金融语义增强对照 |

Rerank 参数：

```yaml
rerank:
  input_top_k: 30
  output_top_k: 10
```

实验组命名：

| Collection | MiniLM | BGE v2-m3 | Qwen3 Reranker |
| --- | --- | --- | --- |
| `aisumercamp_e5large_hier_meta_union` | `E5HM-R0` | `E5HM-R1` | `E5HM-R2` |
| `aisumercamp_e5large_contextual_main` | `E5C-R0` | `E5C-R1` | `E5C-R2` |

## 8. 指标体系

### 8.1 主指标

对 top-10 计算：

- `Filename Recall@1`
- `Filename Recall@3`
- `Filename Recall@5`
- `Filename Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `Context Recall@10`

定义：

- 如果 top-k 任一 chunk 的 `basename(source_path)` 等于样本 `filename`，该样本 `Filename Recall@k = 1`。
- `MRR@10` 使用首次命中正确 `filename` 的排名。
- `nDCG@10` 将正确 `filename` 视作唯一相关文档。
- `Context Precision@10` 为 top-10 chunk 中来自正确 `filename` 的比例。
- `Context Recall@10` 在当前只有文件级标注时等价于 `Filename Recall@10`。

### 8.2 层级检索诊断指标

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `doc_stage_recall@20` | doc-stage top-20 是否包含正确 filename | 判断文档级召回是否命中 |
| `doc_stage_rank` | 正确 filename 在 doc-stage 的排名 | 判断文档级排序质量 |
| `chunk_candidate_recall@30` | chunk-stage top-30 是否包含正确 filename | 判断 chunk 候选池是否漏召回 |
| `candidate_union_gain@10` | union 后相对 chunk-only 新增命中的样本数 | 判断 candidate_union 是否有效 |
| `same_company_confusion_count` | top-k 命中同公司但非正确报告的样本数 | 判断层级检索是否解决多报告混淆 |
| `fallback_count` | doc-stage 为空后走 global fallback 的次数 | 判断 doc-stage 稳定性 |

### 8.3 Rerank 诊断指标

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `candidate_recall@30` | RRF / union top-30 是否包含正确 filename | 判断 rerank 上限 |
| `oracle_lift_room@10` | top-30 有正确文件但 top-10 没命中的比例 | 判断 rerank 理论提升空间 |
| `rescued@10` | no-rerank 未命中但 rerank 命中 | 衡量 rerank 修复能力 |
| `damaged@10` | no-rerank 命中但 rerank 后未命中 | 衡量 rerank 退化 |
| `coverage_warning_count` | 标注源 PDF 未被 collection 覆盖的样本数 | 判断索引缺失影响 |

## 9. 输出目录

总目录：

```text
results/aisumercamp_two_collection_eval/
```

每个 collection 一个子目录：

```text
results/aisumercamp_two_collection_eval/e5large_hier_meta_union/
results/aisumercamp_two_collection_eval/e5large_contextual_main/
```

Rerank 子目录：

```text
results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank/
results/aisumercamp_two_collection_eval/e5large_contextual_main_rerank/
```

每个子目录至少包含：

| 文件 | 内容 |
| --- | --- |
| `snapshots_manifest.json` | 原始索引路径、快照路径、创建时间 |
| `index_validation.json` | Chroma / BM25 / coverage 只读校验 |
| `train_manifest.json` | train 样本覆盖情况 |
| `retrieval_metrics.csv` | no-rerank 指标 |
| `hierarchical_diagnostics.csv` | 层级检索诊断；仅 `hier_meta_union` 必须输出 |
| `rerank_metrics.csv` | rerank 指标，如果第二阶段执行 |
| `latency_metrics.csv` | 每个样本耗时 |
| `predictions.jsonl` | 每个样本 top-k 预测 |
| `badcases.jsonl` | top-10 未命中样本 |
| `rescued_cases.jsonl` | rerank 修复样本 |
| `damaged_cases.jsonl` | rerank 退化样本 |
| `report.md` | 单 collection 报告 |

总目录额外输出：

```text
results/aisumercamp_two_collection_eval/summary_metrics.csv
results/aisumercamp_two_collection_eval/summary_report.md
```

## 10. 建议执行命令

### 10.1 只读进程检查

确认没有 ingestion 正在跑：

```bash
ps -eo pid,ppid,etime,cmd | rg 'run_aisumercamp_experiment_ingestions|scripts/ingest.py'
```

期望：没有真实 ingestion 进程。

### 10.2 第一阶段：no-rerank

执行前先创建 `/tmp` 快照和临时 config，把 `vector_store.persist_directory` 指向快照。

`contextual_main` 可以复用 retrieval-only 脚本：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/configs/aisumercamp_e5large_contextual_main.yaml \
  --collection aisumercamp_e5large_contextual_main \
  --bm25-path /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/bm25/aisumercamp_e5large_contextual_main/aisumercamp_e5large_contextual_main_bm25.json \
  --output-dir results/aisumercamp_two_collection_eval/e5large_contextual_main
```

`hier_meta_union` 优先使用支持 hierarchical retrieval 的评测脚本。如果当前脚本不支持 hierarchical query path，则先运行普通 Hybrid 兼容评测，并在报告中明确标注“未触发层级检索路径”：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/configs/aisumercamp_e5large_hier_meta_union.yaml \
  --collection aisumercamp_e5large_hier_meta_union \
  --bm25-path /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/bm25/aisumercamp_e5large_hier_meta_union/aisumercamp_e5large_hier_meta_union_bm25.json \
  --output-dir results/aisumercamp_two_collection_eval/e5large_hier_meta_union
```

注意：不要加 `--generate` 或 `--judge`。

### 10.3 第二阶段：Rerank

如果直接复用已有只读快照逻辑，可使用 `scripts/run_aisumercamp_e5large_rerank_eval.py`，但必须显式传入 collection/config/BM25/output-dir，避免默认跑旧 collection。

```bash
CUDA_VISIBLE_DEVICES=0,1,3 .venv/bin/python scripts/run_aisumercamp_e5large_rerank_eval.py \
  --config /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/configs/aisumercamp_e5large_hier_meta_union.yaml \
  --collection aisumercamp_e5large_hier_meta_union \
  --bm25-path /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/bm25/aisumercamp_e5large_hier_meta_union/aisumercamp_e5large_hier_meta_union_bm25.json \
  --baseline-metrics results/aisumercamp_two_collection_eval/e5large_hier_meta_union/retrieval_metrics.csv \
  --output-dir results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank \
  --snapshot-root /tmp/aisumercamp_two_collection_eval_rerank_snapshot
```

```bash
CUDA_VISIBLE_DEVICES=0,1,3 .venv/bin/python scripts/run_aisumercamp_e5large_rerank_eval.py \
  --config /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/configs/aisumercamp_e5large_contextual_main.yaml \
  --collection aisumercamp_e5large_contextual_main \
  --bm25-path /tmp/aisumercamp_two_collection_eval_snapshot.<timestamp>/bm25/aisumercamp_e5large_contextual_main/aisumercamp_e5large_contextual_main_bm25.json \
  --baseline-metrics results/aisumercamp_two_collection_eval/e5large_contextual_main/retrieval_metrics.csv \
  --output-dir results/aisumercamp_two_collection_eval/e5large_contextual_main_rerank \
  --snapshot-root /tmp/aisumercamp_two_collection_eval_rerank_snapshot
```

## 11. 判定标准

### 11.1 可用性判定

| 状态 | 条件 |
| --- | --- |
| `valid_for_eval` | Chroma、BM25、train manifest、检索全部完成 |
| `valid_with_coverage_warning` | 评测完成，但 indexed PDF 或 train source 覆盖不完整 |
| `valid_hierarchical` | doc-stage collection、chunk collection、BM25 和层级检索诊断均可用 |
| `valid_hybrid_only` | `hier_meta_union` 可普通 Hybrid 评测，但未触发层级路径 |
| `invalid_index` | Chroma collection 不存在或 count 为 0 |
| `invalid_sparse_index` | BM25 文件缺失或无法加载 |
| `invalid_doc_stage` | doc-stage collection 缺失或为空 |
| `invalid_sparse_join` | BM25 chunk id 无法回查 Chroma |
| `failed_eval` | 评估脚本异常退出 |

### 11.2 主结论判定

优先选择满足以下条件的 collection 进入后续生成评估：

1. `Filename Recall@10` 最高。
2. `MRR@10` 不低于最高组 0.03 以上。
3. `Context Precision@10` 不低于最高组 0.03 以上。
4. 无 train source coverage 缺失；如有缺失，缺失样本不影响主指标排序。
5. 对 `hier_meta_union`，doc-stage 诊断不能明显拖累最终指标。
6. Rerank 后 `damaged@10` 不超过 `rescued@10`，且 `MRR@10` 有正收益。

如果两库指标接近，优先选择覆盖完整、层级诊断更清晰、后续复现实验成本更低的方案。

## 12. 风险与处理

| 风险 | 现象 | 处理 |
| --- | --- | --- |
| Chroma client 对原目录写锁 | 原始 `data/db/chroma/...` mtime 变化 | 改为 `/tmp` 快照评测 |
| `contextual_main` 缺 1 个 PDF | report 中出现 coverage warning | 报告 train miss 数；若 train 无缺失则继续评测 |
| `hier_meta_union` history 不完整 | history success 与 Chroma source 覆盖不一致 | 以 Chroma source 覆盖、doc-stage count、BM25 与评测 manifest 为准 |
| hierarchical path 未被脚本调用 | 结果等价普通 Hybrid | 在报告中标记 `valid_hybrid_only`，不要误称层级检索有效 |
| doc-stage 召回弱 | doc_stage_recall@20 低 | 将问题归因为文档 profile / metadata，不归因 chunk 检索 |
| rerank 模型加载失败 | `model_validation.json` 状态为 failed | 不中断其他模型，失败组标记 `model_unavailable` |
| Qwen3 reranker 破坏 top-10 | `damaged@10 > rescued@10` | 报告中建议只用于排序或 top-k 扩展，不作为唯一 top-10 裁剪依据 |

## 13. 总结报告结构

`summary_report.md` 必须用中文输出，并按以下结构组织：

1. 执行摘要：两库是否可评测、是否触发层级检索路径、最佳 collection、是否建议进入生成评估。
2. 只读合规记录：确认未运行 ingestion、原始 DB 未修改、快照路径、结果目录路径。
3. 索引校验表：Chroma count、doc-stage count、BM25 num_docs、indexed PDFs、missing train filenames、coverage warning。
4. 配置差异说明：解释 `hier_meta_union` 与 `contextual_main` 的设计差异。
5. no-rerank 指标表：两库横向比较，必要时加入前三库最佳结果作为参考线。
6. hierarchical diagnostics：doc-stage 是否命中、candidate_union 是否产生收益、same-company confusion 是否减少。
7. rerank 指标表：每库三模型横向比较。
8. badcase 分类：candidate miss、doc-stage miss、ranking error、same-company confusion、coverage miss、rerank damaged。
9. 推荐结论：按“最高 Recall@10”“最高 MRR@10”“覆盖最稳”“生成评估优先级”分别给建议。
10. 下一步：是否需要补齐缺失 PDF、是否需要专门实现 hierarchical eval runner、是否进入生成评估。

## 14. 总结报告提示词

下面的提示词用于在评测完成后生成 `results/aisumercamp_two_collection_eval/summary_report.md`。生成报告前必须先读取所有输入文件，不允许凭印象写结论。

### 14.1 输入文件

请读取以下文件：

```text
results/aisumercamp_two_collection_eval/e5large_hier_meta_union/index_validation.json
results/aisumercamp_two_collection_eval/e5large_hier_meta_union/train_manifest.json
results/aisumercamp_two_collection_eval/e5large_hier_meta_union/retrieval_metrics.csv
results/aisumercamp_two_collection_eval/e5large_hier_meta_union/hierarchical_diagnostics.csv
results/aisumercamp_two_collection_eval/e5large_hier_meta_union/badcases.jsonl
results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank/rerank_metrics.csv
results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank/rescued_cases.jsonl
results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank/damaged_cases.jsonl

results/aisumercamp_two_collection_eval/e5large_contextual_main/index_validation.json
results/aisumercamp_two_collection_eval/e5large_contextual_main/train_manifest.json
results/aisumercamp_two_collection_eval/e5large_contextual_main/retrieval_metrics.csv
results/aisumercamp_two_collection_eval/e5large_contextual_main/badcases.jsonl
results/aisumercamp_two_collection_eval/e5large_contextual_main_rerank/rerank_metrics.csv
results/aisumercamp_two_collection_eval/e5large_contextual_main_rerank/rescued_cases.jsonl
results/aisumercamp_two_collection_eval/e5large_contextual_main_rerank/damaged_cases.jsonl

results/aisumercamp_three_collection_eval/summary_metrics.csv
```

如果某个文件不存在，必须在报告“数据缺口”部分说明缺失文件，并解释因此不能得出的结论。不能用空表假装完成。

### 14.2 报告生成提示词

```text
你是一名 RAG 检索评估分析师，请基于给定评测产物生成一份中文 Markdown 总结报告。

报告主题：AISumerCamp 两库只读评测结果。

评测对象：
1. aisumercamp_e5large_hier_meta_union
   - 定位：E5-large + MinerU cache + recursive 512 chunk + hierarchical retrieval + doc metadata candidate_union。
   - 需要重点判断：层级检索是否真正被触发；doc-stage top-20 是否提升正确报告召回；candidate_union 是否减少同公司多报告混淆。
2. aisumercamp_e5large_contextual_main
   - 定位：E5-large + MinerU cache + recursive 512 chunk 的普通 Hybrid baseline。
   - 需要重点判断：作为普通 Hybrid baseline 是否稳定；缺失 1 个 source PDF 是否影响 train 集。

硬性要求：
- 全文用中文。
- 不要说“可能”“应该”来替代数据结论；凡是有指标的地方必须给出具体数值。
- 不要声称数据库被修改；本轮是只读评测。
- 如果 `hierarchical_diagnostics.csv` 缺失或为空，必须明确写出“本轮只能说明该 collection 的普通 Hybrid 兼容路径表现，不能证明 hierarchical retrieval 有效”。
- 如果 `missing_train_filenames` 为 0，即使 indexed PDFs 不是 132，也要说明“本轮 train 集不受该 coverage 缺口影响”。
- 如果 `damaged@10 > rescued@10`，必须说明 rerank 对 top-10 覆盖有破坏，不建议直接裁剪为 rerank top-10 作为唯一上下文。
- 报告不得只给排行榜，必须解释为什么该指标重要，以及对后续生成评估意味着什么。

报告结构：

# AISumerCamp 两库只读评测结果报告

## 1. 执行摘要
用 5-8 条 bullet 概括：
- 两个 collection 是否可评测。
- 是否存在 coverage warning。
- `hier_meta_union` 是否真的触发并验证了 hierarchical retrieval。
- no-rerank 阶段哪个库 Recall@10 最高。
- no-rerank 阶段哪个库 MRR@10 最高。
- rerank 阶段哪个组合 MRR@10 最高。
- 是否建议进入生成评估。
- 最主要风险是什么。

## 2. 只读合规记录
说明：
- 评测读取的是 `/tmp` 快照还是原目录。
- 原始 Chroma / BM25 路径。
- 输出目录。
- 是否检查到 ingestion 进程。
- 明确写“未运行 scripts/ingest.py，未运行 scripts/run_aisumercamp_experiment_ingestions.sh，未重建 collection”。

## 3. 索引校验结果
输出表格，至少包含：
- collection
- Chroma chunk vectors
- doc-stage vectors，如果没有则填 `不适用`
- BM25 docs
- indexed PDFs
- missing train filenames
- validation status
- 备注

表后解释：
- `hier_meta_union` 的 doc-stage count 是否为 132。
- `contextual_main` 如果是 131/132，缺失的是哪篇；该缺失是否影响 train。

## 4. 配置差异与实验假设
用自然语言解释：
- `contextual_main` 是普通 chunk-level Hybrid baseline。
- `hier_meta_union` 是 doc-stage + chunk-stage 的层级检索方案。
- `candidate_union`、`restrict_to_candidate_docs`、`per_doc_cap`、`doc_candidate_boost` 分别想解决什么问题。
- 两个库都使用 E5-large embedding、MinerU cache、recursive 512/80 chunk，所以主要差异在检索组织方式，而不是 embedding 模型。

## 5. no-rerank 检索结果
输出表格：
- collection
- retrieval mode
- R@1
- R@3
- R@5
- R@10
- MRR@10
- nDCG@10
- Context Precision@10
- Context Recall@10

表后必须写三段解读：
1. top-10 覆盖谁更好，以及这对生成上下文召回意味着什么。
2. MRR 谁更好，以及这对“正确文件更靠前”意味着什么。
3. Context Precision 谁更好，以及这对减少无关 chunk 意味着什么。

## 6. 层级检索诊断
如果有 hierarchical diagnostics：
- 输出 doc_stage_recall@20、doc_stage_rank 分布、candidate_union_gain@10、same_company_confusion_count、fallback_count。
- 分析 doc-stage 失败样本和 chunk-stage 失败样本分别占多少。
- 判断层级检索的收益来自“更早定位正确报告”还是“union 扩大候选池”。

如果没有 hierarchical diagnostics：
- 明确说明缺失。
- 不允许声称 hierarchical retrieval 已提升效果。
- 只能说 `hier_meta_union` collection 在当前评测脚本路径下的检索表现。

## 7. Rerank 结果
输出表格：
- collection
- reranker
- candidate_recall@30
- R@1
- R@10
- MRR@10
- nDCG@10
- Context Precision@10
- rescued@10
- damaged@10
- rerank_avg_latency_ms

表后必须写：
- 哪个 reranker 的 MRR@10 最高。
- 哪个 reranker 的 R@10 最高。
- rerank 是否带来净收益：比较 rescued 和 damaged。
- 如果 Qwen3 reranker 排序提升但 R@10 下降，要明确建议“可用于提高排序，但不宜直接缩小候选池”。

## 8. 与前三库结果对比
读取 `results/aisumercamp_three_collection_eval/summary_metrics.csv`，至少比较：
- 前三库最佳 no-rerank Recall@10。
- 前三库最佳 no-rerank MRR@10。
- 前三库最佳 rerank MRR@10。
- 两个新库是否超过已有最佳。

输出表格：
- group
- collection
- stage
- best model / mode
- R@10
- MRR@10
- nDCG@10
- comment

## 9. Badcase 分类
从 badcases / rescued / damaged 文件中归类：
- candidate miss：top-30 没有正确文件。
- doc-stage miss：doc-stage 没有正确文件。
- ranking error：top-30 有正确文件但 top-10 没有。
- same-company confusion：命中了同公司其他报告。
- coverage miss：标注文件没有入库。
- rerank damaged：rerank 前命中，rerank 后丢失。

至少列出每类数量和 3 个代表样本。如果样本文件不足，则说明无法列出代表样本。

## 10. 推荐结论
按不同目标给推荐：
- 最高 Recall@10：推荐哪个 collection / mode。
- 最高 MRR@10：推荐哪个 collection / reranker。
- 覆盖最稳：推荐哪个。
- 进入生成评估：推荐 1-2 条主线。
- 不推荐的组合：说明为什么。

每条推荐必须包含数值依据。

## 11. 下一步
列出可执行下一步：
- 是否补齐 `contextual_main` 缺失 PDF。
- 是否需要单独实现或修正 hierarchical eval runner。
- 是否进入 generation + judge。
- 是否把 best retrieval config 固化成正式实验配置。
```

### 14.3 报告质量检查清单

生成 `summary_report.md` 后必须检查：

- 是否全中文。
- 是否包含两个 collection 的索引校验。
- 是否明确说明 `hier_meta_union` 是否真正验证了 hierarchical retrieval。
- 是否说明 `contextual_main` 的 131/132 覆盖问题是否影响 train。
- 是否给出 no-rerank 和 rerank 两阶段指标。
- 是否与前三库结果进行对比。
- 是否区分“提高 MRR”和“提高 Recall@10”，不能混为一谈。
- 是否对 `rescued@10` 和 `damaged@10` 做净收益分析。
- 是否给出下一步生成评估建议。
