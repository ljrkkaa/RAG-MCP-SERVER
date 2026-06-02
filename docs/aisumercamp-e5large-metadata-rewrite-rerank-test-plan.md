# AISumerCamp E5-Large Metadata Rewrite Rerank 测试方案

## 1. 实验目标

本实验验证最新 ingestion 配置：

```text
config/experiments/aisumercamp_e5large_metadata_rewrite_rerank.yaml
```

对应索引产物：

```text
data/db/chroma/aisumercamp_e5large_metadata_rewrite_rerank_v1
data/db/bm25/aisumercamp_e5large_metadata_rewrite_rerank_v1/aisumercamp_e5large_metadata_rewrite_rerank_v1_bm25.json
data/mineru/aisumercamp_qwen3e06b_mineru
```

本轮重点不是重新比较 PDF 解析器，而是验证以下泛化增强链路在 AISumerCamp 财报问答上的收益与代价：

1. `E5-large` 主检索是否保持稳定召回。
2. 文档级画像库 `aisumercamp_docs_e5_meta_rewrite_rerank_v1` 是否能缓解同公司多报告混淆。
3. `controlled query rewrite` 是否能提升抽象问题、表格题、数值题的候选召回。
4. `metadata-aware rerank` 是否能把正确文件进一步推到 top-3 / top-5 / top-10。
5. 组合链路是否引入不可接受的延迟、退化或不稳定 fallback。

核心问题：

1. 文档级候选约束是否提升标准答案所在文件的命中率。
2. query rewrite 的收益主要来自 candidate rescue，还是只是轻微改善排序。
3. rerank 是否能修复 `same_company_confusion`、`ranking_error`、`context_noise`。
4. `rewrite + doc stage + rerank` 的组合收益是否大于单独启用某一模块。
5. full chain 的收益是否足以覆盖额外推理与重排延迟。

## 2. 泛化性说明

本实验涉及 retrieval / rerank / query planning / prompt 相邻能力，必须满足仓库约束：

- 拒绝硬编码降级实现。
- 拒绝没有泛化性的实现。
- 拒绝 case-specific 实现。
- 规则层只做格式、安全、结构和一致性校验。

因此本轮测试只验证以下通用能力，不允许为个别公司、个别 PDF、个别 badcase 添加专项规则：

1. 文档级画像来自通用文档属性抽取，不允许针对广联达、伊利、千味央厨等公司写死过滤条件。
2. query rewrite 仅允许基于 query 形态、长度、歧义和结构化输出约束触发，不允许按样本 ID 或文件名特殊分支。
3. rerank 的 metadata feature 必须对任意“同主题多报告”集合通用，不允许硬编码公司名词典来加权。
4. fallback 只允许走配置内定义的全局 chunk 检索回退路径，不允许临时插入人工兜底候选。

## 3. 固定 Ingestion 前提

本实验基于已经完成的 ingestion 结果。固定命令如下：

```bash
uv run python scripts/ingest.py \
  --path data/mineru/aisumercamp_qwen3e06b_mineru \
  --collection aisumercamp_e5large_metadata_rewrite_rerank_v1 \
  --config config/experiments/aisumercamp_e5large_metadata_rewrite_rerank.yaml \
  --force
```

对应配置中的关键项：

| 项 | 配置 |
| --- | --- |
| Loader | `mineru_cached` |
| MinerU cache | `data/mineru/aisumercamp_qwen3e06b_mineru` |
| Embedding | `jeffh/intfloat-multilingual-e5-large-instruct:f16` |
| Embedding dimensions | `1024` |
| Chroma persist directory | `data/db/chroma/aisumercamp_e5large_metadata_rewrite_rerank_v1` |
| Chunk collection | `aisumercamp_e5large_metadata_rewrite_rerank_v1` |
| Document profile collection | `aisumercamp_docs_e5_meta_rewrite_rerank_v1` |
| BM25 path | `data/db/bm25/aisumercamp_e5large_metadata_rewrite_rerank_v1/aisumercamp_e5large_metadata_rewrite_rerank_v1_bm25.json` |
| Retrieval | `dense 50 + sparse 50 + RRF top-30` |
| Rerank model | `BAAI/bge-reranker-v2-m3` |
| Rerank blend | `retrieval 0.30 + rerank 0.30 + metadata 0.40` |
| Query rewrite | `enabled=true` |
| Query rewrite model | `qwen-plus` via DashScope compatible API |
| Query rewrite max sub-queries | `2` |
| Chunk splitter | `recursive` |
| Chunk size / overlap | `320 / 64` |
| Batch size | `1` |

评估开始前必须确认 ingestion 已完成，不允许边 ingest 边测。建议确认方式：

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd \
  | grep -E 'scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner' \
  | grep -v grep
```

如果仍能看到 `scripts/ingest.py` 或相关预处理进程，本轮正式评估必须等待。

## 4. 强制约束

本实验是严格只读评估。执行阶段禁止修改 Chroma、BM25、MinerU cache、已有基线结果或 ingestion history。

### 4.1 禁止操作

- 禁止再次运行 `scripts/ingest.py`。
- 禁止运行 `scripts/preparse_mineru.py` 或任何 MinerU CLI。
- 禁止使用 `--force` 重建 collection。
- 禁止删除、覆盖或移动以下目录：
  - `data/db/chroma/aisumercamp_e5large_metadata_rewrite_rerank_v1`
  - `data/db/bm25/aisumercamp_e5large_metadata_rewrite_rerank_v1`
  - `data/mineru/aisumercamp_qwen3e06b_mineru`
  - `results/e5large/`
  - `results/aisumercamp_two_collection_eval/`
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改已有 Chroma / BM25 / MinerU cache / image index。
- 禁止通过手工改 prompt 输出或补 metadata 来修正个别 badcase。

### 4.2 允许操作

- 只读访问 chunk collection 与 doc profile collection。
- 只读访问 BM25 文件、ingestion history、image index 做诊断。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 读取已有 E5-large、two-collection、hierarchical 结果目录做对照。
- 将只读快照复制到 `/tmp` 后从快照目录评估。
- 写入本轮结果到：

```text
results/aisumercamp_e5large_metadata_rewrite_rerank_eval/
```

推荐正式评估从 `/tmp` 快照读取，避免 Chroma client 对原 persist directory 产生锁文件或临时副作用。

## 5. 数据范围

评估文件固定为：

```text
AISumerCamp_multiModal_RAG/datas/train.json
```

样本字段：

| 字段 | 含义 |
| --- | --- |
| `filename` | 标准来源 PDF 文件名 |
| `page` | 标准来源页码 |
| `question` | 问题 |
| `answer` | 参考答案 |

主指标仍以文件级标注为准。原因是 recursive chunking 与 MinerU cache 下的 chunk 页码不保证稳定可比，`page` 主要用于诊断，不作为主结论口径。

评估 manifest 必须记录：

- `sample_id`
- `filename`
- `page`
- `question`
- `answer`
- `answer_length`
- `source_pdf_exists`
- `mineru_cache_exists`
- `doc_profile_indexed`
- `chunk_source_pdf_indexed`
- `bm25_source_pdf_indexed`

## 6. 索引前置检查

评估脚本开始前执行只读校验。任何失败都不得自动修复。

### 6.1 MinerU cache 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| cache 根目录存在 | 是 | `invalid_mineru_cache` |
| train 中标准文件可映射到 cache 目录 | 是 | `invalid_mineru_cache` |
| cache 内可定位 `hybrid_auto` 相关产物 | 是 | `invalid_mineru_cache` |

### 6.2 Chunk collection 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| persist directory 存在 | 是 | `invalid_chunk_index` |
| collection `aisumercamp_e5large_metadata_rewrite_rerank_v1` 存在 | 是 | `invalid_chunk_index` |
| Chroma count > 0 | 是 | `invalid_chunk_index` |
| embedding dimension = 1024 | 是 | `invalid_chunk_dimension` |
| 抽样 chunk `loader == mineru_cached` | 是 | `invalid_chunk_loader` |
| 抽样 chunk 含 `document_title` 或等效文档级 metadata | 是 | `invalid_chunk_metadata` |
| 抽样 chunk 可回查 source file | 是 | `invalid_chunk_metadata` |
| train PDF 覆盖完整 | 是 | `invalid_chunk_coverage` |

### 6.3 Doc profile collection 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| doc collection `aisumercamp_docs_e5_meta_rewrite_rerank_v1` 存在 | 是 | `invalid_doc_index` |
| doc collection count > 0 | 是 | `invalid_doc_index` |
| embedding dimension = 1024 | 是 | `invalid_doc_dimension` |
| 抽样 metadata 含 `document_title` | 是 | `invalid_doc_profile` |
| 抽样 metadata 含 `report_date` | 是 | `invalid_doc_profile` |
| 抽样 metadata 含 `abstract` 或等效摘要字段 | 是 | `invalid_doc_profile` |
| `profile_version` 或 schema version 可识别 | 是 | `invalid_doc_profile` |

### 6.4 BM25 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| BM25 文件存在 | 是 | `invalid_sparse_index` |
| BM25 metadata `num_docs > 0` | 是 | `invalid_sparse_index` |
| BM25 metadata collection 正确 | `aisumercamp_e5large_metadata_rewrite_rerank_v1` | `invalid_sparse_index` |
| BM25 sample chunk id 能回查 Chroma | 是 | `invalid_sparse_join` |

### 6.5 覆盖一致性检查

必须检查三组覆盖的一致性：

1. `train.json` 中的标准 `filename`。
2. doc profile collection 中记录的 source file。
3. chunk collection / BM25 中记录的 source file。

若出现缺口，必须输出：

- `missing_in_doc_collection`
- `missing_in_chunk_collection`
- `missing_in_bm25`

并单独列出文件名清单，不得静默跳过。

## 7. 查询链路定义

### 7.1 Full chain

本轮 full chain 定义为：

```text
question
  -> controlled query rewrite
  -> doc-stage dense search: aisumercamp_docs_e5_meta_rewrite_rerank_v1 top-10
  -> candidate doc restriction
  -> chunk-stage hybrid search: aisumercamp_e5large_metadata_rewrite_rerank_v1 top-30
  -> metadata-aware rerank top-10
  -> optional global fallback when doc-stage empty
```

### 7.2 Query rewrite 输出要求

rewrite 阶段必须是结构化输出，至少包含：

- `dense_query`
- `sparse_query`
- `sub_queries`
- `metadata_hints`
- `triggered`
- `trigger_reason`

如果 `triggered=false`，必须显式记录未触发原因。

### 7.3 Metadata-aware rerank 诊断项

rerank 输出必须可诊断，不得只保留最终分数。每条样本至少记录：

- `retrieval_score`
- `rerank_score`
- `metadata_score`
- `blended_score`
- `doc_stage_hit`
- `global_fallback_used`

## 8. 实验组设计

本轮推荐使用同一份索引做逐级 ablation，目标是明确收益来自哪一层，而不是只看 full chain 最终分数。

### 8.1 主实验组

| 实验组 | Query Rewrite | Doc Stage | Rerank | 目的 |
| --- | --- | --- | --- | --- |
| `E5M-H0` | off | off | off | 单库 hybrid no-rerank 对照 |
| `E5M-H1` | off | on | off | 验证 doc-stage 候选约束本身 |
| `E5M-H2` | on | off | off | 验证 rewrite 对召回的独立收益 |
| `E5M-H3` | off | on | on | 验证 metadata-aware rerank 与 doc-stage 联动 |
| `E5M-H4` | on | on | on | full chain 主结论组 |

### 8.2 外部对照组

| 对照组 | 来源 | 目的 |
| --- | --- | --- |
| `E5L-H0` | `results/e5large/` | 对照旧 E5-large baseline |
| `E5H-R1` | `results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank/` | 对照上轮 two-collection + rerank |

如果某些组由于脚本能力限制无法完全复现，必须在报告中明确注明缺失原因，不得混淆不同链路。

## 9. 指标体系

### 9.1 主指标

对 top-10 计算：

- `filename_recall@1`
- `filename_recall@3`
- `filename_recall@5`
- `filename_recall@10`
- `mrr@10`
- `ndcg@10`
- `context_precision@10`
- `context_recall@10`

### 9.2 诊断指标

- `doc_stage_recall@10`
- `candidate_recall@30`
- `rewrite_trigger_rate`
- `rewrite_helped_count`
- `rewrite_hurt_count`
- `rerank_rescued@10`
- `rerank_damaged@10`
- `global_fallback_count`
- `same_company_confusion_count`
- `metadata_filter_applied_count`

### 9.3 延迟指标

每条样本记录：

- `rewrite_latency_ms`
- `doc_stage_latency_ms`
- `retrieval_latency_ms`
- `rerank_latency_ms`
- `total_latency_ms`

汇总输出：

- `p50`
- `p95`
- `max`
- `samples_per_second`

## 10. 错误类型标注

每条失败样本至少归因到以下一种主错误类型：

| 错误类型 | 含义 |
| --- | --- |
| `doc_stage_miss` | 标准文件未进入文档级候选 |
| `candidate_miss` | 标准文件未进入 chunk top-30 候选池 |
| `rewrite_regression` | rewrite 后候选或排序明显变差 |
| `rerank_damage` | rerank 将原本命中的标准文件挤出 top-10 |
| `same_company_confusion` | 命中同公司其他报告 |
| `same_topic_confusion` | 命中主题相近但文件错误 |
| `metadata_missing` | 文档级 / chunk 级 metadata 缺失导致无法区分 |
| `context_noise` | 候选内噪声高，正确 chunk 被淹没 |
| `fallback_only_hit` | 只有走 global fallback 才命中 |
| `gold_not_indexed` | 标准文件本身未被索引或映射失败 |

如果出现多原因，只标一个主因并可附 `secondary_error_type`。

## 11. 结果目录结构

结果统一写入：

```text
results/aisumercamp_e5large_metadata_rewrite_rerank_eval/
```

建议目录结构：

```text
results/aisumercamp_e5large_metadata_rewrite_rerank_eval/
  manifest.jsonl
  index_validation.json
  experiment_summary.csv
  report.md
  badcases.jsonl
  doc_stage_failures.jsonl
  rewrite_diagnostics.jsonl
  rerank_diagnostics.jsonl
  per_query_predictions/
    E5M-H0.jsonl
    E5M-H1.jsonl
    E5M-H2.jsonl
    E5M-H3.jsonl
    E5M-H4.jsonl
```

## 12. 执行顺序

推荐顺序：

1. 做只读索引校验并输出 `index_validation.json`。
2. 先跑 `E5M-H0`，确认单库 hybrid 基线。
3. 再跑 `E5M-H1`，确认 doc-stage 是否单独有效。
4. 再跑 `E5M-H2`，隔离 rewrite 收益与退化。
5. 再跑 `E5M-H3`，验证 metadata-aware rerank。
6. 最后跑 `E5M-H4` full chain。
7. 汇总主指标、延迟、错误类型和典型 badcase。

## 13. 通过标准

建议将以下条件作为“值得继续投入”的最低门槛：

1. `E5M-H4` 的 `filename_recall@10` 不低于 `E5M-H0`。
2. `E5M-H4` 的 `mrr@10` 相比 `E5M-H0` 有稳定提升。
3. `same_company_confusion_count` 低于 `E5M-H0`。
4. `rerank_damaged@10` 与 `rewrite_hurt_count` 处于可接受范围，不能靠少数样本拉高平均值。
5. `global_fallback_count` 不应过高，否则说明 doc-stage 质量不足。

如果 full chain 仅提升极少但延迟明显升高，报告必须明确指出瓶颈到底在：

- doc-stage 画像质量不足；
- rewrite 触发策略不稳；
- rerank blending 权重不合理；
- 还是 chunk 候选池本身上限已到。

## 14. 结论输出要求

最终 `report.md` 至少回答以下问题：

1. 这套 `aisumercamp_e5large_metadata_rewrite_rerank_v1` 链路是否优于旧 E5-large baseline。
2. 收益主要来自 doc-stage、rewrite，还是 rerank。
3. 最大退化点是什么，属于 candidate 问题还是排序问题。
4. 是否建议继续保留 `qwen-plus` rewrite 作为默认路径。
5. 下一步应该优先优化文档画像、rewrite trigger，还是 rerank blending。

报告中必须同时呈现收益和退化，不允许只展示最好看的指标。
