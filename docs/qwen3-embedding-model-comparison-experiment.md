# Qwen3 Embedding 三模型对比实验设计

## 1. 实验目标

本实验基于 [exp_desgin.md](../exp_desgin.md) 的总体思路，使用本地
`MMLongBench` 数据集评估三种 Ollama 本地 Embedding 模型在当前 RAG
工程链路中的检索表现、成本表现和可部署性。

对比模型如下：

| 模型组 | Ollama 模型名 | 维度 | Collection |
| --- | --- | ---: | --- |
| E06B | `qwen3-embedding:0.6b` | 1024 | `mmlongbench_qwen3e06b` |
| E4B | `dengcao/Qwen3-Embedding-4B:Q4_K_M` | 2560 | `mmlongbench_qwen3e4b` |
| E8B | `qwen3-embedding:8b-q4_K_M` | 4096 | `mmlongbench_qwen3e8b` |

核心问题：

1. 三个 Qwen3 Embedding 模型在同一数据、同一 chunking、同一检索链路下的
   `Recall@10 / MRR@10 / nDCG@10` 差异有多大。
2. `4B / 8B` 的高维向量是否带来稳定收益，是否值得额外 ingestion 成本、
   存储成本和查询延迟。
3. `Hybrid RRF` 是否在三个模型上都稳定优于 `Dense only`。
4. `Hybrid RRF + Rerank` 是否能弥补 embedding 排序差异，并成为默认 query
   链路。

## 2. 强制约束

本实验从当前正在执行或已经完成的 ingestion 结果开始。后续实验阶段只允许读取
已有索引，不允许修改数据库。

运行环境约束：

- 所有实验命令必须在本仓库的 uv 环境中执行。
- 推荐显式使用 `.venv/bin/python`，不要使用系统 `python` 或 `python3`。
- 如果需要安装依赖，应使用 `uv sync` 或项目既有 uv 工作流，不要临时切换 Conda
  或全局 Python 环境。
- 报告中必须记录执行用的 Python 路径和关键依赖版本。

禁止操作：

- 禁止在评估阶段运行 `scripts/ingest.py`。
- 禁止使用 `--force` 重建 collection。
- 禁止删除或覆盖 `data/db/chroma`、`data/db/bm25`、`data/images`。
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了修复指标而改动已有 Chroma / BM25 / image index。

允许操作：

- 读取 `data/db/chroma/*` 中已经建好的 collection。
- 读取 `data/db/bm25/<collection>` 中已经建好的 BM25 索引。
- 读取 `MMLongBench/data/train-00000-of-00001.parquet` 构建评估样本。
- 写入新的实验输出到 `results/`。
- 写入评估报告、badcase、metrics、配置快照。
- 允许追加普通运行日志，例如 `logs/traces.jsonl`。这不属于数据库或索引修改。

如果任意 collection 缺失、向量数为 0、BM25 缺失或文档覆盖不完整，本轮评估必须标记为
`invalid_index`，不能自动触发 ingestion。

## 3. 实验数据范围

数据集：

- `MMLongBench/data/train-00000-of-00001.parquet`
- `MMLongBench/documents/`

本轮建议使用固定 pilot split，避免每次实验抽样不同导致结果不可比。

推荐切分：

| Split | 样本数 | 用途 |
| --- | ---: | --- |
| `pilot_dev` | 40 | 调参和 badcase 分析 |
| `pilot_test` | 60 | 正式汇报指标 |

抽样要求：

- 按 `doc_id` 分组抽样，避免同一文档问题跨 split 泄漏。
- 三个模型必须使用完全相同的 `pilot_dev / pilot_test`。
- `split_manifest.json` 必须记录 `doc_id`、`question`、`answer`、`evidence_pages`、
  `evidence_sources`、`answer_format`。
- 如果后续扩展全量评估，仍然沿用同一套集合命名和只读评估规则。

## 4. 固定 Ingestion 前提

三套向量库必须只在 embedding 模型上不同，其他 ingestion 前提保持一致。

固定配置：

```yaml
vision_llm:
  enabled: false

ingestion:
  chunk_size: 1400
  chunk_overlap: 220
  splitter: semantic
  batch_size: 64
  semantic_chunking:
    buffer_size: 2
    breakpoint_threshold_type: percentile
    breakpoint_threshold_amount: 90
    min_chunk_sentences: 2
  chunk_refiner:
    use_llm: false
  metadata_enricher:
    use_llm: false
```

索引配置：

| 模型组 | Config | Chroma persist directory | BM25 directory |
| --- | --- | --- | --- |
| E06B | `config/experiments/qwen3e06b.yaml` | `data/db/chroma/qwen3e06b` | `data/db/bm25/mmlongbench_qwen3e06b` |
| E4B | `config/experiments/qwen3e4b.yaml` | `data/db/chroma/qwen3e4b` | `data/db/bm25/mmlongbench_qwen3e4b` |
| E8B | `config/experiments/qwen3e8b.yaml` | `data/db/chroma/qwen3e8b` | `data/db/bm25/mmlongbench_qwen3e8b` |

重要说明：

- `vision_llm.enabled: false` 表示本轮主要评估文本化 PDF 内容的检索能力。
- MMLongBench 中包含大量图表、页面视觉、颜色和布局问题，因此本轮不是视觉上限实验。
- 如果要评估 Visual RAG 上限，应另起一轮 `vision_llm.enabled: true` 的独立 ingestion，
  不能复用本轮指标混在一起比较。

## 5. 评估前置检查

评估脚本开始前必须执行只读检查。

每个 collection 需要检查：

1. Chroma collection 是否存在。
2. Chroma collection count 是否大于 0。
3. Collection 维度是否匹配模型维度。
4. BM25 文件是否存在。
5. BM25 metadata 中 `num_docs` 是否大于 0。
6. Chroma metadata 中的 `source_path` 是否覆盖 pilot split 中全部 `doc_id`。
7. BM25 chunk id 是否能在同 collection 的 Chroma 中找到对应记录。

`ingestion_history` 只能作为辅助诊断，不能作为三套向量库完整性的硬性判定依据。
原因是当前 ingestion history 以文件 hash 作为主键，同一批 PDF 被不同 embedding
collection 重新处理时，后跑的 collection 可能覆盖前面 collection 的 history 记录。
正式评估以 Chroma / BM25 的实际索引内容为准。

失败处理：

| 检查项 | 失败状态 | 处理 |
| --- | --- | --- |
| Chroma 不存在 | `invalid_index` | 停止该模型评估 |
| Chroma count 为 0 | `invalid_index` | 停止该模型评估 |
| 维度不匹配 | `invalid_dimension` | 停止该模型评估 |
| BM25 缺失 | `invalid_sparse_index` | Dense 可选运行，Hybrid 必须停止 |
| pilot 文档覆盖不完整 | `invalid_coverage` | 停止正式指标，只允许输出诊断 |
| BM25 chunk 无法回查 Chroma | `invalid_sparse_join` | Hybrid 必须停止 |

这些检查只能读取数据库，不能尝试自动修复。

## 6. 实验组设计

每个模型跑相同的三条 query 链路：

| 实验组 | Embedding | Retrieval | Rerank | 目的 |
| --- | --- | --- | --- | --- |
| E06B-Q0 | Qwen3 0.6B | Dense only | 否 | 轻量模型 dense 基线 |
| E06B-Q1 | Qwen3 0.6B | Hybrid RRF | 否 | 轻量模型混合检索收益 |
| E06B-Q2 | Qwen3 0.6B | Hybrid RRF | 是 | 轻量模型完整链路 |
| E4B-Q0 | Qwen3 4B | Dense only | 否 | 中等模型 dense 基线 |
| E4B-Q1 | Qwen3 4B | Hybrid RRF | 否 | 中等模型混合检索收益 |
| E4B-Q2 | Qwen3 4B | Hybrid RRF | 是 | 中等模型完整链路 |
| E8B-Q0 | Qwen3 8B | Dense only | 否 | 大模型 dense 基线 |
| E8B-Q1 | Qwen3 8B | Hybrid RRF | 否 | 大模型混合检索收益 |
| E8B-Q2 | Qwen3 8B | Hybrid RRF | 是 | 大模型完整链路 |

固定检索参数：

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

rerank:
  provider: cross_encoder
  model: cross-encoder/ms-marco-MiniLM-L-6-v2
  top_k: 10
```

如果 rerank 模型本地不可用，`Q2` 只标记为 `not_run_reranker_unavailable`，不能回头修改
已建好的向量库。

## 7. 指标体系

### 7.1 检索指标

主指标：

- `Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision`
- `Context Recall`

辅助指标：

- `Query Latency`
- `Dense Latency`
- `Sparse Latency`
- `Rerank Latency`
- `Index Size`
- `Vector Count`
- `BM25 num_docs`

### 7.2 生成指标

本轮优先完成检索侧实验。只有在 query 链路已经稳定返回上下文后，再追加生成指标。

可选生成指标：

- `Exact Match / F1`：用于短答案、数值、列表类问题。
- `ROUGE-L`：用于摘要类问题。
- `Faithfulness`：用于检查答案是否忠于检索上下文。
- `Answer Relevancy`：用于检查是否回答了问题。

生成实验必须复用检索结果，不能重新 ingestion。

## 8. Bad Case 归因

每个模型至少抽查 10 到 15 条 bad case，优先看 `pilot_test`。

归因标签：

| 标签 | 说明 |
| --- | --- |
| `index_missing` | 对应文档未进入索引 |
| `retrieval_miss` | 文档在索引中，但 Top-k 未召回 |
| `ranking_error` | 召回到了，但排序靠后 |
| `context_noise` | 召回内容过多或无关 chunk 过多 |
| `visual_parse_error` | 问题依赖图像、颜色、布局、表格视觉内容 |
| `answer_format_error` | 答案格式不符合要求 |
| `rerank_error` | Rerank 后正确结果被降权 |
| `generation_hallucination` | 生成阶段编造或脱离上下文 |

Bad case 输出必须包含：

- `group`
- `doc_id`
- `question`
- `answer`
- `evidence_pages`
- `top_sources`
- `top_chunk_ids`
- `top_scores`
- `error_type`
- `diagnosis`

## 9. 输出目录设计

建议输出到：

```text
results/qwen3_embedding_model_comparison/
  split_manifest.json
  index_validation.json
  configs/
    qwen3e06b.yaml
    qwen3e4b.yaml
    qwen3e8b.yaml
  retrieval_metrics.csv
  generation_metrics.csv
  latency_metrics.csv
  badcases.jsonl
  report.md
```

输出文件职责：

| 文件 | 内容 |
| --- | --- |
| `split_manifest.json` | 固定评估样本和文档覆盖 |
| `index_validation.json` | 只读索引检查结果 |
| `retrieval_metrics.csv` | 每个模型、每条检索链路的主指标 |
| `generation_metrics.csv` | 可选生成指标 |
| `latency_metrics.csv` | query、dense、sparse、rerank 延迟 |
| `badcases.jsonl` | 可追踪错误样本 |
| `report.md` | 最终总结 |

## 10. 推荐执行顺序

### Step 1. 等待 ingestion 完成

先等待当前正在运行的三套 ingestion 完整结束。

所有命令使用 uv 创建的项目虚拟环境执行。示例：

```bash
.venv/bin/python --version
uv --version
```

完成后只读检查：

```bash
.venv/bin/python scripts/query.py \
  --query "What is the document about?" \
  --collection mmlongbench_qwen3e06b \
  --config config/experiments/qwen3e06b.yaml

.venv/bin/python scripts/query.py \
  --query "What is the document about?" \
  --collection mmlongbench_qwen3e4b \
  --config config/experiments/qwen3e4b.yaml

.venv/bin/python scripts/query.py \
  --query "What is the document about?" \
  --collection mmlongbench_qwen3e8b \
  --config config/experiments/qwen3e8b.yaml
```

这一步只用于确认 query 能读到已有索引，不用于汇报指标。

### Step 2. 固定 split

从 parquet 中按 `doc_id` 分组生成固定 `pilot_dev / pilot_test`。

要求：

- 如果 `results/qwen3_embedding_model_comparison/split_manifest.json` 已存在，后续复跑必须复用。
- 如果需要换 split，必须新建输出目录，不能覆盖旧结果。

### Step 3. 只读索引校验

对三个 collection 执行索引校验，生成 `index_validation.json`。

校验失败时：

- 不运行正式评估。
- 报告明确写出缺失项。
- 不触发任何修复、清理或 ingestion。

校验成功至少需要记录：

- 每个 collection 的 Chroma 向量数和维度。
- 每个 collection 的 BM25 `num_docs`。
- 每个 collection 覆盖的 source PDF 数。
- pilot split 中每个 `doc_id` 是否都能在 Chroma metadata 里找到。
- BM25 top chunk id 是否能在同 collection 的 Chroma 中回查。

### Step 4. 跑检索评估

按三模型乘以三链路跑 `pilot_test`。

第一层比较：

- E06B-Q0 vs E4B-Q0 vs E8B-Q0：比较纯 dense embedding 能力。

第二层比较：

- Q0 vs Q1：比较 BM25 + RRF 是否稳定增益。

第三层比较：

- Q1 vs Q2：比较 rerank 是否值得默认启用。

### Step 5. 输出报告

报告必须避免在索引无效时给出模型优劣结论。

结论结构：

1. 索引有效性。
2. 三模型 dense-only 对比。
3. hybrid 相对 dense 的收益。
4. rerank 相对 hybrid 的收益。
5. latency / index size / 效果的综合建议。
6. badcase 中视觉题、表格题、纯文本题的主要失败模式。

## 11. 推荐决策规则

默认模型选择不只看 Recall。

推荐规则：

| 条件 | 推荐 |
| --- | --- |
| E4B 相比 E06B Recall@10 提升小于 3%，但延迟明显更高 | 默认 E06B |
| E4B 相比 E06B Recall@10 提升 3% 到 8%，延迟可接受 | 默认 E4B |
| E8B 相比 E4B 提升小于 2% | 不默认 E8B |
| Hybrid 在三个模型上均优于 Dense | 默认 Hybrid RRF |
| Rerank 显著提升 MRR/nDCG，且延迟可接受 | 线上可选开启 Rerank |
| Visual badcase 占比高 | 单独开启 vision caption 实验，不修改本轮索引 |

最终推荐必须同时报告：

- 最佳效果模型。
- 最佳性价比模型。
- 最低延迟模型。
- 默认检索链路。
- 不推荐项及原因。
