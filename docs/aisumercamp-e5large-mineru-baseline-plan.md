# AISumerCamp MinerU + Multilingual-E5-Large Baseline 评估方案

## 1. 实验目标

本实验评估 `AISumerCamp_multiModal_RAG` 财报问答数据集在
`MinerU cached loader + recursive chunking + jeffh/intfloat-multilingual-e5-large-instruct:f16`
链路中的检索表现。

本轮只保留 **MinerU E5-large baseline**，不包含 PdfLoader baseline、rerank、多级检索或生成评估。
实验结果统一写入：

```text
results/e5large/
```

核心问题：

1. multilingual-e5-large-instruct 是否比当前 0.6B MinerU baseline 更适合中文财报检索。
2. `Dense only` 与 `Hybrid RRF` 在 E5-large embedding 下哪个更稳。
3. E5-large 是否能改善 4B Qwen3 embedding 在本数据集上的降级问题。
4. 高频失败文件，例如广联达、千味央厨系列报告，是否仍存在同公司多报告混淆。
5. E5-large 的检索延迟是否可接受，是否值得继续进入 rerank 或 metadata-aware retrieval 实验。

## 2. 实验配置

| 项 | 配置 |
| --- | --- |
| 数据集 | `AISumerCamp_multiModal_RAG/datas/train.json` |
| 样本数 | 118 |
| Source PDFs | `AISumerCamp_multiModal_RAG/datas/财报数据库` |
| PDF 解析 | 复用已有 MinerU cache |
| MinerU cache | `data/mineru/aisumercamp_qwen3e06b_mineru` |
| Loader | `mineru_cached` |
| Embedding provider | `ollama` |
| Embedding model | `jeffh/intfloat-multilingual-e5-large-instruct:f16` |
| Embedding dimension | `1024` |
| Embedding base URL | `http://localhost:11434` |
| Collection | `aisumercamp_e5large_r512_b16_mineru` |
| Config | `config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml` |
| Chroma | `data/db/chroma/aisumercamp_e5large_r512_b16_mineru` |
| BM25 | `data/db/bm25/aisumercamp_e5large_r512_b16_mineru` |
| Output | `results/e5large/` |
| 实际 ingestion batch size | `1` |

## 3. 强制约束

本轮允许新建 E5-large MinerU collection 和 BM25 索引，但禁止修改已有 0.6B、4B 或 rerank 实验产物。

禁止操作：

- 禁止重新运行 MinerU 预解析。
- 禁止覆盖 `data/mineru/aisumercamp_qwen3e06b_mineru`。
- 禁止覆盖或删除任何 `aisumercamp_qwen3e06b*`、`aisumercamp_qwen3e4b*` collection。
- 禁止覆盖旧结果目录，例如 `results/qwen306b/`、`results/qwen3_4b/` 或旧 `results/aisumercamp_*`。
- 禁止运行 PdfLoader baseline、rerank、hierarchical retrieval 或 generation/judge。

允许操作：

- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru`。
- 使用 E5-large embedding 新建 `aisumercamp_e5large_r512_b16_mineru` Chroma collection。
- 为 `aisumercamp_e5large_r512_b16_mineru` 新建 BM25 索引。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 写入 `results/e5large/` 下的评估产物。
- 写入本轮使用的配置快照。

如果 MinerU cache 不完整、E5-large embedding 服务不可用、索引维度不是 `1024`、BM25 缺失或 train
中 PDF 覆盖不完整，本轮评估必须标记为失败，不能自动回退到其他 embedding。

## 4. 固定 Ingestion 前提

本轮不重新解析 PDF，只复用已有 MinerU cache：

```text
data/mineru/aisumercamp_qwen3e06b_mineru
```

已新增 E5-large 专用配置：

```text
config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml
```

关键配置应为：

```yaml
embedding:
  provider: "ollama"
  model: "jeffh/intfloat-multilingual-e5-large-instruct:f16"
  dimensions: 1024
  base_url: "http://localhost:11434"

vector_store:
  provider: "chroma"
  persist_directory: "./data/db/chroma/aisumercamp_e5large_r512_b16_mineru"
  collection_name: "aisumercamp_e5large_r512_b16_mineru"

retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

ingestion:
  loader: "mineru_cached"
  chunk_size: 512
  chunk_overlap: 80
  splitter: "recursive"
  batch_size: 1
  mineru:
    output_dir: "./data/mineru/aisumercamp_qwen3e06b_mineru"
```

建议 ingestion 命令：

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_e5large_r512_b16_mineru \
  --config config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml \
  --force \
  -v
```

说明：`--force` 仅允许用于新建或重建 `aisumercamp_e5large_r512_b16_mineru` collection，不得用于任何 0.6B 或 4B collection。

E5-large instruct 模型对 semantic splitter 的预切分窗口 embedding 更敏感；已验证
`semantic + chunk_size=512` 会在 `晶方科技-公司研究报告-WLCSP先进封装龙头车载CIS需求扩张带来增长新动能-25071441页.pdf`
触发 Ollama `400 Bad Request`，导致 132 份 PDF 中 1 份缺失。正式 baseline 改为
`recursive + chunk_size=512 + chunk_overlap=80`。全量 ingestion 使用 `batch_size=16`
时出现过局部向量数量不一致，后续将正式配置降为 `batch_size=1`，并对缺失的广联达报告做逐 chunk
严格补录，避免 semantic splitter 预 embedding 阶段和批处理瞬时异常造成 `invalid_coverage`。这意味着
E5-large 结果不只反映模型差异，也包含更细 chunk 粒度、较小 batch 和非 semantic splitter 的影响，
报告中需要单独说明。

实际执行记录：

- `semantic + chunk_size=512`：132 份 PDF 中 1 份缺失，失败文件为 `晶方科技-公司研究报告-WLCSP先进封装龙头车载CIS需求扩张带来增长新动能-25071441页.pdf`，原因是 semantic splitter 预 embedding 阶段触发 Ollama `400 Bad Request`。
- `recursive + chunk_size=512 + batch_size=16`：全量 ingestion 完成 131/132，缺失 `广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页.pdf`，pipeline 报 `Chunk count (102) must match vector count (86)`。
- `recursive + chunk_size=512 + batch_size=1`：单文件 pipeline 补录仍出现瞬时 `102 chunks / 101 vectors`。随后使用同一 loader/chunker/embedding/upserter/BM25 组件逐 chunk 严格补录该 PDF，102/102 chunk 均返回 1024 维向量，最终 Chroma 覆盖 132/132，评估 validation 为 `valid`。

## 5. 评估前置检查

评估开始前执行以下检查：

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| MinerU cache 目录存在 | 是 | `invalid_mineru_cache` |
| MinerU cache 覆盖 train PDF | 是 | `invalid_mineru_cache` |
| Ollama E5-large embedding 可调用 | 是 | `embedding_unavailable` |
| Chroma collection 存在 | `aisumercamp_e5large_r512_b16_mineru` | `invalid_index` |
| Chroma count > 0 | 是 | `invalid_index` |
| embedding dimension | `1024` | `invalid_dimension` |
| 抽样 chunk loader | `mineru_cached` | `invalid_loader` |
| BM25 文件存在 | 是 | `invalid_sparse_index` |
| BM25 num_docs > 0 | 是 | `invalid_sparse_index` |
| train PDF 覆盖完整 | 是 | `invalid_coverage` |
| BM25 chunk id 可回查 Chroma | 是 | `invalid_sparse_join` |

BM25 路径：

```text
data/db/bm25/aisumercamp_e5large_r512_b16_mineru/aisumercamp_e5large_r512_b16_mineru_bm25.json
```

## 6. 实验组设计

| 实验组 | Embedding | Loader | Retrieval | 生成 | 目的 |
| --- | --- | --- | --- | --- | --- |
| E5L-Q0 | E5-large | MinerU cached | Dense only | 否 | 测试 E5-large 纯向量召回 |
| E5L-Q1 | E5-large | MinerU cached | Hybrid RRF | 否 | 本轮主实验组 |

执行说明：当前复用的评估入口 `scripts/run_aisumercamp_qwen3e06b_eval.py` 内部仍会把 dense/hybrid
两组写成 `A06B-Q0` 和 `A06B-Q1`。本轮报告解读时应将它们分别视作 `E5L-Q0` 和 `E5L-Q1`；
如果后续新增 E5-large 专用评估脚本，再改为直接输出 `E5L-*` 命名。

固定检索参数：

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

final_context:
  top_k: 10
```

本轮不运行：

- generation / judge
- rerank
- hierarchical retrieval
- PdfLoader baseline

## 7. 指标体系

主指标：

- `Filename Recall@1`
- `Filename Recall@3`
- `Filename Recall@5`
- `Filename Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `Context Recall@10`

延迟指标：

- `avg_latency_ms`
- `median_latency_ms`
- `p95_latency_ms`
- `max_latency_ms`
- `samples_per_second`

诊断指标：

- `ranking_error`
- `retrieval_miss`
- 高频失败文件 top-N
- 高频失败公司 top-N
- 同公司多报告混淆样本数

## 8. 对照基准

本轮报告只引用既有 MinerU baseline 的关键数字作为历史对照，不重新读取或重跑 PdfLoader baseline。

0.6B MinerU baseline：

| 指标 | Dense | Hybrid |
| --- | ---: | ---: |
| Recall@10 | 0.627119 | 0.720339 |
| MRR@10 | 0.451688 | 0.537130 |
| nDCG@10 | 0.492377 | 0.580145 |
| Context Precision@10 | 0.222881 | 0.294068 |

Qwen3 4B MinerU baseline：

| 指标 | Dense | Hybrid |
| --- | ---: | ---: |
| Recall@10 | 0.576271 | 0.694915 |
| MRR@10 | 0.399549 | 0.479479 |
| nDCG@10 | 0.441408 | 0.529901 |
| Context Precision@10 | 0.231356 | 0.275424 |

E5-large baseline 的核心判断：

| 条件 | 解释 |
| --- | --- |
| E5L-Q1 Recall@10 > 0.720339 | E5-large 超过当前 0.6B MinerU 主基线 |
| E5L-Q1 MRR@10 > 0.537130 | E5-large 让正确文件排序更靠前 |
| E5L-Q1 Context Precision@10 > 0.294068 | E5-large 降低上下文噪声 |
| E5L-Q1 Recall@10 > 0.694915 | E5-large 至少超过 Qwen3 4B 量化实验 |
| `ranking_error` 明显下降 | E5-large 缓解候选排序问题 |
| 高频广联达/千味央厨 badcase 下降 | E5-large 缓解同公司多报告混淆 |

## 9. 输出产物

所有结果写入：

```text
results/e5large/
```

目录结构：

```text
results/e5large/
├── index_validation.json
├── train_manifest.json
├── retrieval_metrics.csv
├── latency_metrics.csv
├── predictions.jsonl
├── badcases.jsonl
├── generation_metrics.csv
├── report.md
└── configs/
    └── aisumercamp_multilingual_e5_large_mineru.yaml
```

`report.md` 必须包含：

1. Executive Summary。
2. E5-large index validation。
3. E5L-Q0 与 E5L-Q1 指标表。
4. 与 0.6B MinerU baseline、Qwen3 4B baseline 的对照表。
5. latency 统计。
6. badcase 分析。
7. 是否值得继续 rerank / hierarchical / metadata-aware retrieval 的建议。

## 10. 推荐执行命令

### 10.1 检查 E5-large embedding 服务

```bash
curl -s http://localhost:11434/api/tags | rg "intfloat-multilingual-e5-large|jeffh"
```

### 10.2 新建 E5-large MinerU 索引

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_e5large_r512_b16_mineru \
  --config config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml \
  --force \
  -v
```

### 10.3 运行 E5-large baseline 评估

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --pdf-root AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_e5large_r512_b16_mineru \
  --bm25-path data/db/bm25/aisumercamp_e5large_r512_b16_mineru/aisumercamp_e5large_r512_b16_mineru_bm25.json \
  --output-dir results/e5large
```

说明：当前评估入口文件名仍包含 `qwen3e06b`，但它支持通过参数传入 E5-large config、collection、BM25 和 output dir。

## 11. 完成标准

本实验完成后应满足：

1. `results/e5large/report.md` 存在。
2. `results/e5large/index_validation.json` 状态为 `valid`。实际结果：`chroma_count=6265`、`bm25_num_docs=6263`、`indexed_pdf_count=132`、`missing_train_filenames=[]`。
3. `retrieval_metrics.csv` 同时包含 dense 与 hybrid 两组指标；若复用现有脚本，实验组名会显示为 `A06B-Q0` / `A06B-Q1`，报告中需按 `E5L-Q0` / `E5L-Q1` 解读。
4. `badcases.jsonl` 能区分 `ranking_error` 与 `retrieval_miss`。
5. 报告明确说明 E5-large 相对 0.6B MinerU baseline 和 Qwen3 4B baseline 是否提升。
6. 报告明确给出是否继续做 E5-large rerank / hierarchical / metadata-aware retrieval 的建议。
