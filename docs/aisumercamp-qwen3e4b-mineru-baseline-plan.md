# AISumerCamp MinerU + Qwen3-Embedding-4B Baseline 评估方案

## 1. 实验目标

本实验评估 `AISumerCamp_multiModal_RAG` 财报问答数据集在
`MinerU cached loader + semantic chunking + dengcao/Qwen3-Embedding-4B:Q4_K_M`
链路中的检索表现。

本轮只保留 **MinerU 4B baseline**，不包含 PdfLoader baseline、rerank、多级检索或生成评估。
实验结果统一写入：

```text
results/qwen3_4b/
```

核心问题：

1. 4B embedding 是否提升 MinerU 链路的文件级召回与排序质量。
2. `Dense only` 与 `Hybrid RRF` 在 4B embedding 下哪个更稳。
3. 4B 是否降低 0.6B MinerU baseline 中的 `ranking_error` 和 `retrieval_miss`。
4. 高频失败文件，例如广联达、千味央厨系列报告，是否仍存在同公司多报告混淆。
5. 4B 带来的 embedding / 检索延迟是否可接受。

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
| Embedding model | `dengcao/Qwen3-Embedding-4B:Q4_K_M` |
| Embedding dimension | `2560` |
| Embedding base URL | `http://localhost:11434` |
| Collection | `aisumercamp_qwen3e4b_mineru` |
| Config | `config/experiments/aisumercamp_qwen3e4b_mineru.yaml` |
| Chroma | `data/db/chroma/aisumercamp_qwen3e4b_mineru` |
| BM25 | `data/db/bm25/aisumercamp_qwen3e4b_mineru` |
| Output | `results/qwen3_4b/` |

## 3. 强制约束

本轮允许新建 4B MinerU collection 和 BM25 索引，但禁止修改已有 0.6B 实验产物。

禁止操作：

- 禁止重新运行 MinerU 预解析。
- 禁止覆盖 `data/mineru/aisumercamp_qwen3e06b_mineru`。
- 禁止覆盖或删除任何 `aisumercamp_qwen3e06b*` collection。
- 禁止覆盖旧结果目录，例如 `results/qwen306b/` 或旧 `results/aisumercamp_*`。
- 禁止运行 PdfLoader baseline、rerank、hierarchical retrieval 或 generation/judge。

允许操作：

- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru`。
- 使用 4B embedding 新建 `aisumercamp_qwen3e4b_mineru` Chroma collection。
- 为 `aisumercamp_qwen3e4b_mineru` 新建 BM25 索引。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 写入 `results/qwen3_4b/` 下的评估产物。
- 写入本轮使用的配置快照。

如果 MinerU cache 不完整、4B embedding 服务不可用、索引维度不是 `2560`、BM25 缺失或 train
中 PDF 覆盖不完整，本轮评估必须标记为失败，不能自动回退到 0.6B embedding。

## 4. 固定 Ingestion 前提

本轮不重新解析 PDF，只复用已有 MinerU cache：

```text
data/mineru/aisumercamp_qwen3e06b_mineru
```

需要新增 4B 专用配置：

```text
config/experiments/aisumercamp_qwen3e4b_mineru.yaml
```

关键配置应为：

```yaml
embedding:
  provider: "ollama"
  model: "dengcao/Qwen3-Embedding-4B:Q4_K_M"
  dimensions: 2560
  base_url: "http://localhost:11434"

vector_store:
  provider: "chroma"
  persist_directory: "./data/db/chroma/aisumercamp_qwen3e4b_mineru"
  collection_name: "aisumercamp_qwen3e4b_mineru"

retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

ingestion:
  loader: "mineru_cached"
  batch_size: 64
  mineru:
    output_dir: "./data/mineru/aisumercamp_qwen3e06b_mineru"
```

建议 ingestion 命令：

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_qwen3e4b_mineru \
  --config config/experiments/aisumercamp_qwen3e4b_mineru.yaml \
  --force \
  -v
```

说明：`--force` 仅允许用于新建的 `aisumercamp_qwen3e4b_mineru` collection，不得用于任何 0.6B collection。

## 5. 评估前置检查

评估开始前执行以下检查：

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| MinerU cache 目录存在 | 是 | `invalid_mineru_cache` |
| MinerU cache 覆盖 train PDF | 是 | `invalid_mineru_cache` |
| Ollama 4B embedding 可调用 | 是 | `embedding_unavailable` |
| Chroma collection 存在 | `aisumercamp_qwen3e4b_mineru` | `invalid_index` |
| Chroma count > 0 | 是 | `invalid_index` |
| embedding dimension | `2560` | `invalid_dimension` |
| 抽样 chunk loader | `mineru_cached` | `invalid_loader` |
| BM25 文件存在 | 是 | `invalid_sparse_index` |
| BM25 num_docs > 0 | 是 | `invalid_sparse_index` |
| train PDF 覆盖完整 | 是 | `invalid_coverage` |
| BM25 chunk id 可回查 Chroma | 是 | `invalid_sparse_join` |

BM25 路径：

```text
data/db/bm25/aisumercamp_qwen3e4b_mineru/aisumercamp_qwen3e4b_mineru_bm25.json
```

## 6. 实验组设计

| 实验组 | Embedding | Loader | Retrieval | 生成 | 目的 |
| --- | --- | --- | --- | --- | --- |
| M4B-Q0 | Qwen3 4B | MinerU cached | Dense only | 否 | 测试 4B 纯向量召回 |
| M4B-Q1 | Qwen3 4B | MinerU cached | Hybrid RRF | 否 | 本轮主实验组 |

执行说明：当前复用的评估入口 `scripts/run_aisumercamp_qwen3e06b_eval.py` 内部仍会把 dense/hybrid
两组写成 `A06B-Q0` 和 `A06B-Q1`。本轮报告解读时应将它们分别视作 `M4B-Q0` 和 `M4B-Q1`；
如果后续新增 4B 专用评估脚本，再改为直接输出 `M4B-*` 命名。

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

- `M4B-G1`
- rerank
- hierarchical retrieval
- LLM-as-judge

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

本轮报告只引用 0.6B MinerU baseline 的关键数字作为历史对照，不重新读取或重跑 PdfLoader baseline。

0.6B MinerU baseline：

| 指标 | Dense | Hybrid |
| --- | ---: | ---: |
| Recall@10 | 0.627119 | 0.720339 |
| MRR@10 | 0.451688 | 0.537130 |
| nDCG@10 | 0.492377 | 0.580145 |
| Context Precision@10 | 0.222881 | 0.294068 |

4B baseline 的核心判断：

| 条件 | 解释 |
| --- | --- |
| M4B-Q1 Recall@10 > 0.720339 | 4B 提升文件级召回 |
| M4B-Q1 MRR@10 > 0.537130 | 4B 让正确文件排序更靠前 |
| M4B-Q1 Context Precision@10 > 0.294068 | 4B 降低上下文噪声 |
| `ranking_error` 明显下降 | 4B 缓解候选排序问题 |
| 高频广联达/千味央厨 badcase 下降 | 4B 缓解同公司多报告混淆 |

## 9. 输出产物

所有结果写入：

```text
results/qwen3_4b/
```

目录结构：

```text
results/qwen3_4b/
├── index_validation.json
├── train_manifest.json
├── retrieval_metrics.csv
├── latency_metrics.csv
├── predictions.jsonl
├── badcases.jsonl
├── report.md
└── configs/
    └── aisumercamp_qwen3e4b_mineru.yaml
```

`report.md` 必须包含：

1. Executive Summary。
2. 4B index validation。
3. M4B-Q0 与 M4B-Q1 指标表。
4. 与 0.6B MinerU baseline 的对照表。
5. latency 统计。
6. badcase 分析。
7. 是否值得继续 rerank / hierarchical 的建议。

## 10. 推荐执行命令

### 10.1 检查 4B embedding 服务

```bash
curl -s http://localhost:11434/api/tags | rg "Qwen3-Embedding-4B|dengcao"
```

如果模型不存在，先拉取：

```bash
ollama pull dengcao/Qwen3-Embedding-4B:Q4_K_M
```

### 10.2 新建 4B MinerU 索引

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_qwen3e4b_mineru \
  --config config/experiments/aisumercamp_qwen3e4b_mineru.yaml \
  --force \
  -v
```

### 10.3 运行 4B baseline 评估

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_qwen3e4b_mineru.yaml \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --pdf-root AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_qwen3e4b_mineru \
  --bm25-path data/db/bm25/aisumercamp_qwen3e4b_mineru/aisumercamp_qwen3e4b_mineru_bm25.json \
  --output-dir results/qwen3_4b
```

说明：当前评估入口文件名仍包含 `qwen3e06b`，但它支持通过参数传入 4B config、collection、BM25 和 output dir。

## 11. 完成标准

本实验完成后应满足：

1. `results/qwen3_4b/report.md` 存在。
2. `results/qwen3_4b/index_validation.json` 状态为 `valid`。
3. `retrieval_metrics.csv` 同时包含 dense 与 hybrid 两组指标；若复用现有脚本，实验组名会显示为 `A06B-Q0` / `A06B-Q1`，报告中需按 `M4B-Q0` / `M4B-Q1` 解读。
4. `badcases.jsonl` 能区分 `ranking_error` 与 `retrieval_miss`。
5. 报告明确说明 4B 相对 0.6B MinerU baseline 是否提升。
6. 报告明确给出是否继续做 4B rerank / hierarchical 的建议。
