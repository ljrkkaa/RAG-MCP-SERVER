# AISumerCamp 双库 Rerank 评估方案

## 1. 实验目标

本实验在不修改任何已有 Chroma / BM25 / MinerU cache / image index 的前提下，对两个已经完成
ingestion 的 AISumerCamp 0.6B 库做 rerank 对照评估：

| 库 | Collection | Loader | 已有结果目录 | 目的 |
| --- | --- | --- | --- | --- |
| PdfLoader baseline | `aisumercamp_qwen3e06b` | `pdf` | `results/aisumercamp_qwen3e06b_eval/` | 检查 rerank 是否能缓解 PdfLoader 链路中的同主题报告排序错误 |
| MinerU cached | `aisumercamp_qwen3e06b_mineru` | `mineru_cached` | `results/aisumercamp_qwen3e06b_mineru_eval/` | 检查 rerank 是否能把 MinerU hybrid 候选集中正确文件推入 top-10 |

核心问题：

1. 在两个库的相同 hybrid 候选池上，rerank 是否显著提升 `Filename Recall@10`、`MRR@10`
   和 `nDCG@10`。
2. 三个 rerank 模型中，哪个在中文金融研报问答上收益最大、延迟可接受、失败率最低。
3. rerank 的收益主要来自修复 `ranking_error`，还是受限于上游候选池 `candidate_miss`。
4. PdfLoader 与 MinerU 的 rerank 收益是否不同：MinerU 是否因为 chunk 更少、更结构化而更适合 rerank。
5. 高频 bad case 文件，例如广联达、千味央厨系列报告，是否被 rerank 明显改善。

本轮只做 retrieval + rerank 评估，不运行答案生成和 LLM-as-judge。原因是上一轮结果显示主要瓶颈是排序质量；
应先验证 rerank 是否解决排序问题，再决定是否消耗生成模型调用。

## 2. 强制约束

本实验是严格只读评估。执行阶段只允许读取已有索引和已有评估产物，不允许修改数据库。

### 2.1 禁止操作

- 禁止运行 `scripts/ingest.py`。
- 禁止运行 `scripts/preparse_mineru.py` 或任何 MinerU CLI。
- 禁止使用 `--force` 重建 collection。
- 禁止删除、覆盖或移动以下目录：
  - `data/db/chroma/aisumercamp_qwen3e06b`
  - `data/db/chroma/aisumercamp_qwen3e06b_mineru`
  - `data/db/bm25/aisumercamp_qwen3e06b`
  - `data/db/bm25/aisumercamp_qwen3e06b_mineru`
  - `data/mineru/aisumercamp_qwen3e06b_mineru`
  - `data/images`
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改已有 Chroma / BM25 / MinerU cache / image index。
- 禁止覆盖既有结果目录：
  - `results/aisumercamp_qwen3e06b_eval/`
  - `results/aisumercamp_qwen3e06b_mineru_eval/`

### 2.2 允许操作

- 读取两个库的 Chroma / BM25 索引。
- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru` 做 MinerU cache 诊断。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 读取既有 baseline 结果用于 no-rerank 对照。
- 将 Chroma / BM25 复制到 `/tmp/aisumercamp_rerank_eval_snapshot.<timestamp>/` 后从快照读取。
- 写入新结果目录：

```text
results/aisumercamp_qwen3e06b_rerank_eval/
```

建议所有正式评估都从 `/tmp` 快照读取，避免评估过程中 Chroma client 对原始 persist directory 产生锁文件、
临时文件或其他副作用。

## 3. 数据范围

评估文件固定为：

```text
AISumerCamp_multiModal_RAG/datas/train.json
```

当前样本数为 118 条。每条样本字段：

| 字段 | 含义 |
| --- | --- |
| `filename` | 标准来源 PDF 文件名 |
| `page` | 标准来源页码 |
| `question` | 问题 |
| `answer` | 参考答案 |

本轮不切分 dev/test，直接使用完整 `train.json`。主指标仍然使用文件级标注，因为两个库的页码 metadata 都不保证在
semantic chunking 后稳定可用。

评估 manifest 必须记录：

- `sample_id`
- `filename`
- `page`
- `question`
- `answer`
- `answer_length`
- `source_pdf_exists`
- `pdfloader_source_pdf_indexed`
- `mineru_source_pdf_indexed`
- `mineru_cache_exists`

## 4. 索引前置检查

评估开始前分别对两个库做只读校验。任何校验失败都不得自动修复。

### 4.1 PdfLoader baseline 检查项

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| Chroma persist directory 存在 | 是 | `invalid_pdfloader_index` |
| Chroma collection `aisumercamp_qwen3e06b` 存在 | 是 | `invalid_pdfloader_index` |
| Chroma count > 0 | 是 | `invalid_pdfloader_index` |
| embedding dimension = 1024 | 是 | `invalid_pdfloader_dimension` |
| BM25 文件存在 | 是 | `invalid_pdfloader_sparse_index` |
| BM25 `num_docs` > 0 | 是 | `invalid_pdfloader_sparse_index` |
| train PDF 覆盖完整 | 是 | `invalid_pdfloader_coverage` |
| BM25 sample chunk id 可回查 Chroma | 是 | `invalid_pdfloader_sparse_join` |

BM25 文件：

```text
data/db/bm25/aisumercamp_qwen3e06b/aisumercamp_qwen3e06b_bm25.json
```

### 4.2 MinerU cached 检查项

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| MinerU cache 覆盖 132 个 PDF | 是 | `invalid_mineru_cache` |
| Chroma persist directory 存在 | 是 | `invalid_mineru_index` |
| Chroma collection `aisumercamp_qwen3e06b_mineru` 存在 | 是 | `invalid_mineru_index` |
| Chroma count > 0 | 是 | `invalid_mineru_index` |
| embedding dimension = 1024 | 是 | `invalid_mineru_dimension` |
| 抽样 chunk `loader == mineru_cached` | 是 | `invalid_mineru_loader` |
| BM25 文件存在 | 是 | `invalid_mineru_sparse_index` |
| BM25 `num_docs` > 0 | 是 | `invalid_mineru_sparse_index` |
| train PDF 覆盖完整 | 是 | `invalid_mineru_coverage` |
| BM25 sample chunk id 可回查 Chroma | 是 | `invalid_mineru_sparse_join` |

BM25 文件：

```text
data/db/bm25/aisumercamp_qwen3e06b_mineru/aisumercamp_qwen3e06b_mineru_bm25.json
```

## 5. Rerank 模型

本轮评估三个 rerank 模型：

| 模型 ID | Provider | 模型名 | 角色 |
| --- | --- | --- | --- |
| `minilm` | `cross_encoder` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 项目默认 rerank 模型，作为轻量基线 |
| `bge_m3` | `cross_encoder` | `BAAI/bge-reranker-v2-m3` | 多语言 rerank 对照，预期更适合中文 |
| `qwen3_0_6b` | `cross_encoder` 或模型专用 adapter | `Qwen/Qwen3-Reranker-0.6B` | Qwen rerank 对照，预期中文金融语义更强 |

### 5.0 GPU 资源约束

本轮 rerank 模型允许使用本机 GPU 加速，指定可用 GPU 为：

```text
GPU 0, GPU 1, GPU 3
```

执行 smoke test 和正式 rerank 评估时，优先通过 `CUDA_VISIBLE_DEVICES=0,1,3` 限定可见设备，
避免占用未授权 GPU。每个模型的 `model_validation.json` 记录中必须写入实际使用的 `device`；
如果因显存不足或模型兼容问题回退到 CPU，也必须在 `error_message` 或备注中说明原因。

### 5.1 模型可用性 smoke test

正式评估前必须单独做模型加载和单条 query smoke test，并记录到 `model_validation.json`。

每个模型记录：

- `model_id`
- `model_name`
- `provider`
- `status`: `available` / `unsupported_model` / `load_failed` / `predict_failed`
- `load_latency_ms`
- `predict_latency_ms`
- `device`
- `error_message`

处理规则：

- `cross-encoder/ms-marco-MiniLM-L-6-v2` 和 `BAAI/bge-reranker-v2-m3` 优先走现有
  `CrossEncoderReranker`。
- `Qwen/Qwen3-Reranker-0.6B` 先尝试与 `sentence_transformers.CrossEncoder` 兼容。
- 如果 Qwen3 reranker 不兼容 `CrossEncoder`，允许实现只用于评估的模型专用 adapter，但必须保持：
  - 输入为 `(query, passage)` pair。
  - 输出为可排序的 float relevance score。
  - 不写入任何数据库。
  - 报告中明确标记 provider 为 `qwen3_adapter`。
- 如果某模型不可加载，不中断其他模型评估；该组状态记为 `model_unavailable`。

## 6. 实验组设计

为控制成本和变量，本轮主实验只对 `Hybrid RRF -> Rerank -> Top-10` 做正式比较。Dense-only rerank
仅作为可选诊断，不进入主结论。

### 6.1 固定候选池参数

两个库使用同一套候选生成参数：

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

rerank:
  input_top_k: 30
  output_top_k: 10

final_context:
  top_k: 10
```

解释：

- `fusion_top_k = 30` 保持与上一轮评估计划一致，作为 rerank 的候选池。
- `output_top_k = 10` 与上一轮主指标一致。
- 必须同时保存 rerank 前 top-30 和 rerank 后 top-10，便于区分 `candidate_miss` 与 `rerank_ranking_error`。

### 6.2 主实验组

| 实验组 | 库 | Loader | Retrieval | Rerank 模型 | 输出 top-k | 目的 |
| --- | --- | --- | --- | --- | ---: | --- |
| P06B-R0 | `aisumercamp_qwen3e06b` | PdfLoader | Hybrid RRF top-30 | MiniLM | 10 | 默认轻量 rerank baseline |
| P06B-R1 | `aisumercamp_qwen3e06b` | PdfLoader | Hybrid RRF top-30 | BGE v2-m3 | 10 | 中文/多语言 rerank 对照 |
| P06B-R2 | `aisumercamp_qwen3e06b` | PdfLoader | Hybrid RRF top-30 | Qwen3 0.6B | 10 | Qwen rerank 对照 |
| M06B-R0 | `aisumercamp_qwen3e06b_mineru` | MinerU cached | Hybrid RRF top-30 | MiniLM | 10 | MinerU + 默认轻量 rerank |
| M06B-R1 | `aisumercamp_qwen3e06b_mineru` | MinerU cached | Hybrid RRF top-30 | BGE v2-m3 | 10 | MinerU + 多语言 rerank |
| M06B-R2 | `aisumercamp_qwen3e06b_mineru` | MinerU cached | Hybrid RRF top-30 | Qwen3 0.6B | 10 | MinerU + Qwen rerank |

### 6.3 对照组

对照组不重新计算时可直接读取已有结果：

| 对照组 | 来源 | 指标 |
| --- | --- | --- |
| P06B-H0 | `results/aisumercamp_qwen3e06b_eval/retrieval_metrics.csv` | PdfLoader no-rerank hybrid |
| M06B-H0 | `results/aisumercamp_qwen3e06b_mineru_eval/retrieval_metrics.csv` | MinerU no-rerank hybrid |

如果为了保证候选池参数完全一致而重新跑 no-rerank hybrid，必须输出到本轮新目录，不得覆盖既有结果。

## 7. 指标体系

### 7.1 主指标

对 rerank 后 top-10 计算：

- `Filename Recall@1`
- `Filename Recall@3`
- `Filename Recall@5`
- `Filename Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `Context Recall@10`

定义沿用前两份评估方案：

- 如果 top-k 任一 chunk 的 `basename(source_path)` 等于样本 `filename`，则该样本 `Filename Recall@k = 1`。
- `MRR@10` 使用首次命中正确 `filename` 的排名。
- `nDCG@10` 将正确 `filename` 视作唯一相关文档。
- `Context Precision@10` 为 top-10 chunk 中来自正确 `filename` 的比例。
- `Context Recall@10` 在当前只有文件级标注时等价于 `Filename Recall@10`。

### 7.2 Rerank 专用诊断指标

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `candidate_recall@30` | rerank 前 top-30 中是否包含正确 filename | 判断 rerank 理论上限 |
| `rerank_recall@10` | rerank 后 top-10 中是否包含正确 filename | 主结果 |
| `oracle_lift_room@10` | `candidate_recall@30 - no_rerank_recall@10` | 上游候选池中可被 rerank 挽救的空间 |
| `rescued@10` | no-rerank top-10 未命中，但 rerank top-10 命中 | rerank 修复数量 |
| `damaged@10` | no-rerank top-10 命中，但 rerank top-10 未命中 | rerank 伤害数量 |
| `rank_delta` | 正确 filename rerank 前 rank - rerank 后 rank | 排名改善幅度 |
| `rerank_fallback_count` | rerank 失败后回退原排序的样本数 | 稳定性 |
| `score_tie_count` | rerank score 相同导致无法区分的样本数 | 模型区分度 |

### 7.3 延迟和资源指标

每个实验组记录：

- `retrieval_avg_latency_ms`
- `rerank_avg_latency_ms`
- `total_avg_latency_ms`
- `rerank_p50_latency_ms`
- `rerank_p95_latency_ms`
- `rerank_max_latency_ms`
- `model_load_latency_ms`
- `peak_memory_mb`，如实现成本过高可标记为 `not_collected`
- `samples_per_second`

报告中必须明确说明：rerank 延迟是否包含模型加载时间。推荐正式指标不包含模型加载时间，模型加载单独记录。

## 8. Bad Case 分类

每条样本输出诊断标签：

| 错误类型 | 条件 | 说明 |
| --- | --- | --- |
| `candidate_miss` | rerank 前 top-30 不包含正确 filename | 上游 dense/sparse/fusion 没召回，rerank 无法修复 |
| `rerank_ranking_error` | top-30 包含正确 filename，但 rerank 后 top-10 不包含 | rerank 排序失败 |
| `rerank_damage` | no-rerank top-10 命中，但 rerank 后 top-10 未命中 | rerank 造成退化 |
| `context_noise` | top-10 命中正确 filename，但正确文件 chunk 占比低于 0.2 | 上下文噪声仍高 |
| `same_company_confusion` | top sources 与 gold filename 属于同公司不同报告 | 同主题报告混淆 |
| `model_unavailable` | 模型加载或预测失败 | 该模型组不可比 |

Bad case 文件必须额外统计：

- 高频失败 filename top-10。
- 高频混淆 source filename top-10。
- 每个模型相对于 no-rerank 的 `rescued` 和 `damaged` 样本清单。
- 广联达、千味央厨相关样本的单独小结。

## 9. 输出产物

所有产物写入：

```text
results/aisumercamp_qwen3e06b_rerank_eval/
```

建议目录结构：

```text
results/aisumercamp_qwen3e06b_rerank_eval/
├── report.md
├── index_validation.json
├── model_validation.json
├── train_manifest.json
├── retrieval_metrics.csv
├── rerank_metrics.csv
├── latency_metrics.csv
├── predictions.jsonl
├── badcases.jsonl
├── rescued_cases.jsonl
├── damaged_cases.jsonl
├── configs/
│   ├── aisumercamp_qwen3e06b.yaml
│   ├── aisumercamp_qwen3e06b_mineru.yaml
│   └── rerank_experiment.yaml
└── snapshots_manifest.json
```

字段要求：

### 9.1 `predictions.jsonl`

每行对应一个样本、一个实验组：

```json
{
  "experiment": "M06B-R1",
  "sample_id": "train-0001",
  "collection": "aisumercamp_qwen3e06b_mineru",
  "loader": "mineru_cached",
  "rerank_model_id": "bge_m3",
  "filename": "联邦制药-港股公司研究报告-创新突破三靶点战略联姻诺和诺德-25071225页.pdf",
  "page": "4",
  "question": "根据联邦制药（03933.HK）的公司发展历程，请简述其在2023年的重大产品临床进展。",
  "candidate_sources_top30": [
    "联邦制药-港股公司研究报告-创新突破三靶点战略联姻诺和诺德-25071225页.pdf",
    "联邦制药-公司研究报告胰岛素动保双轮驱动创新药开启新成长-25010120页.pdf"
  ],
  "candidate_chunk_ids_top30": [
    "mineru_0001_0003_abcd1234",
    "mineru_0002_0011_efgh5678"
  ],
  "candidate_scores_top30": [0.0],
  "reranked_sources_top10": [
    "联邦制药-港股公司研究报告-创新突破三靶点战略联姻诺和诺德-25071225页.pdf"
  ],
  "reranked_chunk_ids_top10": [
    "mineru_0001_0003_abcd1234"
  ],
  "rerank_scores_top10": [0.0],
  "gold_candidate_rank": 17,
  "gold_rerank_rank": 3,
  "hit@10": true,
  "latency_ms": {
    "retrieval": 900.0,
    "rerank": 120.0,
    "total": 1020.0
  }
}
```

### 9.2 `rerank_metrics.csv`

字段：

```text
experiment,collection,loader,retrieval_mode,rerank_model_id,rerank_model_name,status,
sample_count,candidate_recall@30,filename_recall@1,filename_recall@3,
filename_recall@5,filename_recall@10,mrr@10,ndcg@10,context_precision@10,
context_recall@10,rescued@10,damaged@10,rerank_fallback_count
```

### 9.3 `latency_metrics.csv`

字段：

```text
experiment,collection,loader,rerank_model_id,sample_id,
retrieval_latency_ms,rerank_latency_ms,total_latency_ms
```

## 10. 报告结构

最终报告写入：

```text
results/aisumercamp_qwen3e06b_rerank_eval/report.md
```

报告风格参考 `results/aisumercamp_qwen3e06b_mineru_eval/report.md`，必须包含以下章节。

### 10.1 Executive Summary

必须用 bullet 总结：

- 两个索引是否只读校验通过。
- 三个 rerank 模型是否都可用。
- PdfLoader 最优 rerank 组及其相对 no-rerank hybrid 的提升。
- MinerU 最优 rerank 组及其相对 no-rerank hybrid 的提升。
- 全局最佳组合。
- rerank 是否主要修复 `ranking_error`，以及还剩多少 `candidate_miss`。
- 是否建议进入下一轮生成评估。

### 10.2 Experiment Setup

表格列出：

- dataset
- sample count
- branch
- evaluation date
- output directory
- snapshot directory
- source Chroma/BM25 paths
- two collections
- retriever parameters
- rerank candidate top-k
- final top-k
- rerank models

### 10.3 Read-only Index Validation

分别展示 PdfLoader 和 MinerU 的校验结果：

- Chroma vector count
- BM25 num_docs
- indexed PDF count
- missing train filenames
- embedding dimension
- MinerU cache coverage
- loader metadata check

必须明确写出：

> 本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。

### 10.4 Model Validation

表格展示三个 rerank 模型：

- status
- load latency
- smoke predict latency
- provider
- device
- error message，若失败

### 10.5 Rerank Metrics

分三层展示：

1. PdfLoader rerank results。
2. MinerU rerank results。
3. PdfLoader vs MinerU 的最佳 rerank 对照。

每张表至少包含：

- `candidate_recall@30`
- `Recall@1`
- `Recall@3`
- `Recall@5`
- `Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `rescued@10`
- `damaged@10`

### 10.6 Lift Over No-rerank Baseline

必须展示每个 rerank 组相对既有 no-rerank hybrid 的 delta：

- `Delta Recall@10`
- `Delta MRR@10`
- `Delta nDCG@10`
- `Delta Context Precision@10`
- `Rescued - Damaged`
- `Latency Multiplier`

解释时要区分：

- 指标提升来自 top-10 命中变多。
- 指标提升来自正确文件排名更靠前。
- 指标下降来自 rerank damage 或候选池不足。

### 10.7 Latency and Cost

分别比较：

- MiniLM
- BGE v2-m3
- Qwen3 0.6B

必须说明：

- 是否适合作为离线评估默认 rerank。
- 是否适合作为交互式查询默认 rerank。
- 是否需要缓存、batch predict 或 GPU 才能接受。

### 10.8 Bad Case Analysis

至少包含：

- 按错误类型统计。
- 按实验组统计。
- 高频失败文件 top-10。
- 高频混淆文件 pair top-10。
- 广联达样本小结。
- 千味央厨样本小结。
- `candidate_miss` 与 `rerank_ranking_error` 的比例。

建议额外加入一张表：

| Case group | No-rerank status | Rerank status | Count | Interpretation |
| --- | --- | --- | ---: | --- |
| rescued | miss | hit | N | rerank 有效修复 |
| damaged | hit | miss | N | rerank 造成退化 |
| unchanged_hit | hit | hit | N | 已稳定命中 |
| unchanged_miss | miss | miss | N | 主要看候选召回 |

### 10.9 Recommendations

必须给出下一步建议：

1. 默认推荐哪个库 + 哪个 rerank 模型。
2. 如果 rerank 有明显提升，是否运行 `--generate --judge`。
3. 如果 candidate miss 仍高，是否应优化 hybrid candidate pool、query rewrite 或 metadata filter。
4. 如果 rerank damage 明显，是否应做 score blending，而不是完全用 rerank score 覆盖原排序。
5. 是否需要对同公司多报告做 filename/company/date-aware rerank。

## 11. 建议执行命令

以下命令是建议形式，正式执行前应根据最终脚本参数调整。命令不得包含 `ingest.py`、`preparse_mineru.py`
或 `--force`。

### 11.1 确认没有 ingestion / preparse 进程

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd \
  | grep -E 'scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner' \
  | grep -v grep
```

如果仍能看到 ingestion 或 preparse 进程，停止本轮正式评估。

### 11.2 创建只读快照

```bash
mkdir -p /tmp/aisumercamp_rerank_eval_snapshot
```

快照应包含两个库的 Chroma 和 BM25。复制时保留原始目录结构，并将快照路径写入
`snapshots_manifest.json`。

### 11.3 运行 rerank 评估

推荐新增一个只读评估入口，例如：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_rerank_eval.py \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --pdf-root AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --pdfloader-config config/experiments/aisumercamp_qwen3e06b.yaml \
  --mineru-config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --pdfloader-collection aisumercamp_qwen3e06b \
  --mineru-collection aisumercamp_qwen3e06b_mineru \
  --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank-model BAAI/bge-reranker-v2-m3 \
  --rerank-model Qwen/Qwen3-Reranker-0.6B \
  --candidate-top-k 30 \
  --final-top-k 10 \
  --output-dir results/aisumercamp_qwen3e06b_rerank_eval
```

如果模型需要 Hugging Face 下载，而本地未缓存，必须在执行记录中标记该模型的下载/加载状态；不要因单个模型失败
而中断全部实验。

## 12. 验收标准

本实验完成后应满足：

1. `results/aisumercamp_qwen3e06b_rerank_eval/report.md` 存在，并包含第 10 节定义的全部章节。
2. `index_validation.json` 显示两个库均通过只读索引校验，或明确说明失败原因。
3. `model_validation.json` 记录三个 rerank 模型的可用性。
4. `rerank_metrics.csv` 至少包含 6 个主实验组，除非某模型不可用并被明确标记。
5. `predictions.jsonl` 能追溯每条样本 rerank 前后的 sources、chunk ids 和 scores。
6. `badcases.jsonl` 区分 `candidate_miss`、`rerank_ranking_error` 和 `rerank_damage`。
7. 报告明确比较：
   - PdfLoader no-rerank vs PdfLoader rerank。
   - MinerU no-rerank vs MinerU rerank。
   - PdfLoader best rerank vs MinerU best rerank。
   - 三个 rerank 模型之间的准确率和延迟权衡。
8. Git diff 中不得出现对 `data/db/`、`data/mineru/`、`data/images/` 的修改。
