# AISumerCamp Qwen3-Embedding-0.6B 评估方案

## 1. 实验目标

本实验评估 `AISumerCamp_multiModal_RAG` 财报问答数据集在当前 RAG 工程链路中的表现。
本轮只测试一个 embedding 模型：


| 项             | 配置                                            |
| ---------------- | ------------------------------------------------- |
| Embedding 模型 | `qwen3-embedding:0.6b`                          |
| 向量维度       | `1024`                                          |
| Collection     | `aisumercamp_qwen3e06b`                         |
| Config         | `config/experiments/aisumercamp_qwen3e06b.yaml` |
| Chroma         | `data/db/chroma/aisumercamp_qwen3e06b`          |
| BM25           | `data/db/bm25/aisumercamp_qwen3e06b`            |
| 评估集         | `AISumerCamp_multiModal_RAG/datas/train.json`   |

核心问题：

1. 当前 `PdfLoader + semantic chunking + qwen3-embedding:0.6b` 是否能稳定召回正确财报。
2. `Dense only` 与 `Hybrid RRF` 在中文财报问答上哪个更稳。
3. 在召回上下文基础上，使用 `.env` 中配置的 Qwen 模型生成答案时，答案准确性和忠实性如何。
4. Bad case 主要来自检索失败、PDF 表格/图像解析失败，还是生成阶段幻觉。

## 2. 强制约束

本实验必须在 AISumerCamp ingestion 完成后执行。评估阶段只允许读取已有索引，不允许修改数据库。

运行环境约束：

- 所有命令使用 uv 环境：`.venv/bin/python`。
- 执行生成或 LLM-as-judge 前先加载 `.env`：

```bash
set -a
source .env
set +a
```

- 生成模型和评判模型使用 `.env` 中的 DashScope Qwen 配置：
  - `DASHSCOPE_API_KEY`
  - `DASHSCOPE_BASE_URL`
  - 默认模型使用 `config/settings.yaml` 中的 `qwen3.6-plus`。

禁止操作：

- 禁止在评估阶段运行 `scripts/ingest.py`。
- 禁止使用 `--force` 重建 collection。
- 禁止删除或覆盖 `data/db/chroma`、`data/db/bm25`、`data/images`。
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改已有 Chroma / BM25 / image index。

允许操作：

- 读取 `data/db/chroma/aisumercamp_qwen3e06b`。
- 读取 `data/db/bm25/aisumercamp_qwen3e06b`。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 写入实验输出到 `results/aisumercamp_qwen3e06b_eval/`。
- 写入评估报告、metrics、badcases、配置快照。

如果索引缺失、向量数为 0、BM25 缺失或 train 中 PDF 覆盖不完整，本轮评估必须标记为
`invalid_index`，不能自动触发 ingestion。

## 3. 数据范围

评估文件：

```text
AISumerCamp_multiModal_RAG/datas/train.json
```

当前 `train.json` 共 118 条样本，字段为：


| 字段       | 含义                |
| ------------ | --------------------- |
| `filename` | 标准来源 PDF 文件名 |
| `page`     | 标准来源页码        |
| `question` | 问题                |
| `answer`   | 参考答案            |

本轮不再额外切分 dev/test，直接使用完整 `train.json` 做正式评估。原因是样本量只有 118 条，
且用户明确要求只测试 `train.json`。

评估 manifest 必须记录：

- `sample_id`
- `filename`
- `page`
- `question`
- `answer`
- `answer_length`
- `source_pdf_exists`
- `source_pdf_indexed`

注意：当前项目 `PdfLoader` 生成的 chunk metadata 主要包含 `source_path` 和 `chunk_index`，
不保证有稳定的页码字段。因此检索主指标以 `filename` 命中文档为准；`page` 只作为诊断指标。

## 4. 固定 Ingestion 前提

本轮基于已经或正在写入的 AISumerCamp 0.6B 库：

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_qwen3e06b \
  --config config/experiments/aisumercamp_qwen3e06b.yaml \
  --force \
  -v
```

评估开始前必须确认该命令已完成。确认方式：

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd | grep -E 'scripts/ingest.py|ollama runner' | grep -v grep
```

如果仍能看到 `scripts/ingest.py`，说明 ingestion 仍在运行，不能开始正式评估。

## 5. 评估前置检查

评估脚本开始前执行只读索引校验。

检查项：

1. Chroma persist directory 是否存在。
2. Chroma collection `aisumercamp_qwen3e06b` 是否存在。
3. Chroma collection count 是否大于 0。
4. 抽样 embedding 维度是否为 `1024`。
5. BM25 文件是否存在：

```text
data/db/bm25/aisumercamp_qwen3e06b/aisumercamp_qwen3e06b_bm25.json
```

6. BM25 metadata 中 `num_docs` 是否大于 0。
7. Chroma metadata 中 `source_path` 的 basename 是否覆盖 `train.json` 的全部 `filename`。
8. BM25 sample chunk id 是否能在同 collection 的 Chroma 中回查。

失败处理：


| 检查项                     | 失败状态               | 处理                     |
| ---------------------------- | ------------------------ | -------------------------- |
| Chroma 不存在              | `invalid_index`        | 停止评估                 |
| Chroma count 为 0          | `invalid_index`        | 停止评估                 |
| 维度不是 1024              | `invalid_dimension`    | 停止评估                 |
| BM25 缺失                  | `invalid_sparse_index` | Dense 可选，Hybrid 停止  |
| train PDF 覆盖不完整       | `invalid_coverage`     | 停止正式指标，只输出诊断 |
| BM25 chunk 无法回查 Chroma | `invalid_sparse_join`  | Hybrid 停止              |

这些检查只能读取数据库，不能尝试自动修复。

## 6. 实验组设计

只测试 `qwen3-embedding:0.6b`，但保留三条 query 链路：


| 实验组  | Embedding  | Retrieval  | 生成     | 目的             |
| --------- | ------------ | ------------ | ---------- | ------------------ |
| A06B-Q0 | Qwen3 0.6B | Dense only | 否       | 检索 dense 基线  |
| A06B-Q1 | Qwen3 0.6B | Hybrid RRF | 否       | 检索混合召回效果 |
| A06B-G1 | Qwen3 0.6B | Hybrid RRF | 是，Qwen | 端到端问答效果   |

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

生成参数：

```yaml
llm:
  provider: openai-compatible
  base_url: ${DASHSCOPE_BASE_URL}
  api_key: ${DASHSCOPE_API_KEY}
  model: qwen3.6-plus
  temperature: 0.0
  max_tokens: 1024
```

推荐生成提示词：

```text
你是一名严谨的金融研报问答助手。请只根据给定检索上下文回答问题。
如果上下文不足以回答，请回答“根据已检索到的材料无法确定”。

输出必须是 JSON：
{
  "answer": "简洁但完整的中文答案",
  "supporting_filename": "最主要依据的文件名",
  "supporting_page": "如上下文包含页码则填写页码，否则为空字符串",
  "confidence": "high|medium|low"
}

问题：
{question}

检索上下文：
{context}
```

## 7. 指标体系

### 7.1 检索指标

主指标：

- `Filename Recall@1`
- `Filename Recall@3`
- `Filename Recall@5`
- `Filename Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `Context Recall@10`

定义：

- 如果 top-k 任一 chunk 的 `basename(source_path)` 等于样本 `filename`，则该样本 `Filename Recall@k = 1`。
- `MRR@10` 使用首次命中正确 `filename` 的排名。
- `nDCG@10` 将正确 `filename` 视作唯一相关文档。
- `Context Precision@10` 为 top-10 chunk 中来自正确 `filename` 的比例。
- `Context Recall@10` 在当前只有文件级标注时等价于 `Filename Recall@10`。

辅助指标：

- `Query Latency`
- `Dense Latency`
- `Sparse Latency`
- `Fusion Latency`
- `Vector Count`
- `BM25 num_docs`
- `Indexed PDF Count`

页码诊断指标：

- `Page Mention Hit@10`：如果 chunk text 或 metadata 中能识别出标准 `page`，记录命中。
- 该指标只用于诊断，不作为主结论，因为当前 PdfLoader 不保证页码 metadata 稳定。

### 7.2 生成指标

基于 `A06B-G1` 的 top-10 hybrid context 调用 Qwen 生成答案。

自动字符串指标：

- `Answer Exact Match`：预测答案与参考答案完全一致，预计偏低，只作辅助。
- `Token F1`：中文按字符或 jieba 分词计算 overlap F1。
- `ROUGE-L`：衡量长答案和摘要类问题的覆盖度。

LLM-as-judge 指标，使用 `.env` 中的 Qwen：

- `Answer Correctness`：答案是否与参考答案语义一致，0 到 5 分。
- `Faithfulness`：答案是否完全由检索上下文支持，0 到 5 分。
- `Answer Relevancy`：答案是否直接回答问题，0 到 5 分。
- `Citation Correctness`：输出的 `supporting_filename` 是否等于标准 `filename`。

推荐 judge 提示词：

```text
你是评测员。请根据问题、参考答案、模型答案、检索上下文进行评分。

评分维度：
1. correctness: 模型答案与参考答案语义一致程度，0-5。
2. faithfulness: 模型答案是否被检索上下文支持，0-5。
3. relevancy: 模型答案是否直接回答问题，0-5。

只输出 JSON：
{
  "correctness": 0,
  "faithfulness": 0,
  "relevancy": 0,
  "reason": "一句话说明主要问题"
}

问题：
{question}

参考答案：
{gold_answer}

模型答案：
{pred_answer}

检索上下文：
{context}
```

## 8. Bad Case 归因

每条失败样本输出到 `badcases.jsonl`。

归因标签：


| 标签                         | 说明                                               |
| ------------------------------ | ---------------------------------------------------- |
| `index_missing`              | 标准`filename` 未进入索引                          |
| `retrieval_miss`             | 文档已入库，但 top-10 未召回标准 PDF               |
| `ranking_error`              | 标准 PDF 被召回但排名靠后                          |
| `context_noise`              | top-10 命中标准 PDF，但无关 chunk 太多             |
| `page_mismatch`              | 文件命中但页码或附近页面不对                       |
| `table_parse_error`          | 答案依赖表格，PdfLoader 文本化后结构丢失           |
| `image_or_chart_parse_error` | 答案依赖图表/图片，当前 ingestion 未做视觉 caption |
| `generation_hallucination`   | 检索上下文不足时模型仍编造                         |
| `answer_format_error`        | 模型输出不是合法 JSON 或字段缺失                   |

Bad case 字段：

- `sample_id`
- `filename`
- `page`
- `question`
- `gold_answer`
- `retrieval_mode`
- `top_sources`
- `top_chunk_ids`
- `top_scores`
- `generated_answer`
- `judge_scores`
- `error_type`
- `diagnosis`

## 9. 输出目录设计

建议输出到：

```text
results/aisumercamp_qwen3e06b_eval/
  index_validation.json
  train_manifest.json
  configs/
    aisumercamp_qwen3e06b.yaml
    settings.yaml
  retrieval_metrics.csv
  generation_metrics.csv
  latency_metrics.csv
  predictions.jsonl
  badcases.jsonl
  report.md
```

输出职责：


| 文件                     | 内容                                   |
| -------------------------- | ---------------------------------------- |
| `index_validation.json`  | 只读索引检查结果                       |
| `train_manifest.json`    | 118 条 train 样本和索引覆盖状态        |
| `retrieval_metrics.csv`  | Q0/Q1 检索指标                         |
| `generation_metrics.csv` | G1 生成与 judge 指标                   |
| `latency_metrics.csv`    | 检索、生成、judge 延迟                 |
| `predictions.jsonl`      | 每条样本的检索结果、生成答案和评判结果 |
| `badcases.jsonl`         | 失败样本归因                           |
| `report.md`              | 最终总结                               |

## 10. 推荐执行顺序

### Step 1. 等待 ingestion 完成

确认没有 ingestion 进程：

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd | grep -E 'scripts/ingest.py|ollama runner' | grep -v grep
```

确认 Chroma 覆盖 PDF 数应接近 `132`，且至少覆盖 `train.json` 涉及的所有 `filename`。

### Step 2. 加载 env

```bash
set -a
source .env
set +a
```

确认变量存在，不打印 key：

```bash
.venv/bin/python - <<'PY'
import os
print("DASHSCOPE_API_KEY", "set" if os.getenv("DASHSCOPE_API_KEY") else "missing")
print("DASHSCOPE_BASE_URL", os.getenv("DASHSCOPE_BASE_URL", "missing"))
PY
```

### Step 3. 只读索引校验

运行评估脚本的 validation 阶段，生成：

```text
results/aisumercamp_qwen3e06b_eval/index_validation.json
```

校验失败时停止评估，不能自动 ingestion。

### Step 4. 跑检索评估

对 118 条 train 样本运行：

- `A06B-Q0`: Dense only
- `A06B-Q1`: Hybrid RRF

推荐先跑 retrieval-only，因为它不调用外部 Qwen 生成模型，速度快，也能先判断库是否可用。

### Step 5. 跑生成评估

仅对 `A06B-Q1` 的 top-10 context 运行生成：

- 生成答案：Qwen `qwen-plus`
- 自动指标：EM/F1/ROUGE-L
- LLM-as-judge：Qwen `qwen-plus`

如果 Qwen API 失败：

- 保留 retrieval metrics。
- `generation_metrics.csv` 标记 `generation_failed`。
- 不重跑 ingestion，不修改索引。

### Step 6. 输出报告

报告必须包含：

1. 索引有效性。
2. train PDF 覆盖情况。
3. Dense vs Hybrid 检索指标。
4. Hybrid + Qwen 生成指标。
5. 表格题、图片题、纯文本题的 bad case 占比。
6. 是否建议下一轮改用 MinerU 或 vision caption ingestion。

## 11. 推荐结论规则


| 条件                                             | 结论                                                  |
| -------------------------------------------------- | ------------------------------------------------------- |
| `Filename Recall@10 < 0.75`                      | 先优化检索/解析，不急着看生成模型                     |
| Hybrid 比 Dense Recall@10 高 3% 以上             | 默认使用 Hybrid RRF                                   |
| Hybrid 比 Dense 更差                             | 检查 BM25 分词、中文停用词和 chunk 噪声               |
| `Faithfulness >= 4` 且 `Correctness >= 4` 占比高 | 当前 Qwen 生成链路可作为 baseline                     |
| `retrieval_miss` 占 badcase 主导                 | 优先调 chunking、embedding 或 query rewrite           |
| `table_parse_error` 占 badcase 主导              | 下一轮引入 MinerU 表格解析                            |
| `image_or_chart_parse_error` 占 badcase 主导     | 下一轮开启 vision caption 或独立 Visual RAG ingestion |
| `generation_hallucination` 占 badcase 主导       | 收紧 prompt，要求 insufficient context 时拒答         |

本轮默认推荐先完成 `PdfLoader` baseline。只有当 bad case 明确显示表格/图像解析损失显著时，再单独设计
`MinerU + qwen3-embedding:0.6b` 的第二轮 ingestion 与评估，避免把解析变量和当前 baseline 混在一起。
