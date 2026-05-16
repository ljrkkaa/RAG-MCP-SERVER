# AISumerCamp MinerU + Qwen3-Embedding-0.6B 评估方案

## 1. 实验目标

本实验评估 `AISumerCamp_multiModal_RAG` 财报问答数据集在 `MinerU cached loader + semantic chunking + qwen3-embedding:0.6b` 链路中的表现，并与既有 `PdfLoader + qwen3-embedding:0.6b` baseline 做对照。

本轮只测试一个 embedding 模型，但替换 PDF 解析层：

| 项 | 配置 |
| --- | --- |
| PDF 解析 | `MinerU2.5-Pro-2604-1.2B` 预解析缓存 |
| Loader | `mineru_cached` |
| Embedding 模型 | `qwen3-embedding:0.6b` |
| 向量维度 | `1024` |
| Collection | `aisumercamp_qwen3e06b_mineru` |
| Config | `config/experiments/aisumercamp_qwen3e06b_mineru.yaml` |
| MinerU cache | `data/mineru/aisumercamp_qwen3e06b_mineru` |
| Chroma | `data/db/chroma/aisumercamp_qwen3e06b_mineru` |
| BM25 | `data/db/bm25/aisumercamp_qwen3e06b_mineru` |
| 评估集 | `AISumerCamp_multiModal_RAG/datas/train.json` |
| Baseline 对照 | `aisumercamp_qwen3e06b` |

核心问题：

1. MinerU 对财报表格、图片占位、页内结构的保留，是否提升 train 问答的文件级召回。
2. `Dense only` 与 `Hybrid RRF` 在 MinerU 解析文本上哪个更稳。
3. 与 `PdfLoader` baseline 相比，MinerU 是否降低 `table_parse_error` 和 `image_or_chart_parse_error` 类 bad case。
4. 在 MinerU 检索上下文基础上，使用 `.env` 中配置的 Qwen 模型生成答案时，答案准确性和忠实性如何。
5. MinerU 带来的 chunk 数量、chunk 噪声、检索延迟是否可接受。

## 2. 强制约束

本实验必须在 MinerU ingestion 完成后执行。评估阶段只允许读取已有索引，不允许修改数据库。

运行环境约束：

- 所有命令使用 uv/venv 环境：`.venv/bin/python`。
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
- 禁止运行 `scripts/preparse_mineru.py` 或任何 MinerU CLI。
- 禁止使用 `--force` 重建 collection。
- 禁止删除或覆盖 `data/db/chroma`、`data/db/bm25`、`data/mineru`、`data/images`。
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改已有 Chroma / BM25 / MinerU cache / image index。

允许操作：

- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru`。
- 读取 `data/db/chroma/aisumercamp_qwen3e06b_mineru`。
- 读取 `data/db/bm25/aisumercamp_qwen3e06b_mineru`。
- 读取 baseline 输出 `results/aisumercamp_qwen3e06b_eval/`，用于对照。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 写入实验输出到 `results/aisumercamp_qwen3e06b_mineru_eval/`。
- 写入评估报告、metrics、badcases、配置快照。

如果 MinerU cache 不完整、索引缺失、向量数为 0、BM25 缺失或 train 中 PDF 覆盖不完整，本轮评估必须标记为 `invalid_index`，不能自动触发 ingestion 或 preparse。

## 3. 数据范围

评估文件：

```text
AISumerCamp_multiModal_RAG/datas/train.json
```

当前 `train.json` 共 118 条样本，字段为：

| 字段 | 含义 |
| --- | --- |
| `filename` | 标准来源 PDF 文件名 |
| `page` | 标准来源页码 |
| `question` | 问题 |
| `answer` | 参考答案 |

本轮不额外切分 dev/test，直接使用完整 `train.json` 做正式评估。原因是样本量只有 118 条，且本轮目标是对比同一数据集在 `PdfLoader` 与 `MinerU` 两种解析链路下的差异。

评估 manifest 必须记录：

- `sample_id`
- `filename`
- `page`
- `question`
- `answer`
- `answer_length`
- `source_pdf_exists`
- `mineru_cache_exists`
- `source_pdf_indexed`
- `baseline_source_pdf_indexed`

注意：MinerU content list 有更好的页面结构，但经过 semantic chunking 后，chunk metadata 中 `page_num` 仍可能为空或只代表 chunk 起始页。因此主指标仍以 `filename` 命中文档为准；`page` 继续作为诊断指标。

## 4. 固定 Ingestion 前提

本轮基于已经完成的 MinerU 库：

```bash
bash scripts/run_aisumercamp_qwen3e06b_mineru_ingestion.sh
```

等价拆解命令：

```bash
.venv/bin/python scripts/preparse_mineru.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --output-dir data/mineru/aisumercamp_qwen3e06b_mineru

.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_qwen3e06b_mineru \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --force \
  -v
```

评估开始前必须确认 ingestion 已完成。确认方式：

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd | grep -E 'scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner' | grep -v grep
```

如果仍能看到 `scripts/ingest.py`、`preparse_mineru.py` 或 MinerU CLI，说明 ingestion 或 preparse 仍在运行，不能开始正式评估。

当前已知完成状态可作为参考，不作为硬编码标准：

- MinerU cache：`132 / 132` PDF。
- Chroma chunks：约 `5375`。
- Chroma 目录：约 `141M`。
- BM25 目录：约 `65M`。

## 5. 评估前置检查

评估脚本开始前执行只读索引校验。

检查项：

1. MinerU cache directory 是否存在。
2. MinerU cache 中 `*_content_list_v2.json` 或 `.md` 覆盖源目录全部 132 个 PDF。
3. Chroma persist directory 是否存在。
4. Chroma collection `aisumercamp_qwen3e06b_mineru` 是否存在。
5. Chroma collection count 是否大于 0。
6. 抽样 embedding 维度是否为 `1024`。
7. 抽样 chunk 的 `loader` metadata 是否为 `mineru_cached`。
8. 抽样 chunk 的 `mineru_output_dir` 是否指向 `data/mineru/aisumercamp_qwen3e06b_mineru`。
9. BM25 文件是否存在：

```text
data/db/bm25/aisumercamp_qwen3e06b_mineru/aisumercamp_qwen3e06b_mineru_bm25.json
```

10. BM25 metadata 中 `num_docs` 是否大于 0。
11. Chroma metadata 中 `source_path` 的 basename 是否覆盖 `train.json` 的全部 `filename`。
12. BM25 sample chunk id 是否能在同 collection 的 Chroma 中回查。
13. Baseline 评估结果目录 `results/aisumercamp_qwen3e06b_eval/` 是否存在；不存在时仍可跑 MinerU 评估，但对照报告标记为 `baseline_missing`。

失败处理：

| 检查项 | 失败状态 | 处理 |
| --- | --- | --- |
| MinerU cache 不完整 | `invalid_mineru_cache` | 停止评估 |
| Chroma 不存在 | `invalid_index` | 停止评估 |
| Chroma count 为 0 | `invalid_index` | 停止评估 |
| 维度不是 1024 | `invalid_dimension` | 停止评估 |
| loader 不是 `mineru_cached` | `invalid_loader` | 停止评估 |
| BM25 缺失 | `invalid_sparse_index` | Dense 可选，Hybrid 停止 |
| train PDF 覆盖不完整 | `invalid_coverage` | 停止正式指标，只输出诊断 |
| BM25 chunk 无法回查 Chroma | `invalid_sparse_join` | Hybrid 停止 |
| baseline 结果缺失 | `baseline_missing` | 继续 MinerU 单库评估，跳过对照结论 |

这些检查只能读取数据库，不能尝试自动修复。

## 6. 实验组设计

只测试 `qwen3-embedding:0.6b`，但保留三条 query 链路：

| 实验组 | Embedding | Loader | Retrieval | 生成 | 目的 |
| --- | --- | --- | --- | --- | --- |
| M06B-Q0 | Qwen3 0.6B | MinerU cached | Dense only | 否 | MinerU dense 检索基线 |
| M06B-Q1 | Qwen3 0.6B | MinerU cached | Hybrid RRF | 否 | MinerU 混合召回效果 |
| M06B-G1 | Qwen3 0.6B | MinerU cached | Hybrid RRF | 是，Qwen | MinerU 端到端问答效果 |
| CMP-B0 | Qwen3 0.6B | PdfLoader | Dense/Hybrid | 否 | 与 baseline 指标对照 |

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

MinerU 诊断指标：

- `MinerU Cache Coverage`：132 个源 PDF 中有完整 MinerU cache 的比例。
- `MinerU Loader Ratio`：Chroma chunks 中 `loader == mineru_cached` 的比例，期望为 100%。
- `Image Placeholder Ratio`：chunk text 中包含 `[IMAGE:` 的比例。
- `Page Metadata Coverage`：chunk metadata 中包含 `page_num` 的比例。
- `Avg Chunk Length` / `P95 Chunk Length`：评估 MinerU 文本结构是否导致 chunk 过短或过长。

Baseline 对照指标：

- `Delta Recall@10 = MinerU Recall@10 - PdfLoader Recall@10`
- `Delta MRR@10 = MinerU MRR@10 - PdfLoader MRR@10`
- `Delta Context Precision@10`
- `Delta Query Latency`
- `Delta Chunk Count`
- `Delta Indexed PDF Count`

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
- 该指标只用于诊断，不作为主结论，因为 semantic chunking 后页码 metadata 不一定稳定。

### 7.2 生成指标

基于 `M06B-G1` 的 top-10 hybrid context 调用 Qwen 生成答案。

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

| 标签 | 说明 |
| --- | --- |
| `index_missing` | 标准 `filename` 未进入索引 |
| `mineru_cache_missing` | 标准 PDF 缺少 MinerU cache |
| `retrieval_miss` | 文档已入库，但 top-10 未召回标准 PDF |
| `ranking_error` | 标准 PDF 被召回但排名靠后 |
| `context_noise` | top-10 命中标准 PDF，但无关 chunk 太多 |
| `page_mismatch` | 文件命中但页码或附近页面不对 |
| `mineru_table_parse_error` | 答案依赖表格，但 MinerU 文本仍未保留可用结构 |
| `mineru_image_parse_error` | 答案依赖图表/图片，MinerU 只有占位或 OCR 不足 |
| `chunk_boundary_error` | MinerU 文本正常，但 semantic chunking 切断答案上下文 |
| `baseline_regression` | PdfLoader 命中但 MinerU 未命中 |
| `generation_hallucination` | 检索上下文不足时模型仍编造 |
| `answer_format_error` | 模型输出不是合法 JSON 或字段缺失 |

Bad case 字段：

- `sample_id`
- `filename`
- `page`
- `question`
- `gold_answer`
- `retrieval_mode`
- `baseline_hit_rank`
- `mineru_hit_rank`
- `top_sources`
- `top_chunk_ids`
- `top_scores`
- `top_pages`
- `generated_answer`
- `judge_scores`
- `error_type`
- `diagnosis`

## 9. 输出目录设计

建议输出到：

```text
results/aisumercamp_qwen3e06b_mineru_eval/
  index_validation.json
  train_manifest.json
  configs/
    aisumercamp_qwen3e06b_mineru.yaml
    settings.yaml
  retrieval_metrics.csv
  baseline_comparison.csv
  generation_metrics.csv
  latency_metrics.csv
  predictions.jsonl
  badcases.jsonl
  report.md
```

输出职责：

| 文件 | 内容 |
| --- | --- |
| `index_validation.json` | MinerU cache、Chroma、BM25 的只读检查结果 |
| `train_manifest.json` | 118 条 train 样本和索引覆盖状态 |
| `retrieval_metrics.csv` | M06B-Q0/M06B-Q1 检索指标 |
| `baseline_comparison.csv` | MinerU 与 PdfLoader baseline 的逐指标差异 |
| `generation_metrics.csv` | M06B-G1 生成与 judge 指标 |
| `latency_metrics.csv` | 检索、生成、judge 延迟 |
| `predictions.jsonl` | 每条样本的检索结果、生成答案和评判结果 |
| `badcases.jsonl` | 失败样本归因 |
| `report.md` | 最终总结 |

## 10. 推荐执行顺序

### Step 1. 确认 ingestion 完成

确认没有 ingestion / MinerU / Ollama embedding 进程：

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd | grep -E 'scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner' | grep -v grep
```

确认 MinerU cache 与 Chroma 覆盖：

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
cache = Path("data/mineru/aisumercamp_qwen3e06b_mineru")
print("mineru cached pdfs:", len(list(cache.glob("*/*/*_content_list_v2.json"))))
PY
```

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
results/aisumercamp_qwen3e06b_mineru_eval/index_validation.json
```

校验失败时停止评估，不能自动 ingestion 或 preparse。

### Step 4. 跑检索评估

当前可复用 `scripts/run_aisumercamp_qwen3e06b_eval.py`，通过参数指向 MinerU collection：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --collection aisumercamp_qwen3e06b_mineru \
  --bm25-path data/db/bm25/aisumercamp_qwen3e06b_mineru/aisumercamp_qwen3e06b_mineru_bm25.json \
  --output-dir results/aisumercamp_qwen3e06b_mineru_eval
```

推荐先跑 retrieval-only，因为它不调用外部 Qwen 生成模型，速度快，也能先判断 MinerU 库是否优于 baseline。

### Step 5. 跑生成评估

仅对 `M06B-Q1` 的 top-10 context 运行生成：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --collection aisumercamp_qwen3e06b_mineru \
  --bm25-path data/db/bm25/aisumercamp_qwen3e06b_mineru/aisumercamp_qwen3e06b_mineru_bm25.json \
  --output-dir results/aisumercamp_qwen3e06b_mineru_eval \
  --generate \
  --judge
```

如果 Qwen API 失败：

- 保留 retrieval metrics。
- `generation_metrics.csv` 标记 `generation_failed`。
- 不重跑 ingestion，不修改索引。

### Step 6. 输出对照报告

报告必须包含：

1. MinerU cache 与索引有效性。
2. train PDF 覆盖情况。
3. MinerU Dense vs Hybrid 检索指标。
4. MinerU vs PdfLoader baseline 的 Recall/MRR/latency 差异。
5. Hybrid + Qwen 生成指标。
6. 表格题、图片题、纯文本题的 bad case 占比变化。
7. 是否建议保留 MinerU 作为默认 AISumerCamp ingestion 路径。

## 11. 推荐结论规则

| 条件 | 结论 |
| --- | --- |
| `Filename Recall@10 < 0.75` | MinerU 解析不能弥补当前检索问题，先优化检索/切分 |
| MinerU Hybrid 比 MinerU Dense Recall@10 高 3% 以上 | MinerU 路径默认使用 Hybrid RRF |
| MinerU Hybrid 比 MinerU Dense 更差 | 检查 BM25 分词、MinerU OCR 噪声和 chunk 噪声 |
| MinerU Recall@10 比 PdfLoader 高 3% 以上 | MinerU 对 AISumerCamp 有明确检索收益 |
| MinerU Recall@10 与 PdfLoader 接近，但 badcase 中表格错误下降 | MinerU 对结构化问题有收益，可按题型启用 |
| MinerU Recall@10 低于 PdfLoader | 检查 MinerU 文本噪声、图片占位、标题/页眉重复导致的 chunk 污染 |
| `mineru_table_parse_error` 仍占 badcase 主导 | 需要表格结构化抽取或表格专用 retrieval |
| `mineru_image_parse_error` 占 badcase 主导 | 需要开启 vision caption 或独立 Visual RAG ingestion |
| `chunk_boundary_error` 占 badcase 主导 | 调整 `chunk_size`、`chunk_overlap` 或 semantic chunking 阈值 |
| `Faithfulness >= 4` 且 `Correctness >= 4` 占比高 | MinerU + Qwen 生成链路可作为当前主方案 |

本轮默认推荐把 `aisumercamp_qwen3e06b` 作为 PdfLoader baseline，把 `aisumercamp_qwen3e06b_mineru` 作为解析增强实验组。最终结论必须同时看检索指标、bad case 归因和生成忠实性，不能只根据单一 Recall 指标决定。
