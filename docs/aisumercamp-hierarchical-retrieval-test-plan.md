# AISumerCamp 多级检索测试方案

## 1. 实验目标

本实验验证 `AISumerCamp_multiModal_RAG` 财报问答数据集在
`MinerU cached loader + 文档级画像粗筛 + chunk 级 Hybrid 检索` 链路中的表现。

本轮重点不是重新比较 PDF 解析器，而是测试新增的多级检索结构是否能缓解单层 chunk 检索中的
同公司、同主题、不同报告混淆问题。

核心问题：

1. 文档级画像 collection `aisumercamp_docs` 是否能在 top-k 中召回标准答案所在报告。
2. 在文档级候选约束下，chunk 级 collection `aisumercamp_hierarchical_20260517`
   是否比全局单层 Hybrid 更容易命中正确文件。
3. 多级检索失败时，问题来自文档级粗筛、chunk 级中筛、排序，还是生成。
4. 文档画像中的标题、日期、关键词、摘要、高频指标是否足以支持金融研报问答的文件级召回。
5. 多级检索带来的额外延迟是否可接受。

## 2. 固定 Ingestion 前提

本实验基于已经完成或正在执行的多级检索 ingestion。固定命令如下：

```bash
uv run python scripts/ingest.py \
  --path data/mineru/aisumercamp_qwen3e06b_mineru \
  --collection aisumercamp_hierarchical_20260517 \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --force
```

对应配置：

```text
config/experiments/aisumercamp_qwen3e06b_mineru.yaml
```

关键配置项：

| 项 | 配置 |
| --- | --- |
| Loader | `mineru_cached` |
| MinerU cache | `data/mineru/aisumercamp_qwen3e06b_mineru` |
| Embedding | `qwen3-embedding:0.6b` |
| Embedding dimensions | `1024` |
| Chroma persist directory | `data/db/chroma/aisumercamp_qwen3e06b_mineru` |
| Chunk collection | `aisumercamp_hierarchical_20260517` |
| Document profile collection | `aisumercamp_docs` |
| BM25 directory | `data/db/bm25/aisumercamp_hierarchical_20260517` |
| Document profiler LLM | `qcwind/qwen3-8b-instruct-Q4-K-M` via Ollama |
| Splitter | `semantic` |
| Batch size | `128` |

评估开始前必须确认 ingestion 已完成。确认方式：

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd \
  | grep -E 'scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner' \
  | grep -v grep
```

如果仍能看到 `scripts/ingest.py` 或 MinerU 预处理进程，本轮正式评估必须等待。

## 3. 强制约束

本实验是只读测试。评估阶段禁止修改 Chroma、BM25、MinerU cache、image index 或 ingestion history。

禁止操作：

- 禁止运行 `scripts/ingest.py`。
- 禁止运行 `scripts/preparse_mineru.py` 或任何 MinerU CLI。
- 禁止使用 `--force` 重建 collection。
- 禁止删除、覆盖或移动以下目录：
  - `data/db/chroma/aisumercamp_qwen3e06b_mineru`
  - `data/db/bm25/aisumercamp_hierarchical_20260517`
  - `data/mineru/aisumercamp_qwen3e06b_mineru`
  - `data/images`
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改已有 Chroma / BM25 / MinerU cache / image index。

允许操作：

- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru`。
- 读取 `data/db/chroma/aisumercamp_qwen3e06b_mineru`。
- 读取 `data/db/bm25/aisumercamp_hierarchical_20260517`。
- 读取 `data/db/ingestion_history.db` 和 `data/db/image_index.db` 做覆盖诊断。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 读取已有 baseline 结果目录做对照。
- 写入本轮结果到 `results/aisumercamp_hierarchical_20260517_eval/`。

## 4. 数据范围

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

本轮主指标仍使用文件级标注。原因是 semantic chunking 后，chunk 的页码 metadata 可能为空或只代表起始页。
`page` 字段只作为诊断指标使用。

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

## 5. 多级检索链路定义

### 5.1 文档级画像库

文档级 collection：

```text
aisumercamp_docs
```

每篇报告对应一条文档画像记录。记录内容来自 `DocumentProfiler`，主要字段包括：

- `document_title`
- `report_date`
- `toc_keywords`
- `abstract`
- `key_metrics`
- `source_path`
- `file_name`
- `doc_hash`
- `cache_dir`
- `profile_version`

其中 `document_title` 和 `report_date` 当前主要来自文件名规则抽取；
`toc_keywords`、`abstract`、`key_metrics` 由 Ollama 文档画像总结器生成，失败时填 `未明确`。

文档级 profile text 模板：

```text
报告标题：{document_title}
发布日期：{report_date}
目录关键词：{toc_keywords}
摘要：{abstract}
高频指标：{key_metrics}
```

### 5.2 Chunk 级正文库

Chunk collection：

```text
aisumercamp_hierarchical_20260517
```

该 collection 存储 MinerU cache 文本经过 semantic chunking 后的正文 chunk。
每个 chunk metadata 继承文档画像字段，因此 chunk 上也应能看到：

- `document_title`
- `report_date`
- `toc_keywords`
- `abstract`
- `key_metrics`
- `doc_hash`
- `source_path`
- `chunk_index`
- `source_ref`

BM25 索引路径：

```text
data/db/bm25/aisumercamp_hierarchical_20260517/aisumercamp_hierarchical_20260517_bm25.json
```

### 5.3 查询流程

推荐多级检索流程：

```text
question
  -> 文档级 Dense search: aisumercamp_docs top-N
  -> 提取候选 doc_hash / source_path
  -> chunk 级 Hybrid search: aisumercamp_hierarchical_20260517
  -> 只保留候选文档内 chunk
  -> RRF / rerank / final top-k
  -> 可选 Qwen 生成
```

如果文档级候选为空，允许根据配置回退到全局 chunk hybrid search，但必须在输出中标记：

```text
fallback_global_chunk_search
```

## 6. 索引前置检查

评估脚本开始前执行只读索引校验。任何失败都不得自动修复。

### 6.1 MinerU cache 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| MinerU cache 目录存在 | 是 | `invalid_mineru_cache` |
| `*_content_list_v2.json` 或 `.md` 覆盖源 PDF | 是 | `invalid_mineru_cache` |
| cache 内可定位 `hybrid_auto` 目录 | 是 | `invalid_mineru_cache` |

### 6.2 文档级 collection 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| Chroma persist directory 存在 | 是 | `invalid_doc_index` |
| Collection `aisumercamp_docs` 存在 | 是 | `invalid_doc_index` |
| `aisumercamp_docs.count() > 0` | 是 | `invalid_doc_index` |
| embedding dimension = 1024 | 是 | `invalid_doc_dimension` |
| 抽样 metadata 包含 `document_title` | 是 | `invalid_doc_profile` |
| 抽样 metadata 包含 `abstract` | 是 | `invalid_doc_profile` |
| 抽样 metadata 包含 `key_metrics` | 是 | `invalid_doc_profile` |
| `profile_version == filename_ollama_v1` | 是 | `invalid_doc_profile` |

### 6.3 Chunk 级 collection 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| Collection `aisumercamp_hierarchical_20260517` 存在 | 是 | `invalid_chunk_index` |
| Chroma count > 0 | 是 | `invalid_chunk_index` |
| embedding dimension = 1024 | 是 | `invalid_chunk_dimension` |
| 抽样 chunk `loader == mineru_cached` | 是 | `invalid_chunk_loader` |
| 抽样 chunk 包含 `doc_hash` | 是 | `invalid_chunk_metadata` |
| 抽样 chunk 包含 `document_title` | 是 | `invalid_chunk_metadata` |
| train PDF 覆盖完整 | 是 | `invalid_chunk_coverage` |

### 6.4 BM25 检查

| 检查项 | 期望 | 失败状态 |
| --- | --- | --- |
| BM25 文件存在 | 是 | `invalid_sparse_index` |
| BM25 metadata `num_docs > 0` | 是 | `invalid_sparse_index` |
| BM25 metadata collection 正确 | `aisumercamp_hierarchical_20260517` | `invalid_sparse_index` |
| BM25 sample chunk id 能在 Chroma 回查 | 是 | `invalid_sparse_join` |

### 6.5 覆盖一致性检查

必须检查三组覆盖是否一致：

1. `train.json` 标准 filename。
2. `aisumercamp_docs` 文档画像 metadata 中的 source file。
3. `aisumercamp_hierarchical_20260517` chunk metadata 中的 source file。

如果文档级画像覆盖完整，但 chunk 覆盖不完整，标记为：

```text
invalid_doc_chunk_alignment
```

如果 chunk 覆盖完整，但文档级画像缺失，标记为：

```text
invalid_doc_profile_coverage
```

## 7. 实验组设计

### 7.1 主实验组

| 实验组 | 检索链路 | 输出 top-k | 是否生成 | 目的 |
| --- | --- | ---: | --- | --- |
| `HIER-DOC` | 只检索 `aisumercamp_docs` | 10 | 否 | 判断文档级粗筛能否找对报告 |
| `HIER-CHUNK` | `aisumercamp_docs` top-N -> 候选内 chunk Hybrid | 10 | 否 | 判断多级检索最终 chunk 召回 |
| `HIER-GEN` | `HIER-CHUNK` top-10 -> Qwen 生成 | 10 | 是 | 判断端到端问答效果 |
| `FLAT-HYBRID` | 直接全局 chunk Hybrid | 10 | 否 | 对照单层检索 |

### 7.2 可选对照组

| 实验组 | Collection | 目的 |
| --- | --- | --- |
| `MINERU-OLD-HYBRID` | `aisumercamp_qwen3e06b_mineru` | 对照旧 MinerU 单层库 |
| `PDFLOADER-HYBRID` | `aisumercamp_qwen3e06b` | 对照 PdfLoader baseline |
| `HIER-RERANK` | 多级候选 top-30 -> rerank top-10 | 测试 rerank 是否继续提升 |

可选组只在对应索引已完成且只读校验通过时执行。

## 8. 固定检索参数

文档级粗筛：

```yaml
doc_stage:
  collection_name: aisumercamp_docs
  top_k: 10
```

Chunk 级候选：

```yaml
chunk_stage:
  collection_name: aisumercamp_hierarchical_20260517
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60
  final_top_k: 10
```

候选文档约束：

```yaml
candidate_filter:
  key: doc_hash
  mode: in_doc_stage_top_k
```

如果当前实现暂不支持 Chroma `$in` 过滤，可先执行全局 chunk Hybrid，再在内存中过滤 `doc_hash`。
报告中必须标明使用的是：

- `pre_filter`: 向量库查询前过滤。
- `post_filter`: 查询后内存过滤。

## 9. 指标体系

### 9.1 文档级指标

用于 `HIER-DOC`。

- `Doc Filename Recall@1`
- `Doc Filename Recall@3`
- `Doc Filename Recall@5`
- `Doc Filename Recall@10`
- `Doc MRR@10`
- `Doc nDCG@10`

定义：

- 如果 `aisumercamp_docs` top-k 任一 profile 的 source filename 等于样本 `filename`，
  则 `Doc Filename Recall@k = 1`。
- `Doc MRR@10` 使用正确 filename 首次出现的排名。
- `Doc nDCG@10` 将正确 filename 视作唯一相关文档。

### 9.2 Chunk 级指标

用于 `HIER-CHUNK`、`FLAT-HYBRID`、可选 `HIER-RERANK`。

- `Filename Recall@1`
- `Filename Recall@3`
- `Filename Recall@5`
- `Filename Recall@10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `Context Recall@10`

定义沿用既有 MinerU 和 rerank 评估方案：

- 如果 top-k 任一 chunk 的 `basename(source_path)` 等于样本 `filename`，
  则该样本 `Filename Recall@k = 1`。
- `Context Precision@10` 为 top-10 chunk 中来自正确 filename 的比例。
- 当前只有文件级标注时，`Context Recall@10` 等价于 `Filename Recall@10`。

### 9.3 多级检索诊断指标

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `doc_candidate_recall@10` | 文档级 top-10 是否包含正确 filename | 判断第一关理论上限 |
| `chunk_recall_given_doc_hit@10` | 文档级命中样本中，chunk top-10 是否命中 | 判断第二关质量 |
| `chunk_recall_given_doc_miss@10` | 文档级未命中样本中，fallback 后 chunk 是否命中 | 判断回退价值 |
| `doc_to_chunk_drop_count` | 文档级命中但 chunk 级未命中的样本数 | 量化第二关损失 |
| `flat_rescued_count` | 多级未命中但 flat hybrid 命中的样本数 | 判断多级过滤伤害 |
| `hier_rescued_count` | flat hybrid 未命中但多级命中的样本数 | 判断多级收益 |
| `fallback_count` | 文档级候选为空或未达阈值触发全局检索次数 | 判断粗筛稳定性 |

### 9.4 生成指标

用于 `HIER-GEN`。

- `Answer Correctness`
- `Faithfulness`
- `Answer Relevancy`
- `Citation Correctness`
- `Answer Format Valid`

生成提示词沿用 MinerU 评估方案，只允许基于检索上下文回答；上下文不足时回答：

```text
根据已检索到的材料无法确定
```

## 10. Bad Case 归因

每条失败样本输出到 `badcases.jsonl`。

多级检索专用错误类型：

| 标签 | 条件 | 说明 |
| --- | --- | --- |
| `doc_stage_miss` | `HIER-DOC` top-10 未命中正确 filename | 文档级画像没有找对报告 |
| `doc_stage_ranking_error` | 正确 filename 在文档级 top-10 之外但 top-30 之内 | 文档级排序不够好 |
| `doc_profile_weak` | 文档画像字段为空或 `未明确` 过多 | 画像质量不足 |
| `doc_chunk_alignment_error` | 文档级命中，但候选 doc_hash 无法映射 chunk | 两级索引关联异常 |
| `chunk_stage_miss` | 文档级命中，但 chunk top-10 未命中 | 第二级检索失败 |
| `filter_damage` | flat hybrid 命中，多级过滤后未命中 | 文档过滤造成退化 |
| `same_company_confusion` | top sources 与 gold filename 属于同公司不同报告 | 同公司多报告混淆 |
| `same_topic_confusion` | top sources 主题相似但公司或报告不对 | 主题相似误召回 |
| `page_mismatch` | 文件命中但页码或附近页面不对 | 页级定位不准 |
| `generation_hallucination` | 检索不足时生成仍编造 | 生成阶段问题 |
| `answer_format_error` | 生成输出不是合法 JSON 或字段缺失 | 输出格式问题 |

Bad case 字段：

- `experiment`
- `sample_id`
- `filename`
- `page`
- `question`
- `gold_answer`
- `doc_candidates_top10`
- `doc_candidate_scores_top10`
- `chunk_sources_top10`
- `chunk_ids_top10`
- `chunk_scores_top10`
- `flat_sources_top10`
- `doc_hit_rank`
- `chunk_hit_rank`
- `flat_hit_rank`
- `generated_answer`
- `judge_scores`
- `error_type`
- `diagnosis`

## 11. 输出目录设计

所有产物写入：

```text
results/aisumercamp_hierarchical_20260517_eval/
```

建议目录结构：

```text
results/aisumercamp_hierarchical_20260517_eval/
├── report.md
├── index_validation.json
├── train_manifest.json
├── doc_retrieval_metrics.csv
├── chunk_retrieval_metrics.csv
├── hierarchical_diagnostics.csv
├── generation_metrics.csv
├── latency_metrics.csv
├── predictions.jsonl
├── badcases.jsonl
├── configs/
│   ├── aisumercamp_qwen3e06b_mineru.yaml
│   └── hierarchical_eval.yaml
└── process_check.txt
```

### 11.1 `predictions.jsonl`

每行对应一个样本、一个实验组：

```json
{
  "experiment": "HIER-CHUNK",
  "sample_id": "train-0001",
  "filename": "广联达-公司动态报告触底反转向AI而生-25060315页.pdf",
  "page": "4",
  "question": "广联达造价业务云转型进展如何？",
  "doc_candidates_top10": [
    "广联达-公司动态报告触底反转向AI而生-25060315页.pdf"
  ],
  "doc_candidate_ids_top10": [
    "doc_xxx"
  ],
  "doc_hit_rank": 1,
  "chunk_sources_top10": [
    "广联达-公司动态报告触底反转向AI而生-25060315页.pdf"
  ],
  "chunk_ids_top10": [
    "chunk_xxx"
  ],
  "chunk_hit_rank": 1,
  "fallback_global_chunk_search": false,
  "latency_ms": {
    "doc_stage": 50.0,
    "chunk_stage": 900.0,
    "total": 950.0
  }
}
```

### 11.2 `doc_retrieval_metrics.csv`

字段：

```text
experiment,sample_count,doc_recall@1,doc_recall@3,doc_recall@5,
doc_recall@10,doc_mrr@10,doc_ndcg@10,avg_doc_stage_latency_ms
```

### 11.3 `chunk_retrieval_metrics.csv`

字段：

```text
experiment,sample_count,filename_recall@1,filename_recall@3,filename_recall@5,
filename_recall@10,mrr@10,ndcg@10,context_precision@10,context_recall@10,
avg_chunk_stage_latency_ms,avg_total_latency_ms
```

### 11.4 `hierarchical_diagnostics.csv`

字段：

```text
sample_id,filename,doc_hit_rank,chunk_hit_rank,flat_hit_rank,
doc_stage_hit,chunk_stage_hit,flat_hit,doc_to_chunk_drop,
filter_damage,hier_rescued,fallback_used,error_type
```

## 12. 建议执行顺序

### Step 1. 确认 ingestion 完成

```bash
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd \
  | grep -E 'scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner' \
  | grep -v grep
```

如果仍有 ingestion，停止正式评估。

### Step 2. 只读索引校验

建议新增或复用评估脚本的 validation 阶段，生成：

```text
results/aisumercamp_hierarchical_20260517_eval/index_validation.json
```

校验内容必须覆盖：

- MinerU cache。
- `aisumercamp_docs`。
- `aisumercamp_hierarchical_20260517`。
- BM25。
- train filename 覆盖。
- 文档级 profile metadata。
- 文档级 `doc_hash` 与 chunk 级 `doc_hash` 对齐。

### Step 3. 跑文档级召回

建议命令形式：

```bash
uv run python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --doc-collection aisumercamp_docs \
  --chunk-collection aisumercamp_hierarchical_20260517 \
  --mode doc-only \
  --output-dir results/aisumercamp_hierarchical_20260517_eval
```

该步骤只生成 `HIER-DOC` 指标。

### Step 4. 跑多级 chunk 检索

```bash
uv run python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --doc-collection aisumercamp_docs \
  --chunk-collection aisumercamp_hierarchical_20260517 \
  --bm25-path data/db/bm25/aisumercamp_hierarchical_20260517/aisumercamp_hierarchical_20260517_bm25.json \
  --mode hierarchical-hybrid \
  --doc-top-k 10 \
  --dense-top-k 50 \
  --sparse-top-k 50 \
  --fusion-top-k 30 \
  --final-top-k 10 \
  --output-dir results/aisumercamp_hierarchical_20260517_eval
```

该步骤生成 `HIER-CHUNK` 指标。

### Step 5. 跑 flat hybrid 对照

```bash
uv run python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --chunk-collection aisumercamp_hierarchical_20260517 \
  --bm25-path data/db/bm25/aisumercamp_hierarchical_20260517/aisumercamp_hierarchical_20260517_bm25.json \
  --mode flat-hybrid \
  --dense-top-k 50 \
  --sparse-top-k 50 \
  --fusion-top-k 30 \
  --final-top-k 10 \
  --output-dir results/aisumercamp_hierarchical_20260517_eval
```

该步骤生成 `FLAT-HYBRID` 对照。

### Step 6. 可选生成评估

生成评估只在 `HIER-CHUNK` 的检索指标达标后执行。

```bash
set -a
source .env
set +a

uv run python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_mineru.yaml \
  --train-path AISumerCamp_multiModal_RAG/datas/train.json \
  --doc-collection aisumercamp_docs \
  --chunk-collection aisumercamp_hierarchical_20260517 \
  --bm25-path data/db/bm25/aisumercamp_hierarchical_20260517/aisumercamp_hierarchical_20260517_bm25.json \
  --mode hierarchical-generate \
  --doc-top-k 10 \
  --final-top-k 10 \
  --generate \
  --judge \
  --output-dir results/aisumercamp_hierarchical_20260517_eval
```

如果 `.env` 中 Qwen API 不可用：

- 保留 retrieval 指标。
- `generation_metrics.csv` 标记 `generation_failed`。
- 不重跑 ingestion，不修改索引。

## 13. 报告结构

最终报告写入：

```text
results/aisumercamp_hierarchical_20260517_eval/report.md
```

必须包含以下章节。

### 13.1 Executive Summary

总结：

- ingestion 是否已完成。
- 文档级 collection 和 chunk collection 是否校验通过。
- `HIER-DOC` 文档级召回表现。
- `HIER-CHUNK` 相对 `FLAT-HYBRID` 的提升或退化。
- 多级检索主要失败原因。
- 是否建议把多级检索作为 AISumerCamp 默认查询链路。

### 13.2 Experiment Setup

表格列出：

- dataset
- sample count
- evaluation date
- config path
- Chroma persist directory
- doc collection
- chunk collection
- BM25 path
- doc top-k
- chunk top-k
- output directory

### 13.3 Read-only Index Validation

展示：

- MinerU cache count。
- `aisumercamp_docs` count。
- `aisumercamp_hierarchical_20260517` count。
- BM25 num_docs。
- train filename 覆盖。
- profile metadata 完整性。
- doc/chunk `doc_hash` 对齐情况。

必须明确写出：

```text
本轮没有执行 ingest、preparse、force rebuild、delete 或覆盖操作。
```

### 13.4 Document-stage Retrieval

展示 `HIER-DOC`：

- `Doc Recall@1/3/5/10`
- `Doc MRR@10`
- `Doc nDCG@10`
- 高频未召回 filename。
- 文档画像为空或 `未明确` 字段较多的样本。

### 13.5 Chunk-stage Retrieval

比较：

- `HIER-CHUNK`
- `FLAT-HYBRID`
- 可选 `MINERU-OLD-HYBRID`

至少展示：

- `Filename Recall@1/3/5/10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- 平均延迟。

### 13.6 Hierarchical Diagnostics

重点回答：

1. 正确报告是否进入文档级候选。
2. 进入文档级候选后，chunk 阶段是否保住命中。
3. 多级检索相比 flat hybrid 救回了多少样本。
4. 多级检索相比 flat hybrid 伤害了多少样本。
5. 失败主要是 `doc_stage_miss` 还是 `chunk_stage_miss`。

建议表格：

| Case group | Doc stage | Hier chunk | Flat hybrid | Count | Interpretation |
| --- | --- | --- | --- | ---: | --- |
| stable_hit | hit | hit | hit | N | 两种方案都稳定 |
| hier_rescued | hit | hit | miss | N | 多级检索有效 |
| filter_damage | hit | miss | hit | N | 文档过滤伤害 |
| doc_miss | miss | miss | hit/miss | N | 文档画像粗筛失败 |
| chunk_drop | hit | miss | miss | N | 第二级检索失败 |

### 13.7 Generation Evaluation

如果执行 `HIER-GEN`，展示：

- correctness
- faithfulness
- relevancy
- citation correctness
- format valid rate

如果未执行，报告中说明：

```text
本轮仅完成 retrieval evaluation，generation evaluation 未执行。
```

### 13.8 Recommendations

必须给出下一步建议：

1. 是否保留 `aisumercamp_docs` 文档级粗筛。
2. 文档级 top-k 建议取值。
3. chunk 阶段使用 pre-filter 还是 post-filter。
4. 是否需要 rerank。
5. 是否需要增强文档画像字段，例如公司名、股票代码、报告类型、机构名。
6. 是否进入下一轮生成评估。

## 14. 验收标准

本实验完成后应满足：

1. `results/aisumercamp_hierarchical_20260517_eval/report.md` 存在。
2. `index_validation.json` 记录文档级、chunk 级、BM25 和 MinerU cache 校验结果。
3. `doc_retrieval_metrics.csv` 至少包含 `HIER-DOC`。
4. `chunk_retrieval_metrics.csv` 至少包含 `HIER-CHUNK` 和 `FLAT-HYBRID`。
5. `hierarchical_diagnostics.csv` 能区分 `doc_stage_miss`、`chunk_stage_miss` 和 `filter_damage`。
6. `predictions.jsonl` 能追溯每条样本的文档候选、chunk 候选、命中排名和延迟。
7. `badcases.jsonl` 包含多级检索错误归因。
8. 报告明确比较多级检索和单层 flat hybrid。
9. Git diff 中不得出现对 `data/db/`、`data/mineru/`、`data/images/`、`results/` 的意外修改。

## 15. 推荐结论规则

| 条件 | 结论 |
| --- | --- |
| `Doc Recall@10 < 0.75` | 文档级画像粗筛不足，先增强 profile 字段或提高 doc top-k |
| `Doc Recall@10 高但 HIER-CHUNK Recall@10 低` | 第二级 chunk 检索或 doc_hash 过滤存在问题 |
| `HIER-CHUNK Recall@10` 比 `FLAT-HYBRID` 高 3% 以上 | 多级检索有明确收益 |
| `HIER-CHUNK Recall@10` 与 `FLAT-HYBRID` 接近，但 Context Precision 更高 | 多级检索可提升上下文纯度 |
| `filter_damage` 明显 | 降低过滤强度、提高 doc top-k 或启用 fallback |
| `same_company_confusion` 仍高 | 文档画像需要加入公司名、报告日期、报告类型或 rerank |
| `chunk_stage_miss` 仍高 | 调整 chunk 检索参数、BM25 分词或 semantic chunking |
| `Faithfulness >= 4` 且 `Correctness >= 4` 占比高 | 可以进入多级检索 + 生成主链路 |

