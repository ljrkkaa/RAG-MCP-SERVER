# AISumerCamp 三库只读评测计划

## 1. 实验目标

本计划在不修改任何已有数据库和索引的前提下，先评测以下 3 个已入库 collection：

| Collection | Chroma vectors | Indexed PDFs | BM25 | 当前判断 |
| --- | ---: | ---: | --- | --- |
| `aisumercamp_e5large_hybrid_main` | 6265 | 132/132 | 有 | 基本跑完 |
| `aisumercamp_e5large_semantic_1000_b32` | 5810 | 132/132 | 有 | 数据入库了，但 history 有 1 条 failed |
| `aisumercamp_qwen3e06b_recursive_512` | 6163 | 131/132 | 有 | 少 1 个源 PDF |

核心问题：

1. 三个 collection 在同一份 `AISumerCamp_multiModal_RAG/datas/train.json` 上的 Hybrid 检索指标谁更好。
2. `aisumercamp_e5large_semantic_1000_b32` 虽然 ingestion history 有失败记录，但 Chroma 已覆盖 132/132 源 PDF，是否能正常完成检索评测。
3. `aisumercamp_qwen3e06b_recursive_512` 缺 1 个源 PDF，是否影响 train 集命中、badcase 分布和整体指标。
4. 如果 Hybrid 检索差异明显，再用同一套 rerank 候选池评估 MiniLM、BGE v2-m3、Qwen3-Reranker-0.6B 是否改善排序。

本轮只做 retrieval + rerank 评估，不运行答案生成和 LLM-as-judge。原因是当前问题是“已入库数据是否可用、三个索引谁更适合继续实验”，应先确认检索层质量。

## 2. 强制约束

本实验是严格只读评估。执行阶段只允许读取已有 Chroma / BM25 / MinerU cache，并把评测结果写到新的 `results/` 子目录。

### 2.1 禁止操作

- 禁止运行 `scripts/run_aisumercamp_experiment_ingestions.sh`。
- 禁止运行 `scripts/ingest.py`。
- 禁止运行 `scripts/preparse_mineru.py` 或任何 MinerU CLI。
- 禁止使用 `--force` 重建 collection。
- 禁止删除、覆盖或移动以下目录：
  - `data/db/chroma/aisumercamp_e5large_hybrid_main`
  - `data/db/chroma/aisumercamp_e5large_semantic_1000_b32`
  - `data/db/chroma/aisumercamp_qwen3e06b_recursive_512`
  - `data/db/bm25/aisumercamp_e5large_hybrid_main`
  - `data/db/bm25/aisumercamp_e5large_semantic_1000_b32`
  - `data/db/bm25/aisumercamp_qwen3e06b_recursive_512`
  - `data/mineru/aisumercamp_qwen3e06b_mineru`
  - `data/images`
- 禁止在评估脚本中调用 `IngestionPipeline`。
- 禁止为了提高指标修改 Chroma / BM25 / MinerU cache / image index。

### 2.2 允许操作

- 读取上述 3 个 Chroma / BM25 索引。
- 读取 `data/mineru/aisumercamp_qwen3e06b_mineru` 做 cache 覆盖诊断。
- 读取 `AISumerCamp_multiModal_RAG/datas/train.json`。
- 将 Chroma / BM25 复制到 `/tmp/aisumercamp_three_collection_eval_snapshot.<timestamp>/` 后从快照读取。
- 写入新的结果目录：

```text
results/aisumercamp_three_collection_eval/
```

正式评估建议从 `/tmp` 快照读取，避免 Chroma client 对原始 persist directory 产生锁文件、临时文件或其他副作用。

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

主指标使用文件级标注，因为不同 chunking 配置下 chunk 粒度和页码 metadata 不保证稳定可比。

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

## 4. 待评测 collection

| 实验组 | Collection | Config | BM25 文件 | Loader | Embedding |
| --- | --- | --- | --- | --- | --- |
| `E5H-H0` | `aisumercamp_e5large_hybrid_main` | `config/experiments/aisumercamp_e5large_hybrid_main.yaml` | `data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json` | `mineru_cached` | E5-large |
| `E5S-H0` | `aisumercamp_e5large_semantic_1000_b32` | `config/experiments/aisumercamp_e5large_semantic_1000_b32.yaml` | `data/db/bm25/aisumercamp_e5large_semantic_1000_b32/aisumercamp_e5large_semantic_1000_b32_bm25.json` | `mineru_cached` | E5-large |
| `Q06R-H0` | `aisumercamp_qwen3e06b_recursive_512` | `config/experiments/aisumercamp_qwen3e06b_recursive_512.yaml` | `data/db/bm25/aisumercamp_qwen3e06b_recursive_512/aisumercamp_qwen3e06b_recursive_512_bm25.json` | `mineru_cached` | Qwen3-Embedding-0.6B |

已知覆盖差异：

```text
aisumercamp_qwen3e06b_recursive_512 缺失源 PDF:
data/mineru/aisumercamp_qwen3e06b_mineru/广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页/hybrid_auto/广联达-公司深度报告数字建筑全生命周期解决方案领军者-24041638页_origin.pdf
```

## 5. 索引前置检查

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
| train PDF 覆盖完整 | 记录并分组报告 | `coverage_warning` |

`aisumercamp_qwen3e06b_recursive_512` 允许出现 `coverage_warning`，但报告必须列出受影响的 train 样本数。如果缺失 PDF 不在 train 标注中，可以继续参与主表对比；如果在 train 标注中，必须同时报告“全量 118 条”和“排除缺失源 PDF 后”的敏感性指标。

## 6. 实验设计

### 6.1 固定检索参数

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

- 三个 collection 使用同一套 Hybrid RRF 参数，控制变量只保留 embedding / chunking / collection 差异。
- 必须保存 Hybrid RRF top-30 候选，便于后续区分 `candidate_miss` 与排序错误。
- 主报告优先比较 no-rerank Hybrid top-10；rerank 作为第二阶段。

### 6.2 第一阶段：Hybrid no-rerank

| 实验组 | Collection | Retrieval | 输出 top-k | 目的 |
| --- | --- | --- | ---: | --- |
| `E5H-H0` | `aisumercamp_e5large_hybrid_main` | Hybrid RRF top-30 | 10 | E5-large hybrid main 当前可用性 |
| `E5S-H0` | `aisumercamp_e5large_semantic_1000_b32` | Hybrid RRF top-30 | 10 | semantic 1000/b32 与 hybrid main 对比 |
| `Q06R-H0` | `aisumercamp_qwen3e06b_recursive_512` | Hybrid RRF top-30 | 10 | qwen3 0.6B recursive 512 对比 |

### 6.3 第二阶段：Rerank

如果第一阶段三个 collection 都能完成 Hybrid no-rerank，则对每个 collection 继续评估同一组 rerank 模型：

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
| `aisumercamp_e5large_hybrid_main` | `E5H-R0` | `E5H-R1` | `E5H-R2` |
| `aisumercamp_e5large_semantic_1000_b32` | `E5S-R0` | `E5S-R1` | `E5S-R2` |
| `aisumercamp_qwen3e06b_recursive_512` | `Q06R-R0` | `Q06R-R1` | `Q06R-R2` |

## 7. 指标体系

### 7.1 主指标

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

### 7.2 诊断指标

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `candidate_recall@30` | RRF top-30 是否包含正确 filename | 判断是否候选池漏召回 |
| `oracle_lift_room@10` | top-30 有正确文件但 top-10 没命中的比例 | 判断 rerank 理论提升空间 |
| `rescued@10` | no-rerank 未命中但 rerank 命中 | 衡量 rerank 修复能力 |
| `damaged@10` | no-rerank 命中但 rerank 后未命中 | 衡量 rerank 退化 |
| `coverage_warning_count` | 标注源 PDF 未被 collection 覆盖的样本数 | 判断索引缺失影响 |

## 8. 输出目录

总目录：

```text
results/aisumercamp_three_collection_eval/
```

每个 collection 一个子目录：

```text
results/aisumercamp_three_collection_eval/e5large_hybrid_main/
results/aisumercamp_three_collection_eval/e5large_semantic_1000_b32/
results/aisumercamp_three_collection_eval/qwen3e06b_recursive_512/
```

每个子目录至少包含：

| 文件 | 内容 |
| --- | --- |
| `snapshots_manifest.json` | 原始索引路径、快照路径、创建时间 |
| `index_validation.json` | Chroma / BM25 / coverage 只读校验 |
| `train_manifest.json` | train 样本覆盖情况 |
| `retrieval_metrics.csv` | no-rerank Hybrid 指标 |
| `rerank_metrics.csv` | rerank 指标，如果第二阶段执行 |
| `latency_metrics.csv` | 每个样本耗时 |
| `predictions.jsonl` | 每个样本 top-k 预测 |
| `badcases.jsonl` | top-10 未命中样本 |
| `rescued_cases.jsonl` | rerank 修复样本 |
| `damaged_cases.jsonl` | rerank 退化样本 |
| `report.md` | 单 collection 报告 |

总目录额外输出：

```text
results/aisumercamp_three_collection_eval/summary_metrics.csv
results/aisumercamp_three_collection_eval/summary_report.md
```

## 9. 建议执行命令

### 9.1 只读进程检查

确认没有 ingestion 正在跑：

```bash
ps -eo pid,ppid,etime,cmd | rg 'run_aisumercamp_experiment_ingestions|scripts/ingest.py'
```

期望：没有真实 ingestion 进程。

### 9.2 第一阶段：Hybrid no-rerank

优先使用现有 `scripts/run_aisumercamp_qwen3e06b_eval.py` 的 retrieval-only 模式，并给每个 collection 指定独立 output dir。执行前需要确认脚本不会写原始 Chroma 目录；若不能确认，则先创建 `/tmp` 快照和临时 config，把 `vector_store.persist_directory` 指向快照。

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_e5large_hybrid_main.yaml \
  --collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --output-dir results/aisumercamp_three_collection_eval/e5large_hybrid_main
```

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_e5large_semantic_1000_b32.yaml \
  --collection aisumercamp_e5large_semantic_1000_b32 \
  --bm25-path data/db/bm25/aisumercamp_e5large_semantic_1000_b32/aisumercamp_e5large_semantic_1000_b32_bm25.json \
  --output-dir results/aisumercamp_three_collection_eval/e5large_semantic_1000_b32
```

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_recursive_512.yaml \
  --collection aisumercamp_qwen3e06b_recursive_512 \
  --bm25-path data/db/bm25/aisumercamp_qwen3e06b_recursive_512/aisumercamp_qwen3e06b_recursive_512_bm25.json \
  --output-dir results/aisumercamp_three_collection_eval/qwen3e06b_recursive_512
```

注意：不要加 `--generate` 或 `--judge`。

### 9.3 第二阶段：Rerank

如果要直接复用已有只读快照逻辑，可使用 `scripts/run_aisumercamp_e5large_rerank_eval.py`，但必须显式传入 collection/config/BM25/output-dir，避免默认跑旧的 `aisumercamp_e5large_r512_b16_mineru`。

```bash
CUDA_VISIBLE_DEVICES=0,1,3 .venv/bin/python scripts/run_aisumercamp_e5large_rerank_eval.py \
  --config config/experiments/aisumercamp_e5large_hybrid_main.yaml \
  --collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --output-dir results/aisumercamp_three_collection_eval/e5large_hybrid_main_rerank \
  --snapshot-root /tmp/aisumercamp_three_collection_eval_snapshot
```

```bash
CUDA_VISIBLE_DEVICES=0,1,3 .venv/bin/python scripts/run_aisumercamp_e5large_rerank_eval.py \
  --config config/experiments/aisumercamp_e5large_semantic_1000_b32.yaml \
  --collection aisumercamp_e5large_semantic_1000_b32 \
  --bm25-path data/db/bm25/aisumercamp_e5large_semantic_1000_b32/aisumercamp_e5large_semantic_1000_b32_bm25.json \
  --output-dir results/aisumercamp_three_collection_eval/e5large_semantic_1000_b32_rerank \
  --snapshot-root /tmp/aisumercamp_three_collection_eval_snapshot
```

```bash
CUDA_VISIBLE_DEVICES=0,1,3 .venv/bin/python scripts/run_aisumercamp_e5large_rerank_eval.py \
  --config config/experiments/aisumercamp_qwen3e06b_recursive_512.yaml \
  --collection aisumercamp_qwen3e06b_recursive_512 \
  --bm25-path data/db/bm25/aisumercamp_qwen3e06b_recursive_512/aisumercamp_qwen3e06b_recursive_512_bm25.json \
  --output-dir results/aisumercamp_three_collection_eval/qwen3e06b_recursive_512_rerank \
  --snapshot-root /tmp/aisumercamp_three_collection_eval_snapshot
```

## 10. 判定标准

### 10.1 可用性判定

| 状态 | 条件 |
| --- | --- |
| `valid_for_eval` | Chroma、BM25、train manifest、Hybrid 检索全部完成 |
| `valid_with_coverage_warning` | 评测完成，但 indexed PDF 或 train source 覆盖不完整 |
| `invalid_index` | Chroma collection 不存在或 count 为 0 |
| `invalid_sparse_index` | BM25 文件缺失或无法加载 |
| `invalid_sparse_join` | BM25 chunk id 无法回查 Chroma |
| `failed_eval` | 评估脚本异常退出 |

### 10.2 主结论判定

优先选择满足以下条件的 collection 进入后续生成评估：

1. `Filename Recall@10` 最高。
2. `MRR@10` 不低于最高组 0.03 以上。
3. `Context Precision@10` 不低于最高组 0.03 以上。
4. 无 train source coverage 缺失；如有缺失，缺失样本不影响主指标排序。
5. Rerank 后 `damaged@10` 不超过 `rescued@10`，且 `MRR@10` 有正收益。

如果三者指标接近，优先选择覆盖完整、history 风险更低、后续复现实验成本更低的 collection。

## 11. 风险与处理

| 风险 | 现象 | 处理 |
| --- | --- | --- |
| Chroma client 对原目录写锁 | 原始 `data/db/chroma/...` mtime 变化 | 改为 `/tmp` 快照评测 |
| semantic collection history 有 failed | report 中出现 coverage 或 sample miss | 以实际 Chroma 覆盖和 train miss 为准，不自动修复 |
| recursive collection 缺 1 个 PDF | 部分 train 样本 source 未索引 | 同时报告全量指标和排除缺失样本后的敏感性指标 |
| rerank 模型加载失败 | `model_validation.json` 状态为 failed | 不中断其他模型，失败组标记 `model_unavailable` |
| Qwen3 reranker 不兼容 CrossEncoder | predict 抛异常 | 使用已有专用 adapter 或跳过该模型，不改索引 |

## 12. 最终报告结构

`summary_report.md` 按以下结构输出：

1. 执行摘要：三库是否可评测、最佳 collection、是否建议继续生成评估。
2. 只读合规记录：确认未运行 ingestion、原始 DB 未修改、结果目录路径。
3. 索引校验表：Chroma count、BM25 num_docs、indexed PDFs、coverage warning。
4. Hybrid no-rerank 指标表：三库横向比较。
5. Rerank 指标表：每库三模型横向比较。
6. Badcase 分类：candidate miss、ranking error、same-company confusion、coverage miss。
7. 结论与下一步：推荐继续评测的 collection 和是否需要补跑缺失数据。
