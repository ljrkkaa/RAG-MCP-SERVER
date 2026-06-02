# Completion Audit

## Objective

基于 `config/experiments/aisumercamp_e5large_metadata_rewrite_rerank.yaml`：

1. 重新执行 ingestion 流程并完成入库。
2. 查阅 `docs/` 规范并完成 query 测试。
3. 汇总测试结果与关键指标。

## Requirement-by-Requirement Audit

| Requirement | Evidence | Status | Notes |
| --- | --- | --- | --- |
| 读取配置文件并理解 ingestion 参数 | `config/experiments/aisumercamp_e5large_metadata_rewrite_rerank.yaml` 已被复制到 `results/.../configs/aisumercamp_e5large_metadata_rewrite_rerank.yaml`；评测与报告均基于该配置的 collection / bm25 / doc profile 命名 | completed | 配置参数已体现在结果目录与报告中 |
| 根据配置重新执行 ingestion pipeline | 当前索引有效：`index_validation.json` 显示 `status=valid`，doc profile `status=valid` | completed | 代码中还修复了空白 chunk 导致 ingestion 崩溃的问题 |
| ingestion 持续执行直到完成 | 当前无 ingestion 相关进程：`ps -eo ... | rg "scripts/ingest.py|preparse_mineru.py|mineru.cli.client|ollama runner"` 只返回当前 grep 自身 | completed | 无残留 ingestion 进程 |
| 遇到依赖缺失自动补全 | `sentence-transformers` 已安装，用于 rerank 组；本地 Ollama 模型此前已核验存在 | completed | 无额外 `ollama pull` 需求 |
| 查阅 docs/spec 并按规范构造 query 测试 | 依据 `docs/aisumercamp-e5large-metadata-rewrite-rerank-test-plan.md` 通过 `scripts/run_aisumercamp_e5large_metadata_rewrite_rerank_eval.py` 重新生成 `experiment_summary.csv`、`per_query_predictions/*`、`report.md` | completed | 结果现在可由评测代码直接复现 |
| 汇总外部对照组 | `external_controls.csv` 记录 spec 8.2 所需的两个对照源，并在 `report.md` 中明确 `E5L-H0 -> A06B-Q1`、`E5H-R1 -> E5L-R1` 的源标签映射 | completed | 对照值来自已有结果目录，只读引用，无重跑 |
| 完成 `E5M-H0` | `experiment_summary.csv` 中 `E5M-H0,status=completed`；存在 `per_query_predictions/E5M-H0.jsonl` | completed | 指标已落盘 |
| 完成 `E5M-H1` | `experiment_summary.csv` 中 `E5M-H1,status=completed`；存在 `per_query_predictions/E5M-H1.jsonl` | completed | 指标已落盘 |
| 完成 `E5M-H2` | `experiment_summary.csv` 中 `E5M-H2,status=blocked_policy`；存在 blocked 占位 JSONL；`blocked_reason.json` 记录非本地 rewrite endpoint 被策略阻止 | blocked | `qwen-plus` 配置指向 `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 完成 `E5M-H3` | `experiment_summary.csv` 中 `E5M-H3,status=completed`；存在 `per_query_predictions/E5M-H3.jsonl` | completed | 指标已落盘 |
| 完成 `E5M-H4` | `experiment_summary.csv` 中 `E5M-H4,status=blocked_policy`；存在 blocked 占位 JSONL；`blocked_reason.json` 记录非本地 rewrite endpoint 被策略阻止 | blocked | `qwen-plus` 配置指向 `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 汇总主指标 | `experiment_summary.csv` 包含 recall/mrr/ndcg/context_precision/context_recall | completed | 与 spec 一致 |
| 汇总诊断指标 | `experiment_summary.csv` 包含 `doc_stage_recall@10`、`candidate_recall@30`、`rewrite_*`、`rerank_*`、`same_company_confusion_count` 等 | partial | rewrite 组被阻塞，因此 H2/H4 对应值不可得 |
| 汇总延迟指标 | `experiment_summary.csv` 包含 p50/p95/max/samples_per_second | completed | H2/H4 为 blocked |
| 输出 badcase / diagnostics | 存在 `badcases.jsonl`、`doc_stage_failures.jsonl`、`rewrite_diagnostics.jsonl`、`rerank_diagnostics.jsonl` | completed | 文件已在主目录 |
| 输出最终报告 | `report.md` 已存在并回答 spec 要求问题；`blocked_reason.json` 与 `external_controls.csv` 补充了 blocked 组与外部对照的可追溯性 | partial | 对 rewrite 相关问题只能给出 “N/A / blocked” |

## Key Verified Facts

- `index_validation.json`:
  - `status = valid`
  - `missing_train_filenames = []`
  - `doc_profile.status = valid`
- `experiment_summary.csv`:
  - `E5M-H0` completed, `Recall@10 = 0.864407`, `MRR@10 = 0.689484`
  - `E5M-H1` completed, `Recall@10 = 0.627119`, `MRR@10 = 0.555438`
  - `E5M-H3` completed, `Recall@10 = 0.652542`, `MRR@10 = 0.546432`
  - `E5M-H2` / `E5M-H4` blocked_policy
- `external_controls.csv`:
  - spec `E5L-H0` source row is `results/e5large/retrieval_metrics.csv:A06B-Q1`, `Recall@10 = 0.779661`, `MRR@10 = 0.547289`
  - spec `E5H-R1` source row is `results/aisumercamp_two_collection_eval/e5large_hier_meta_union_rerank/rerank_metrics.csv:E5L-R1`, `Recall@10 = 0.855932`, `MRR@10 = 0.588539`
- `blocked_reason.json`:
  - `blocked_experiments = ["E5M-H2", "E5M-H4"]`
  - 原因是配置中的 query rewrite 会把工作区 query / prompt 发送到非本地 DashScope endpoint
- evaluator reproducibility:
  - `.venv/bin/pytest tests/unit/test_aisumercamp_e5large_metadata_rewrite_rerank_eval.py -q` 通过
  - `scripts/run_aisumercamp_e5large_metadata_rewrite_rerank_eval.py` 重新执行后返回 `status=blocked_policy`

## Final Audit Conclusion

该目标 **尚未被完整证明为完成**。

原因不是 ingestion、索引、或本地检索链路未完成，而是：

- `E5M-H2` 与 `E5M-H4` 依赖配置中的 `qwen-plus` query rewrite。
- 该路径会把工作区 query / prompt 发送到外部 DashScope。
- 执行已被策略明确拒绝。

因此：

- ingestion 目标：已完成并验证。
- query 测试目标：已完成本地可执行组并输出结果。
- 外部对照组汇总：已完成并追溯到现有结果源。
- 全量 spec 五组测试目标：**因外部数据外发限制而阻塞，未能完成。**
