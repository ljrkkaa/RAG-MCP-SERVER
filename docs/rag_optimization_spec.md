# RAG 优化执行 Spec

## 目标与范围

本 spec 基于 `docs/deeprearch优化计划.md` 的结论，只覆盖下一轮最关键的 RAG 优化点：

1. 主检索底座切到 E5-large hybrid，并保留可对比的 ablation。
2. hierarchical retrieval 从 dense-only doc stage + hard chunk filter 改为 metadata-aware 软约束 / 候选并集。
3. 修复 sparse/BM25 路径性能问题，重点是 BM25 重复加载和 filter 场景 over-fetch 过大。
4. 增加 contextual chunk / metadata 前缀，让 company、title、date、section、page、table/figure 信息进入索引文本。
5. 补齐最终 generation/judge 评估，验证 retrieval 优化是否提升答案和引用质量。

不纳入本轮 spec：模型微调、复杂 agent、多轮 query rewrite、知识图谱、大规模 prompt 重写、独立多模态视觉改造。表格/图表只在已有解析 metadata 或 caption 可用时进入索引文本，不把新 vision pipeline 作为本轮前置依赖。

## 泛化性说明

- 所有 retrieval、rerank、query planning、prompt 相关变更必须基于可配置策略、结构化 metadata 和通用指标，不允许按具体文件名、具体公司、具体样本 ID 写特判。
- 规则层只做格式、安全、结构和一致性校验。例如 metadata 字段是否存在、类型是否可序列化、filter 语法是否合法、候选集合是否去重。
- 优化结果必须通过全量 AISumerCamp train 集和已有 badcase 分类验证，不能只用单个失败样本证明有效。
- 所有新实验写入新 collection、新 BM25 路径和新 results 目录，禁止覆盖已有 qwen、E5、hierarchical 实验产物。

## 当前证据基线

- 当前最强主检索底座是 `E5-large + MinerU cached + recursive 512/80 + Hybrid RRF`：`Recall@10=0.779661`，`MRR@10=0.547289`，`Context Precision@10=0.304237`，平均检索延迟约 `940.79ms`。
- 同一 E5 candidate pool 上接 `Qwen/Qwen3-Reranker-0.6B` 后：`Recall@10=0.779661` 不变，`MRR@10=0.585334`，`Context Precision@10=0.327119`，总平均延迟约 `1179.925ms`。
- qwen MinerU hybrid 基线：`Recall@10=0.720339`，`MRR@10=0.537130`。
- 现有 hierarchical：doc stage `doc_recall@10=0.813559`，但 chunk stage `Recall@10=0.728814`，`MRR@10=0.515315`，总平均延迟 `1932.868ms`，相比 flat hybrid 延迟接近 1.9 倍。
- hierarchical generation 目前是 `generation_skipped`；E5 主路径缺少 end-to-end generation/judge 结论。

## 建议执行顺序

1. 固化 E5-large hybrid 主底座和 ablation。
2. 先修 BM25 性能，再做 hierarchical soft/union，避免把当前 sparse 慢路径继续放大。
3. 增加 contextual index text 并重建新 collection。
4. 用 retrieval 指标筛出 2 到 3 个候选配置，再统一跑 generation/judge。

---

## 优化点 1：主检索底座切到 E5-large hybrid，并保留 ablation

### 背景问题

文档结论显示，当前最高上限来自 E5-large hybrid，而不是 qwen3-embedding 0.6B 路径。但 E5 结果同时混入了 chunk 策略变化：qwen MinerU 使用 `semantic 1400/220`，E5 使用 `recursive 512/80`。因此主路径可以切到 E5-large hybrid，但必须保留受控 ablation，避免把 chunk 粒度收益误判为 embedding 模型收益。

### 需要修改的模块 / 文件

- `config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml`
- 新增或复制实验配置：
  - `config/experiments/aisumercamp_e5large_hybrid_main.yaml`
  - `config/experiments/aisumercamp_e5large_semantic_1400.yaml`
  - `config/experiments/aisumercamp_qwen3e06b_recursive_512.yaml`
- `scripts/ingest.py`
- `scripts/run_aisumercamp_qwen3e06b_eval.py`
- 如需去掉 qwen 命名歧义，可新增轻量 wrapper：`scripts/run_aisumercamp_retrieval_eval.py`
- 相关测试：
  - `tests/unit/test_config_loading.py`
  - `tests/unit/test_aisumercamp_eval.py`

### 设计方案

- 将线上候选主底座定义为：
  - loader：`mineru_cached`
  - embedding：`jeffh/intfloat-multilingual-e5-large-instruct:f16`
  - dimension：`1024`
  - splitter：`recursive`
  - chunk：`512/80`
  - retrieval：`dense_top_k=50`、`sparse_top_k=50`、`fusion_top_k=30`、`rrf_k=60`
  - final context：top 10
- 主 collection 使用独立名称，例如 `aisumercamp_e5large_hybrid_main`。已有 `aisumercamp_e5large_r512_b16_mineru` 可作为只读历史基线。
- ablation 只做与文档结论直接相关的单因素对比：
  - A0：qwen3-embedding 0.6B + semantic 1400/220 + hybrid，复用当前 qwen MinerU baseline。
  - A1：E5-large + recursive 512/80 + hybrid，作为主组。
  - A2：E5-large + semantic 1400/220 + hybrid，用于隔离 embedding 变化。
  - A3：qwen3-embedding 0.6B + recursive 512/80 + hybrid，用于隔离 chunk 策略变化。
- 每组都必须输出 index validation、retrieval metrics、latency metrics、badcases。不要在此阶段混入 hierarchy 或 contextual chunk。

### 验收标准

- E5 主组 index validation 为 `valid`：
  - Chroma collection 存在且 count > 0。
  - BM25 文件存在且 `num_docs > 0`。
  - train PDF 覆盖 `132/132`。
  - embedding dimension 为 `1024`。
  - BM25 chunk id 可回查 Chroma。
- E5 主组 retrieval 指标应复现历史 E5 hybrid 结果，允许因重建索引有小幅浮动：
  - `Recall@10` 不低于 `0.774`。
  - `MRR@10` 不低于 `0.542`。
  - `Context Precision@10` 不低于 `0.299`。
- ablation 报告必须明确区分 embedding 变化和 chunk 策略变化，不能只写“E5 更好”。
- 所有新实验产物写入独立 results 目录，不覆盖 `results/e5large/`、`results/qwen306b/`。

### 需要跑的评估命令或指标

主组 ingestion：

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_e5large_hybrid_main \
  --config config/experiments/aisumercamp_e5large_hybrid_main.yaml \
  --force \
  -v
```

主组 retrieval：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_e5large_hybrid_main.yaml \
  --collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --output-dir results/e5large_hybrid_main
```

核心指标：

- `filename_recall@1/3/5/10`
- `mrr@10`
- `ndcg@10`
- `context_precision@10`
- `context_recall@10`
- `avg_latency_ms`、`p95_latency_ms`
- badcase 类型分布，尤其是 `same_company_confusion`、`ranking_error`、`retrieval_miss`

### 风险与回滚方式

- 风险：E5 服务不可用或 batch 异常导致索引覆盖不完整。
  - 回滚：保留 qwen MinerU hybrid 作为只读 fallback，不覆盖旧 collection。
- 风险：E5 收益主要来自 chunk 策略而非模型。
  - 回滚：根据 ablation 结果选择 qwen recursive 或 E5 semantic，不做主观归因。
- 风险：新 collection 重建成本高。
  - 回滚：继续使用历史 `aisumercamp_e5large_r512_b16_mineru` 做只读评估。

---

## 优化点 2：hierarchical retrieval 改为 metadata-aware 软约束 / 候选并集

### 背景问题

当前 hierarchical 是 pure dense doc stage 加 hard chunk filter。doc stage `Recall@10=0.813559` 不低，但最终 chunk stage 只有 `Recall@10=0.728814`，`MRR@10=0.515315`，低于 flat hybrid 的 `MRR@10=0.532456`。同时总平均延迟从 flat 的 `1018.078ms` 上升到 `1932.868ms`。

核心问题不是“没有 hierarchy”，而是 doc stage 缺少金融 metadata 判别字段，且第二阶段 hard filter 会丢掉全局 flat 能命中的候选。

### 需要修改的模块 / 文件

- `src/core/query_engine/hierarchical_search.py`
- `src/core/query_engine/hybrid_search.py`
- `src/core/settings.py`
- `src/ingestion/transform/document_profiler.py`
- `src/ingestion/storage/document_vector_upserter.py`
- `src/observability/evaluation/aisumercamp_hierarchical_eval.py`
- `scripts/run_aisumercamp_hierarchical_eval.py`
- 配置：
  - `config/experiments/aisumercamp_e5large_hier_meta_union.yaml`
  - 可选对照：`config/experiments/aisumercamp_qwen3e06b_hier_meta_union.yaml`
- 相关测试：
  - `tests/unit/test_hierarchical_search.py`
  - `tests/unit/test_document_profiler.py`
  - `tests/unit/test_config_loading.py`
  - `tests/unit/test_aisumercamp_hierarchical_eval.py`

### 设计方案

- doc profile 从“标题/日期/目录关键词/摘要/高频指标”扩展为 metadata-rich profile。优先字段：
  - `document_title`
  - `company_name`
  - `report_date`
  - `report_year`
  - `report_type`
  - `stock_code`
  - `broker_name`
  - `toc_keywords`
  - `abstract`
  - `key_metrics`
- 公司名、日期、报告类型等字段必须来自 filename、已有 metadata 或可验证的文档结构；LLM fallback 只能补充摘要类字段，不能编造结构化字段。
- hierarchical chunk stage 新增候选并集模式：
  - doc stage 返回 candidate doc ids 和 doc scores。
  - 跑 restricted hybrid，作为 doc-aware 候选。
  - 同时保留 global flat hybrid 的 top-N 候选作为保底。
  - 对两个候选集去重并集，再按通用融合策略排序。
  - 命中文档候选的 chunk 可以获得可配置 soft boost，但非候选文档 chunk 不被直接删除。
- 新增配置建议：
  - `hierarchical_retrieval.chunk_stage.mode: "candidate_union"`
  - `hierarchical_retrieval.doc_stage.top_k: 20`
  - `hierarchical_retrieval.chunk_stage.global_fallback_top_k: 10`
  - `hierarchical_retrieval.chunk_stage.doc_candidate_boost: 0.05`
  - `hierarchical_retrieval.chunk_stage.per_doc_cap: 2`
- 诊断输出必须保留每个 chunk 的来源：
  - `candidate_source=doc_restricted/global_flat/both`
  - `doc_stage_hit`
  - `chunk_stage_hit`
  - `doc_to_chunk_drop`
  - `filter_damage`
  - `global_candidate_rescued`

### 验收标准

- `hierarchical_search.py` 支持 hard filter 和 candidate union 两种模式，默认可通过配置回退。
- candidate union 模式下，非 doc-stage 候选的 global flat chunk 不会被 hard filter 删除。
- doc profile metadata 完整性检查增加 `company_name`、`report_date`、`document_title`、`profile_version`。
- retrieval 指标门槛：
  - `Recall@10` 不低于当前 E5 flat hybrid 主组。
  - `MRR@10` 不低于当前 E5 flat hybrid 主组超过 `0.005` 的负差。
  - `Context Precision@10` 高于或持平当前 flat hybrid。
  - `filter_damage` 在 candidate union 模式下应为 `0`，如仍出现必须在 diagnostics 中解释为 cap 或去重造成。
- 延迟门槛在 BM25 性能修复后验证：
  - `avg_total_latency_ms` 不超过 E5 flat hybrid 的 `1.3x`。

### 需要跑的评估命令或指标

doc-only：

```bash
.venv/bin/python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_e5large_hier_meta_union.yaml \
  --doc-collection aisumercamp_docs_e5_meta \
  --chunk-collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --mode doc-only \
  --output-dir results/e5large_hier_meta_union
```

candidate union：

```bash
.venv/bin/python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_e5large_hier_meta_union.yaml \
  --doc-collection aisumercamp_docs_e5_meta \
  --chunk-collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --mode hierarchical-union \
  --doc-top-k 20 \
  --dense-top-k 50 \
  --sparse-top-k 50 \
  --fusion-top-k 30 \
  --final-top-k 10 \
  --output-dir results/e5large_hier_meta_union
```

必须比较：

- `doc_recall@10`
- `filename_recall@10`
- `mrr@10`
- `context_precision@10`
- `avg_doc_stage_latency_ms`
- `avg_chunk_stage_latency_ms`
- `avg_total_latency_ms`
- `doc_stage_miss`
- `doc_to_chunk_drop`
- `filter_damage`
- `global_candidate_rescued`

### 风险与回滚方式

- 风险：candidate union 引入噪声，降低 Context Precision。
  - 回滚：调小 `global_fallback_top_k` 或关闭 union，回到 E5 flat hybrid。
- 风险：doc_top_k 从 10 提到 20 增加延迟。
  - 回滚：保留 `doc_top_k=10/20` 两档，按 generation/judge 结果选择。
- 风险：metadata 字段抽取不稳定。
  - 回滚：只启用可规则抽取字段，LLM fallback 不参与结构化 metadata。

---

## 优化点 3：修复 sparse/BM25 路径性能问题

### 背景问题

文档明确指出 `SparseRetriever` 查询时会反复加载 BM25 索引；带 filters 时，`_bm25_top_k_for_filters()` 会把 over-fetch 放大到 `num_docs`。这会让 filtered retrieval 变成近似全量扫描，解释了 hierarchical chunk stage 延迟显著高于 flat。

### 需要修改的模块 / 文件

- `src/core/query_engine/sparse_retriever.py`
- `src/ingestion/storage/bm25_indexer.py`
- `src/core/settings.py`
- `config/settings.yaml`
- `config/experiments/*.yaml`
- `src/core/query_engine/hybrid_search.py`
- 相关测试：
  - `tests/unit/test_sparse_retriever.py`
  - `tests/unit/test_bm25_indexer_roundtrip.py`
  - `tests/integration/test_hybrid_search.py`
  - `tests/integration/test_query_trace.py`

### 设计方案

- BM25 加 mtime-aware cache：
  - `SparseRetriever` 记录当前 loaded collection、index path、mtime、size。
  - collection 未变且文件 mtime/size 未变时，不重复调用 `bm25_indexer.load()`。
  - 文件变化时自动 reload。
  - 保留显式 refresh 入口，便于 dashboard ingestion 后刷新。
- filter 场景 over-fetch 改为有上限的倍率策略：
  - 默认 `filter_overfetch_multiplier=4`。
  - 默认 `filter_overfetch_max=300`。
  - 实际 BM25 查询 top_k = `min(max(effective_top_k * multiplier, effective_top_k), filter_overfetch_max)`。
  - 如过滤后结果不足 top_k，可配置最多追加一轮扩大查询，但不能直接扫到 `num_docs`。
- trace 中增加性能诊断字段：
  - `bm25_loaded_from_cache`
  - `bm25_load_ms`
  - `bm25_requested_top_k`
  - `bm25_filter_input_count`
  - `bm25_filter_kept_count`
  - `bm25_filter_overfetch_multiplier`
  - `bm25_filter_overfetch_max`
- 和优化点 2 配合：candidate union 模式尽量减少把大 doc filter 传入 sparse path 的次数。

### 验收标准

- 单元测试覆盖：
  - 同一 collection 连续查询只 load 一次。
  - BM25 文件 mtime 或 size 变化后会 reload。
  - 无 filters 时 top_k 不放大。
  - 有 filters 时 top_k 不超过配置 cap。
  - filter 后不足 top_k 时不会报错，返回已有命中。
- 性能门槛：
  - repeated query 的 `bm25_load_ms` 接近 0 或显著低于首次 load。
  - hierarchical filtered chunk stage 平均延迟明显低于修复前 `1787.562ms`。
- 效果门槛：
  - 在 E5 hybrid 主组上，`Recall@10` 相比未修复 sparse 版本下降不超过 `0.005`。
  - 如 cap 造成 recall 下降，必须通过 overfetch sweep 选择最低可接受 cap。

### 需要跑的评估命令或指标

测试：

```bash
pytest tests/unit/test_sparse_retriever.py tests/unit/test_bm25_indexer_roundtrip.py -q
pytest tests/integration/test_hybrid_search.py tests/integration/test_query_trace.py -q
```

over-fetch sweep：

```bash
.venv/bin/python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_e5large_hier_meta_union.yaml \
  --doc-collection aisumercamp_docs_e5_meta \
  --chunk-collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --mode hierarchical-union \
  --output-dir results/e5large_hier_meta_union_bm25_sweep
```

必须记录三档配置：

- multiplier `3x`，max `200`
- multiplier `4x`，max `300`
- multiplier `6x`，max `500`

核心指标：

- `avg_chunk_stage_latency_ms`
- `avg_total_latency_ms`
- `filename_recall@10`
- `mrr@10`
- `context_precision@10`
- `bm25_load_ms`
- `bm25_requested_top_k`
- `bm25_filter_kept_count`

### 风险与回滚方式

- 风险：over-fetch cap 太小，过滤后候选不足，伤 recall。
  - 回滚：提高 multiplier/max，或配置 `filter_overfetch_strategy=full_scan` 临时恢复旧行为。
- 风险：mtime cache 导致新索引未及时加载。
  - 回滚：提供 `bm25_reload_policy=always`，dashboard 或 ingestion 后显式 refresh。
- 风险：性能指标改善但 retrieval 变差。
  - 回滚：以 retrieval 指标为硬门槛，不接受单纯提速。

---

## 优化点 4：增加 contextual chunk / metadata 前缀进入索引文本

### 背景问题

当前 chunk 主要是正文片段，缺少所属公司、标题、日期、章节、页码、表格/图表上下文。文档结论认为这会加剧同公司多报告混淆、context noise 和引用不稳定。优化方向是把 metadata 前缀用于 embedding 与 BM25，而不是先改 generation prompt。

### 需要修改的模块 / 文件

- `src/ingestion/chunking/document_chunker.py`
- `src/ingestion/transform/metadata_enricher.py`
- 新增建议：`src/ingestion/transform/contextual_index_text.py`
- `src/ingestion/embedding/dense_encoder.py`
- `src/ingestion/embedding/sparse_encoder.py`
- `src/ingestion/embedding/batch_processor.py`
- `src/ingestion/storage/vector_upserter.py`
- `src/ingestion/storage/bm25_indexer.py`
- `src/libs/loader/mineru_cached_loader.py`
- `src/observability/evaluation/aisumercamp_eval.py`
- 相关测试：
  - `tests/unit/test_document_chunker.py`
  - `tests/unit/test_metadata_enricher_contract.py`
  - `tests/unit/test_dense_encoder.py`
  - `tests/unit/test_sparse_encoder.py`
  - `tests/unit/test_vector_upserter_idempotency.py`
  - `tests/unit/test_aisumercamp_eval.py`

### 设计方案

- 新增 `index_text` 概念：
  - `chunk.text` 保持原始正文，用于 generation 和 citation。
  - `chunk.metadata["index_text"]` 保存带 metadata 前缀的索引文本，用于 dense embedding 和 BM25。
  - `VectorUpserter` 存储原始 `text`，同时保留 `index_text`、`index_text_version` 和 metadata 字段。
- `DenseEncoder` 和 `SparseEncoder` 在配置开启时优先读取 `index_text`；没有 `index_text` 时回退 `chunk.text`。
- 前缀字段只使用通用 metadata，按固定顺序拼接：
  - company：`company_name`
  - title：`document_title`
  - date：`report_date`
  - section：`section_title`
  - page：`page` 或 `page_num`
  - table：`table_title`、`table_caption`、表头摘要
  - figure：`figure_title`、`figure_caption`、已有 image caption
  - body：原始 chunk text
- 不写“未明确”等占位噪声进 `index_text`。字段缺失就跳过。
- 前缀长度必须有上限，避免挤压正文：
  - metadata prefix 最大 600 字符。
  - 单个 table/figure caption 最大 200 字符。
- MinerU loader 或 metadata enricher 负责从已有 MinerU cache / chunk metadata 中提取 page、section、table/figure 线索；如果原始解析没有字段，不做臆造。
- 新 collection 必须独立，例如 `aisumercamp_e5large_contextual_main`。

### 验收标准

- `index_text` 不改变 `chunk.text`，generation 仍读取原始正文。
- 启用 contextual index 后：
  - Chroma metadata 中包含 `index_text_version`。
  - 抽样 chunk 的 `index_text` 包含可用的 company/title/date/page/section/table/figure 字段。
  - BM25 term stats 基于 `index_text` 生成。
  - Dense embedding 基于 `index_text` 生成。
- 索引完整性：
  - train PDF 覆盖 `132/132`。
  - BM25 chunk id 可回查 Chroma。
  - `text` 和 `index_text` 都可在抽样记录中定位。
- retrieval 指标：
  - `Context Precision@10` 不低于 E5 主组。
  - `Recall@10` 不低于 E5 主组超过 `0.005` 的负差。
  - badcases 中 `context_noise`、`same_company_confusion` 应下降或持平。

### 需要跑的评估命令或指标

ingestion：

```bash
.venv/bin/python scripts/ingest.py \
  --path AISumerCamp_multiModal_RAG/datas/财报数据库 \
  --collection aisumercamp_e5large_contextual_main \
  --config config/experiments/aisumercamp_e5large_contextual_main.yaml \
  --force \
  -v
```

retrieval：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_e5large_contextual_main.yaml \
  --collection aisumercamp_e5large_contextual_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_contextual_main/aisumercamp_e5large_contextual_main_bm25.json \
  --output-dir results/e5large_contextual_main
```

新增诊断指标：

- metadata fill-rate：
  - `company_name_fill_rate`
  - `document_title_fill_rate`
  - `report_date_fill_rate`
  - `page_fill_rate`
  - `section_title_fill_rate`
  - `table_or_figure_context_fill_rate`
- `index_text_avg_chars`
- `index_text_prefix_avg_chars`
- `context_noise_count`
- `same_company_confusion_count`

### 风险与回滚方式

- 风险：metadata 前缀过长导致正文信号被稀释。
  - 回滚：降低 prefix 字符上限，或只保留 company/title/date/page。
- 风险：错误 metadata 被放大，导致错误文档更靠前。
  - 回滚：只启用规则高置信字段；关闭 table/figure caption 字段。
- 风险：生成引用展示了 prefix 而非原文。
  - 回滚：确保 response assembly 只读取 `text`，不读取 `index_text`。
- 风险：重建索引成本较高。
  - 回滚：保留 E5 主组 collection，contextual collection 独立验证。

---

## 优化点 5：补齐最终 generation/judge 评估

### 背景问题

当前证据主要证明 retrieval/rerank 指标，不能证明最终答案和引用质量一定提升。hierarchical 路径 `generation_skipped`，E5 主路径缺少完整 generation/judge 对比。因此最终选型必须接入 generation 和 LLM-as-judge。

### 需要修改的模块 / 文件

- `src/observability/evaluation/aisumercamp_eval.py`
- `src/observability/evaluation/aisumercamp_hierarchical_eval.py`
- `scripts/run_aisumercamp_qwen3e06b_eval.py`
- `scripts/run_aisumercamp_hierarchical_eval.py`
- `src/core/response/response_builder.py`
- `src/core/response/citation_generator.py`
- 相关测试：
  - `tests/unit/test_aisumercamp_eval.py`
  - `tests/unit/test_aisumercamp_hierarchical_eval.py`
  - `tests/unit/test_response_builder.py`
  - `tests/unit/test_composite_evaluator.py`

### 设计方案

- 只对通过 retrieval 门槛的少量配置跑 generation/judge：
  - G0：qwen MinerU hybrid baseline。
  - G1：E5-large hybrid 主组。
  - G2：E5-large contextual 主组。
  - G3：E5-large hierarchical metadata union，如果 retrieval 指标和延迟通过门槛。
- 固定生成模型和 judge 配置，避免把 retrieval 差异和 LLM 差异混在一起。
- generation 输入必须使用最终 top-k 的原始 `text`，不是 `index_text`。
- 输出必须包含：
  - `generation_metrics.csv`
  - `latency_metrics.csv`
  - `predictions.jsonl`
  - `badcases.jsonl`
  - `report.md`
- badcase 分类继续使用已有类型，不新增无证据的新分类。重点观察：
  - `retrieval_miss`
  - `context_noise`
  - `answer_format_error`
  - `generation_hallucination`
  - `image_or_chart_parse_error`
  - `table_parse_error`

### 验收标准

- 对每个候选配置，`generation_metrics.csv` 不再是 `generation_skipped`。
- 必须输出以下指标：
  - `answer_exact_match`
  - `token_f1`
  - `rouge_l`
  - `citation_correctness`
  - `answer_correctness`
  - `faithfulness`
  - `answer_relevancy`
- retrieval 优化只有在 generation/judge 不退化时才能进入推荐配置：
  - `citation_correctness` 高于或持平 baseline。
  - `answer_correctness` 高于或持平 baseline。
  - `faithfulness` 不低于 baseline。
  - `generation_hallucination` 数量不增加。
- 最终报告必须同时列出 retrieval 和 generation 指标，不能只用 retrieval 指标下结论。

### 需要跑的评估命令或指标

E5 主组 generation/judge：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_e5large_hybrid_main.yaml \
  --llm-config config/settings.yaml \
  --collection aisumercamp_e5large_hybrid_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_hybrid_main/aisumercamp_e5large_hybrid_main_bm25.json \
  --output-dir results/e5large_hybrid_main_generation \
  --generate \
  --judge
```

contextual 主组 generation/judge：

```bash
.venv/bin/python scripts/run_aisumercamp_qwen3e06b_eval.py \
  --config config/experiments/aisumercamp_e5large_contextual_main.yaml \
  --llm-config config/settings.yaml \
  --collection aisumercamp_e5large_contextual_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_contextual_main/aisumercamp_e5large_contextual_main_bm25.json \
  --output-dir results/e5large_contextual_main_generation \
  --generate \
  --judge
```

hierarchical union generation/judge：

```bash
.venv/bin/python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_e5large_hier_meta_union.yaml \
  --doc-collection aisumercamp_docs_e5_meta \
  --chunk-collection aisumercamp_e5large_contextual_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_contextual_main/aisumercamp_e5large_contextual_main_bm25.json \
  --mode hierarchical-generate \
  --doc-top-k 20 \
  --dense-top-k 50 \
  --sparse-top-k 50 \
  --fusion-top-k 30 \
  --final-top-k 10 \
  --judge \
  --output-dir results/e5large_hier_meta_union_generation
```

核心指标：

- retrieval：`Recall@10`、`MRR@10`、`Context Precision@10`
- citation：`citation_correctness`、文件名匹配、页码匹配
- answer：`answer_correctness`、`faithfulness`、`answer_relevancy`
- latency：retrieval、generation、judge 分阶段耗时
- badcase：各错误类型数量和代表样本

### 风险与回滚方式

- 风险：外部 LLM 或 judge 服务不可用。
  - 回滚：保留 retrieval 结果，`generation_metrics.csv` 标记 `generation_failed`，不声称答案质量提升。
- 风险：retrieval 指标提升但 generation 指标不提升。
  - 回滚：最终推荐回到 generation/judge 表现更稳的配置。
- 风险：judge 波动影响结论。
  - 回滚：固定 judge prompt、模型、temperature 和样本集；必要时重复跑一轮，只比较均值和 badcase 分布。

## 最终交付物

- 配置文件：
  - E5 主组、ablation、contextual、hierarchical union 各自独立配置。
- 评估产物：
  - 每组 `index_validation.json`
  - `retrieval_metrics.csv`
  - `generation_metrics.csv`
  - `latency_metrics.csv`
  - `badcases.jsonl`
  - `report.md`
- 最终对比报告：
  - 主表同时列出 retrieval、generation、citation、latency。
  - 明确推荐一个默认配置和一个低风险回滚配置。
  - 明确说明哪些优化未通过验收，不进入默认路径。
