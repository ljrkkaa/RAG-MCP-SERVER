# AISumerCamp E5-Large + Metadata-Aware Rerank + Query Rewrite 实施与评估计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 AISumerCamp 财报问答场景中，围绕 `E5-large embedding + metadata-aware rerank + controlled query rewrite` 构建一条可复现、可评估、可回滚的检索增强链路，重点降低同公司多报告混淆、candidate miss、ranking error 和 context noise。

**Architecture:** 保留现有 `MinerU cached loader + chunk retrieval + hybrid RRF` 主骨架，不引入 case-specific 规则或硬编码降级路径；通过 ingestion 阶段补全文档/块级元数据与 index text，query 阶段增加“受控触发”的 rewrite 与 metadata filter，rerank 阶段将检索分数、重排分数和元数据匹配分数融合，最终通过 retrieval-only 与 generation-aware 两层评估验证收益。

**Tech Stack:** Python 3.10+, Chroma, BM25, multilingual-e5-large-instruct, existing CoreReranker / HybridSearch / HierarchicalSearch infrastructure, MinerU cached loader, pytest, existing AISumerCamp evaluation scripts.

---

## 1. 背景与现状

基于当前仓库已有结果（2026-05-16 至 2026-05-17）：

- `results/e5large/retrieval_metrics.csv` 中，`E5-large + hybrid` 的 `Recall@10=0.779661`，明显优于 `qwen3-embedding-0.6b + hybrid`。
- `results/qwen306b/aisumercamp_qwen3e06b_rerank_eval/report.md` 表明 rerank 能带来明显提升，但也存在 `damaged=51`，说明不能直接用 rerank 分数完全覆盖原检索分数。
- `results/qwen306b/aisumercamp_hierarchical_20260517_eval/report.md` 显示 doc-stage 方向成立，但最大问题仍是 `doc_stage_miss`、`same_company_confusion` 与 `context_noise`。
- `badcases.jsonl` 显示失败集中在：
  - 同公司多报告混淆（广联达、千味央厨）
  - 抽象问题表达导致 candidate miss / ranking error
  - 图表/表格题缺少结构化线索

因此，本轮计划不做“全量多模态大改造”，而是优先做三类泛化增强：

1. **E5-large 主链稳定化**：作为新的 retrieval baseline。
2. **metadata-aware rerank**：用结构化元数据修正同公司多报告混淆。
3. **controlled query rewrite**：仅在有歧义、缺约束、数值/表图意图强时触发。

---

## 2. 目标、非目标与泛化性说明

### 2.1 目标

1. 将 `E5-large + hybrid` 设为本轮主 baseline，并固化索引、配置与评估流程。
2. 在 ingestion 阶段补齐对排序真正有用的 metadata；字段抽取直接使用大模型，但必须经过结构化校验后落盘：
   - `company_name`
   - `report_date`
   - `report_type`
   - `broker_name`
   - `section_title`
   - `page_num`
   - `table_title` / `table_caption`
   - `figure_title` / `figure_caption`
   - `doc_profile` / `index_text` 增强字段
3. 在 query 阶段增加**受控触发**的 LLM rewrite：直接调用 Qwen API，输出 dense query、sparse query、metadata filters、sub-queries。
4. 在 rerank 阶段增加 metadata-aware feature blending，降低 `same_company_confusion` 与 rerank damage。
5. 建立 retrieval-only、rerank-only、rewrite-only、端到端 generation 四层评估。

### 2.2 非目标

1. 本轮不引入全新的向量数据库。
2. 本轮不把主链切换到纯视觉检索（如全量 ColPali / VisRAG）。
3. 本轮不允许针对某几个 PDF 文件写硬编码分支。
4. 本轮不引入没有泛化性的手工同义词黑名单/白名单。

### 2.3 泛化性说明

本计划的所有改动必须满足仓库约束：**拒绝硬编码降级、拒绝 case-specific 实现、规则层只做格式/结构/一致性校验。**

因此：

- metadata 字段必须来自**通用文档属性**，不可写死公司名；LLM 只负责候选抽取，规则层只做 JSON/schema、类型、长度、日期格式、证据一致性校验。
- query rewrite 触发条件必须基于 query 形态与检索诊断信号，而非特定样本。
- query rewrite 可以直接使用 Qwen API，但必须通过受控触发器和结构化 JSON schema 约束，不能将“always rewrite”作为默认线上路径。
- rerank feature 设计必须对任意“同主题多文档”集合适用，而非仅服务广联达/千味央厨。
- 评估必须包含收益与退化两面，不能只记录最佳指标。

---

## 3. 方案总览

整体链路如下：

```text
MinerU cache
  -> metadata enrichment / index_text enhancement
  -> E5-large dense index + BM25 sparse index
  -> hybrid retrieval baseline
  -> controlled query rewrite (when triggered)
  -> hybrid retrieval with rewritten queries / metadata filters
  -> metadata-aware rerank score blending
  -> retrieval evaluation
  -> optional generation + judge evaluation
```

建议分四个阶段推进：

- **Phase A：Ingestion/Metadata 基建**
- **Phase B：Query Rewrite 链路**
- **Phase C：Metadata-aware Rerank 链路**
- **Phase D：评估与对照实验**

---

## 4. 文件范围与职责划分

### 4.1 核心代码文件

**优先修改：**

- `src/libs/loader/mineru_cached_loader.py`
  - 保留 loader 主职责，补充可稳定继承到下游的文档级 metadata。
- `src/ingestion/transform/metadata_enricher.py`
  - 统一元数据抽取与规范化入口。
- `src/ingestion/transform/contextual_index_text.py`
  - 将 metadata 转换为更有检索价值的 `index_text`。
- `src/ingestion/pipeline.py`
  - 编排 metadata enrichment / contextual index text / optional rewrite-ready fields。
- `src/core/query_engine/query_processor.py`
  - 增加 rewrite trigger 特征、query intent 结构。
- `src/core/query_engine/hybrid_search.py`
  - 支持 dense query / sparse query / metadata filters / multi-query fusion。
- `src/core/query_engine/reranker.py`
  - 增加 metadata-aware score blending 逻辑。
- `src/core/types.py`
  - 若需要，为 rewrite / rerank metadata feature 定义新字段。
- `src/observability/evaluation/*`
  - 扩展评估与 badcase 标注。
- `scripts/run_aisumercamp_*`
  - 新增/扩展实验脚本与配置快照导出。

### 4.2 配置文件

- `config/experiments/aisumercamp_multilingual_e5_large_mineru.yaml`
- 新增：
  - `config/experiments/aisumercamp_e5large_rewrite_rerank.yaml`
  - `config/experiments/aisumercamp_e5large_metadata_ingestion.yaml`
  - `config/prompts/query_rewrite_financial_rag.txt`
  - `config/prompts/metadata_extract_financial_report.txt`

### 4.3 测试文件

- `tests/unit/test_query_processor.py`
- `tests/unit/test_hybrid_search.py`
- `tests/unit/test_reranker.py`
- `tests/unit/test_metadata_enricher.py`
- `tests/unit/test_contextual_index_text.py`
- `tests/integration/test_aisumercamp_rewrite_retrieval.py`
- `tests/integration/test_aisumercamp_metadata_rerank.py`

### 4.4 结果与文档文件

- `results/e5large_rewrite_rerank/`
- `docs/aisumercamp-e5large-metadata-rerank-query-rewrite-plan.md`（本文件）
- 可选新增报告：
  - `docs/aisumercamp-e5large-metadata-rerank-evaluation-plan.md`
  - `docs/aisumercamp-e5large-query-rewrite-evaluation-plan.md`

---

## 5. Ingestion 计划

### 5.1 文档级 / 块级 metadata 目标字段

对每个 MinerU 文档，必须围绕以下通用字段建立统一 schema。字段来源优先为 `content_list_v2.json`、`markdown`、文件名、首页文本；当规则抽取不足时，直接调用 Ollama 本地模型做结构化候选抽取，再经过 schema 和证据一致性校验后写入 metadata。

| 字段 | 类型 | 用途 | 约束 |
| --- | --- | --- | --- |
| `company_name` | str | query filter / rerank feature / index text | 允许为空，不可编造；LLM 输出必须能在文件名、首页或正文前文找到证据 |
| `report_date` | str | 文档区分、时间匹配 | 标准化为 `YYYY-MM-DD`、`YYYY-MM` 或空；禁止把页码/编号误判为日期 |
| `report_type` | str | 报告类型区分 | 如“公司深度/首次覆盖/点评/财报/行业专题”；允许规范化为通用类别 |
| `broker_name` | str | 文档 disambiguation | 允许为空；优先来自标题、首页署名、机构标识 |
| `document_title` | str | dense / sparse 共同使用 | 必须优先来自文档首部 |
| `section_title` | str | chunk 层主题定位 | 由 chunker / parser 继承 |
| `page_num` | int | chunk 页码线索 | 尽量稳定继承 |
| `table_title` / `table_caption` | str | 数值/表格题召回 | 无则为空；来自 MinerU table block 或相邻标题 |
| `figure_title` / `figure_caption` | str | 图表题召回 | 无则为空；来自 MinerU image/figure block 或相邻标题 |
| `doc_profile` | str | doc-level summary / rerank prompt / 双层检索 doc-stage | 由模板生成，必要时由 Ollama 摘要候选补充 |
| `index_text` | str | dense / sparse 索引增强文本 | 只用于索引，不替换原始 chunk text |

推荐新增显式版本字段：

- `metadata_schema_version`: 例如 `financial_report_metadata_v1`
- `metadata_extractor_provider`: `rule` / `ollama` / `rule+ollama`
- `metadata_evidence`: 可选，记录字段证据来源摘要，便于抽样审计

### 5.2 metadata 抽取策略

按优先级：

1. `content_list_v2.json` 显式结构
2. markdown 首页前 1500 字
3. 文件名模式解析
4. 规则校验与标准化
5. 必要时直接使用 **Ollama 本地模型抽取**，但只能输出候选字段，必须经过结构校验后落盘

本轮 ingestion LLM 约定：

```yaml
metadata_extraction:
  enabled: true
  provider: "ollama"
  model: "qcwind/qwen3-8b-instruct-Q4-K-M"
  base_url: "http://localhost:11436"
  temperature: 0.0
  max_tokens: 2048
  prompt_path: "config/prompts/metadata_extract_financial_report.txt"
```

Ollama 输出 JSON schema：

```json
{
  "company_name": "",
  "report_date": "",
  "report_type": "",
  "broker_name": "",
  "document_title": "",
  "doc_profile": "",
  "evidence": {
    "company_name": "",
    "report_date": "",
    "report_type": "",
    "broker_name": "",
    "document_title": ""
  }
}
```

规则层只允许做以下泛化校验：

- JSON 可解析，字段类型正确，字符串长度在上限内。
- 日期格式可标准化，且不能来自页码、文件编号、缓存批次号。
- `company_name`、`broker_name`、`document_title` 等关键字段必须有文件名、首页文本或正文前文证据。
- 无证据字段置空或 `未明确`，不得根据 badcase 或特定 PDF 补值。
- `doc_profile` 使用通用模板生成，LLM 摘要只作为候选内容，不覆盖结构化字段校验。

### 5.3 index_text 增强策略

当前 `ContextualIndexTextBuilder` 已支持 metadata prefix；本轮改为显式增强如下模板：

```text
company: {company_name}
title: {document_title}
date: {report_date}
report_type: {report_type}
broker: {broker_name}
section: {section_title}
page: {page_num}
table: {table_title}
figure: {figure_title}
body: {chunk_text}
```

约束：

- prefix 必须有长度上限，避免淹没正文。
- 缺失字段直接跳过，不填幻觉值。
- `index_text` 只用于索引与检索，不替代原始 `chunk.text`。

### 5.4 ingestion 配置与索引策略

本轮默认沿用：

- loader: `mineru_cached`
- embedding: `jeffh/intfloat-multilingual-e5-large-instruct:f16`
- dense_top_k: `50`
- sparse_top_k: `50`
- fusion_top_k: `30`
- recursive chunking
- batch_size: 先用保守值，避免向量数不一致

建议新增 collection：

```text
aisumercamp_e5large_rewrite_rerank_v1
```

目的：避免污染现有 `aisumercamp_e5large_r512_b16_mineru` baseline，并为本轮实验保留只读对照。

### 5.5 ingestion 产物检查

必须新增/复用校验：

- Chroma count
- BM25 num_docs
- indexed pdf count
- metadata field coverage ratio
- `index_text_version`
- sample join check（BM25 chunk id ↔ Chroma）
- 随机抽样检查 metadata 是否为空壳

建议在结果目录中输出：

- `index_validation.json`
- `metadata_coverage.json`
- `sample_metadata_audit.jsonl`

---

## 6. Controlled Query Rewrite 计划

### 6.1 目标

让 rewrite 解决三类问题：

1. 抽象表达：如“如何看待增长潜力”
2. 约束缺失：公司 / 时间 / 报告类型 / 指标未显式表达
3. 结构意图：数值、表格、图表、趋势、对比类问题

### 6.2 严格限制：只做 controlled rewrite

不能对所有 query 一刀切重写。触发条件建议：

- query 长度较短，且缺少公司/时间/指标等显式约束
- query 包含：`趋势`、`变化`、`预测`、`对比`、`占比`、`增速`、`图`、`表`、`估值`、`盈利预测`
- 首轮检索 top-k 分差过小，说明歧义高
- 首轮 dense hit 与 sparse hit 文档分歧明显

本轮 query rewrite 直接使用 Qwen API，但只在 trigger 命中后调用。触发器输入必须来自通用 query 形态和首轮检索诊断信号，不允许基于公司名、PDF 名称、题号或 badcase id 写特例。

推荐配置：

```yaml
query_rewrite:
  enabled: true
  trigger_mode: "controlled_v1"
  provider: "openai"
  model: "qwen-plus"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "DASHSCOPE_API_KEY"
  temperature: 0.0
  max_tokens: 1024
  prompt_path: "config/prompts/query_rewrite_financial_rag.txt"
  max_sub_queries: 2
  min_query_chars_for_skip: 24
```

触发器建议拆成两类：

- `pre_retrieval_trigger`：短 query、约束缺失、数值/趋势/对比/表图意图明显时触发。
- `post_retrieval_trigger`：首轮 hybrid top-k 分差过小、dense/sparse 命中文档分歧大、top-k 文档元数据高度混杂时触发。

### 6.3 rewrite 输出结构

建议 LLM 输出结构化 JSON：

```json
{
  "rewrite_needed": true,
  "dense_query": "...",
  "sparse_query": "...",
  "metadata_filters": {
    "company_name": "...",
    "report_date": "...",
    "report_type": "...",
    "broker_name": "",
    "intent": "table|figure|numeric|trend|comparison|valuation|forecast|general"
  },
  "sub_queries": ["...", "..."],
  "reason": "..."
}
```

输出校验要求：

- `dense_query` 面向语义召回，允许补足上下文，但不能引入原 query 没有证据支持的新实体。
- `sparse_query` 面向 BM25，优先保留公司、指标、年份、表格/图表关键词。
- `metadata_filters` 只能使用已定义 metadata schema 中的字段；无法确定时置空，不做硬过滤。
- `sub_queries` 最多 2 条，必须服务同一用户问题，不能拆成无关探索。
- `reason` 只用于 trace / eval，不参与检索排序。

### 6.4 rewrite 使用方式

检索时采用以下优先顺序：

1. 原 query baseline
2. 若触发 rewrite：
   - dense retriever 用 `dense_query`
   - sparse retriever 用 `sparse_query`
   - metadata filters 优先作为 soft filter / post-filter；只有字段置信度高且索引 coverage 足够时才作为 pre-filter
   - `sub_queries` 可选用于 multi-query fusion
3. 保存 rewrite 产物用于 trace 与评估

### 6.5 风险控制

必须记录：

- rewrite 触发率
- rewrite 后收益率
- rewrite 导致的 drift / damage
- 触发但未收益的 query 类型

必要时做对照：

- no rewrite
- trigger-only rewrite
- always rewrite（仅离线对照，不作为线上候选）

---

## 7. Metadata-Aware Rerank 计划

### 7.1 目标

将 rerank 从“只看 chunk 文本相关性”升级为“文本相关性 + 结构化匹配”。

### 7.2 feature 设计

对每个 candidate 构造以下 feature：

| Feature | 含义 |
| --- | --- |
| `retrieval_score` | 原 dense/sparse/RRF 融合得分 |
| `rerank_score` | cross-encoder / LLM reranker 得分 |
| `company_match` | query / rewrite 中公司名与 chunk metadata 是否一致 |
| `date_match` | query 时间约束与文档日期是否接近/一致 |
| `report_type_match` | query 指向的报告类型是否匹配 |
| `section_match` | 是否命中“盈利预测/估值/风险提示/核心观点”等章节 |
| `table_figure_intent_match` | query 若为表/图/数值题，candidate 是否带表图线索 |
| `same_doc_boost` | 同文档多 chunk 轻量一致性加分（谨慎使用） |

### 7.3 融合方式

不要直接覆盖原排序，建议：

```text
final_score = α * normalized_retrieval_score
            + β * normalized_rerank_score
            + γ * metadata_match_score
```

其中：

- `metadata_match_score` 由多个 binary / bounded features 组成
- 初版参数建议通过离线网格搜索或人工设定小范围搜索
- 必须记录每组参数的收益与 damage

### 7.4 rerank 模型组

建议至少对比：

- `bge-reranker-v2-m3`
- `Qwen3-Reranker-0.6B`
- 可选保留 MiniLM 作为轻量参照

### 7.5 诊断输出

每条样本需要落盘：

- raw retrieval top-30
- raw rerank top-10
- blended rerank top-10
- rescued / damaged 标识
- feature contribution 摘要

建议输出：

- `rerank_metrics.csv`
- `rescued_cases.jsonl`
- `damaged_cases.jsonl`
- `feature_ablation_metrics.csv`

---

## 8. 实验设计与评估计划

## 8.1 实验主线

建议分三层实验：

### Layer 1：Retrieval Baseline

1. `E5L-B0`: E5-large + hybrid baseline
2. `E5L-B1`: E5-large + metadata-enhanced ingestion，但不启 rewrite / rerank

目的：隔离 ingestion metadata 的纯收益。

### Layer 2：Rewrite / Rerank Ablation

3. `E5L-RW0`: metadata ingestion + trigger rewrite，无 rerank
4. `E5L-RK0`: metadata ingestion + rerank，无 rewrite
5. `E5L-RW1RK1`: metadata ingestion + trigger rewrite + metadata-aware rerank

目的：明确收益来自 rewrite、rerank 还是两者组合。

### Layer 3：End-to-End QA

6. `E5L-END0`: baseline generate + judge
7. `E5L-END1`: best retrieval stack generate + judge

目的：验证 retrieval 提升是否转化为答案收益，而不是只提升 Recall@10。

## 8.2 固定参数建议

```yaml
retrieval:
  dense_top_k: 50
  sparse_top_k: 50
  fusion_top_k: 30
  rrf_k: 60

rerank:
  input_top_k: 30
  output_top_k: 10
  score_blend: true

rewrite:
  enabled: true
  trigger_mode: rule_based_v1
  max_sub_queries: 2
```

## 8.3 主指标

### Retrieval 指标

- `Filename Recall@1/3/5/10`
- `MRR@10`
- `nDCG@10`
- `Context Precision@10`
- `Context Recall@10`

### Rewrite 专项指标

- `rewrite_trigger_rate`
- `rewrite_helped_rate`
- `rewrite_damaged_rate`
- `metadata_filter_hit_rate`
- `sub_query_helped_rate`

### Rerank 专项指标

- `candidate_recall@30`
- `rescued_count`
- `damaged_count`
- `same_company_confusion_count`
- `rerank_damage_rate`

### 端到端生成指标

- `citation_correctness`
- `answer_correctness`
- `faithfulness`
- `answer_relevancy`
- `numeric_answer_accuracy`（建议新增）

### 延迟/成本指标

- retrieval avg / p95 ms
- rewrite avg / p95 ms
- rerank avg / p95 ms
- total avg / p95 ms
- GPU / CPU device
- samples per second

## 8.4 badcase 标签体系

保持并扩展以下标签：

- `same_company_confusion`
- `candidate_miss`
- `ranking_error`
- `context_noise`
- `rewrite_drift`
- `rewrite_helped`
- `rerank_damage`
- `metadata_missing`
- `table_or_figure_intent_miss`

---

## 9. 结果目录设计

建议统一写入：

```text
results/e5large_rewrite_rerank/
```

目录结构建议：

```text
results/e5large_rewrite_rerank/
  index_validation.json
  metadata_coverage.json
  retrieval_metrics.csv
  rerank_metrics.csv
  rewrite_metrics.csv
  latency_metrics.csv
  generation_metrics.csv
  predictions.jsonl
  badcases.jsonl
  rescued_cases.jsonl
  damaged_cases.jsonl
  feature_ablation_metrics.csv
  report.md
  configs/
```

---

## 10. 实施步骤

### Task 1: 固化 E5-large metadata-enhanced ingestion baseline

**Files:**
- Modify: `src/libs/loader/mineru_cached_loader.py`
- Modify: `src/ingestion/transform/metadata_enricher.py`
- Modify: `src/ingestion/transform/contextual_index_text.py`
- Modify: `src/ingestion/pipeline.py`
- Create: `config/prompts/metadata_extract_financial_report.txt`
- Create or Modify: `config/experiments/aisumercamp_e5large_metadata_ingestion.yaml`
- Test: `tests/unit/test_metadata_enricher.py`
- Test: `tests/unit/test_contextual_index_text.py`

- [ ] 明确文档/块级 metadata schema，并补充字段说明，覆盖 `company_name`、`report_date`、`report_type`、`broker_name`、`document_title`、`section_title`、`page_num`、`table_title`、`figure_title`、`doc_profile`。
- [ ] 从 MinerU cache、markdown、文件名中补全文档级 metadata。
- [ ] 对规则无法稳定抽取的字段，直接调用 Ollama 模型输出结构化候选 JSON。
- [ ] 对 Ollama 输出执行 schema、日期、长度、证据一致性校验；无证据字段置空或 `未明确`。
- [ ] 将 `doc_profile` 同步用于 doc-stage 双层检索画像和 chunk metadata 继承。
- [ ] 将 metadata 映射进 `index_text`，保证 dense/sparse encoder 均能消费。
- [ ] 为 metadata 抽取和 `index_text` 生成补 unit tests。
- [ ] 跑单文档 smoke test，确认 metadata 非空且字段格式稳定。
- [ ] 新建或重建 `aisumercamp_e5large_rewrite_rerank_v1` 索引。
- [ ] 产出 `index_validation.json` 与 `metadata_coverage.json`。

### Task 2: 实现 controlled query rewrite

**Files:**
- Modify: `src/core/query_engine/query_processor.py`
- Modify: `src/core/query_engine/hybrid_search.py`
- Create: `config/prompts/query_rewrite_financial_rag.txt`
- Test: `tests/unit/test_query_processor.py`
- Test: `tests/unit/test_hybrid_search.py`
- Test: `tests/integration/test_aisumercamp_rewrite_retrieval.py`

- [ ] 定义 controlled rewrite trigger 规则与输出 schema，覆盖 pre-retrieval 与 post-retrieval 两类触发。
- [ ] 增加 Qwen API prompt，输出 `dense_query`、`sparse_query`、`metadata_filters`、`sub_queries`、`reason`。
- [ ] 校验 Qwen 输出 JSON，限制字段来源、sub-query 数量、filter 字段集合与 rewrite drift。
- [ ] 在 HybridSearch 中支持 rewrite 后的双 query / filters / optional fusion。
- [ ] 补充 trace 字段，保存原 query 与 rewrite 结果。
- [ ] 跑 retrieval-only 对照：baseline vs rewrite-only。
- [ ] 统计 rewrite trigger/helped/damaged。

### Task 3: 实现 metadata-aware rerank blending

**Files:**
- Modify: `src/core/query_engine/reranker.py`
- Modify: `src/core/types.py`
- Modify: `src/observability/evaluation/*`
- Test: `tests/unit/test_reranker.py`
- Test: `tests/integration/test_aisumercamp_metadata_rerank.py`

- [ ] 定义 metadata match feature 计算逻辑。
- [ ] 在 rerank output 上叠加 blending score，而不是硬覆盖。
- [ ] 落盘原始检索分数、rerank 分数、metadata feature 分数。
- [ ] 输出 rescued / damaged / same_company_confusion 统计。
- [ ] 跑 rerank-only 对照：baseline vs rerank-only。

### Task 4: 完整组合实验与 ablation

**Files:**
- Modify: `scripts/run_aisumercamp_e5large_rerank_eval.py`
- Create or Modify: `scripts/run_aisumercamp_e5large_rewrite_rerank_eval.py`
- Create: `config/experiments/aisumercamp_e5large_rewrite_rerank.yaml`
- Test: `tests/integration/test_eval_runner.py`（若已有相关覆盖可扩充）

- [ ] 固化四组实验：baseline / metadata-only / rewrite-only / rewrite+rerank。
- [ ] 输出统一格式的 CSV / JSONL / report。
- [ ] 对比 Recall、MRR、CtxPrec、latency、damage。
- [ ] 生成 report.md，并在 Recommendations 中明确默认推荐组。

### Task 5: 端到端生成验证

**Files:**
- Modify: `scripts/evaluate.py` 或相应 AISumerCamp eval 入口
- Modify: `src/observability/evaluation/aisumercamp_eval.py`
- Test: `tests/unit/test_aisumercamp_eval.py`

- [ ] 对 baseline 与 best retrieval stack 分别运行 generate + judge。
- [ ] 对数值题、趋势题、同公司混淆题单独切片分析。
- [ ] 验证 retrieval 指标提升是否转化为 citation_correctness / correctness / faithfulness 提升。

---

## 11. 验收标准

本轮默认成功标准建议为：

1. `metadata coverage` 对关键字段（company/date/report_type/title）达到可用水平，且无大规模空值污染。
2. `rewrite + rerank` 最优组相对 E5-large baseline：
   - `Recall@10` 不下降
   - `MRR@10` 提升
   - `Context Precision@10` 提升
3. `same_company_confusion` 明显下降。
4. `damaged_count` 可控，且低于收益量级。
5. 端到端 `citation_correctness`、`answer_correctness` 或 `numeric_answer_accuracy` 至少一项有明确提升。

若仅出现 Recall 小涨但 generation 无收益，则不能直接推广为默认方案。

---

## 12. 风险与回滚策略

### 12.1 风险

- rewrite 触发过度导致 drift
- metadata 抽取不稳定导致噪声 prefix
- rerank blending 参数不当导致 damage 增加
- ingestion 新索引与旧 baseline 不可比
- 延迟上升过快，影响交互式体验

### 12.2 回滚策略

- 保留现有 `results/e5large/` 和原 collection 作为只读 baseline
- 新实验统一使用独立 collection / config / result dir
- 任一模块退化时可单独关闭：
  - `rewrite.enabled=false`
  - `rerank.score_blend=false`
  - `metadata_prefix_version=previous`

---

## 13. 推荐执行顺序

1. 先完成 metadata-enhanced ingestion baseline。
2. 再做 rewrite-only 对照。
3. 再做 metadata-aware rerank。
4. 最后做组合实验与生成评估。

推荐不要并行做“表图 sidecar”或“全量视觉 RAG”，避免变量过多。

---

## 14. 自检结论

- **Spec coverage:** 已覆盖 ingestion、rewrite、rerank、ablation、generation eval、results artifacts、风险与验收。
- **Placeholder scan:** 无 `TBD/TODO/implement later` 类占位。
- **Type consistency:** 统一使用 `company_name/report_date/report_type/document_title/index_text` 等命名，与现有代码习惯兼容。
