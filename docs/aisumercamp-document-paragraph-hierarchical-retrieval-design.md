# AISumerCamp 文档级粗筛 + 段落级中筛设计文档

## 1. 背景

当前项目的主检索链路是单层 Chunk 检索：

- Ingestion 侧将 PDF/MinerU Markdown 切成段落级 Chunk，写入 Chroma + BM25。
- Query 侧通过 `Dense + Sparse(BM25) + RRF + Rerank` 直接在全量 Chunk 上检索。

这条链路在通用 RAG 场景下是成立的，但对 `data/mineru/aisumercamp_qwen3e06b_mineru` 这一类已经由 MinerU 解析过的中文研报/财报数据，有两个明显问题：

1. 全量段落直接召回，候选池过大，容易先命中“主题相似但文档不对”的 PDF。
2. 研报具有很强的文档级结构信息，比如公司名、机构、发布日期、报告类型、评级、目录、核心指标，这些信息更适合先用于“找对文档”，而不是和正文段落混在一个索引里处理。

因此本设计采用两阶段方案：

- 文档级向量用于粗筛：快速定位相关 PDF。
- 段落级向量用于中筛：只在粗筛命中的文档范围内进行现有 Hybrid Search。

句子级精筛本阶段只预留扩展位，不在当前设计中落地。

后续 AISumerCamp 相关数据集统一以 `data/mineru/aisumercamp_qwen3e06b_mineru` 作为主入口。只要 MinerU 缓存已经存在，系统不再重新调用 MinerU，也不再走原始 PDF 解析链路；原始 PDF 只作为溯源文件、hash 依据或缺失缓存时的人工补处理输入。

## 2. 目标与非目标

### 2.1 目标

- 在不推翻现有 `HybridSearch` 主链的前提下，引入 `文档级粗筛 -> 段落级中筛` 两阶段检索。
- 优先适配中文金融研报、公司深度、财报点评、季度报告、行业报告等 PDF。
- 以 MinerU 缓存作为唯一稳定数据入口：`data/mineru/aisumercamp_qwen3e06b_mineru`
- 如果目标文档已经有 MinerU 缓存，则直接读取 `*.md` / `*_content_list_v2.json`，不重复处理原始 PDF。
- 设计优先兼容当前 `mineru_cached` loader；`pdf` loader 只作为通用项目能力保留，不作为 AISumerCamp 后续数据集的主路径。
- 保留现有段落级 `Dense + BM25 + RRF + Rerank`，仅把检索范围收缩到文档粗筛结果内。

### 2.2 非目标

- 本阶段不实现句子级持久化向量索引。
- 本阶段不引入新的向量数据库后端，仍基于当前 Chroma/BM25 存储体系设计。
- 本阶段不追求一次性覆盖所有文档类型，优先围绕金融 PDF 的高收益字段抽取。
- 本阶段不在 ingestion 阶段自动触发 MinerU 预处理；缺缓存时应明确报错或跳过，并由独立预处理任务补齐。

## 3. 现状分析

### 3.1 当前项目中可直接复用的部分

- Loader 层已经支持 MinerU 缓存路径：
  - MinerU 缓存：[`src/libs/loader/mineru_cached_loader.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/libs/loader/mineru_cached_loader.py:1)
  - 原始 PDF loader 仍存在于项目中，但 AISumerCamp 后续数据集默认不走该路径：[`src/libs/loader/pdf_loader.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/libs/loader/pdf_loader.py:1)
- Chunk 切分与 metadata 继承已经存在：
  - [`src/ingestion/chunking/document_chunker.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/ingestion/chunking/document_chunker.py:1)
- 段落级 metadata 增强已经存在：
  - [`src/ingestion/transform/metadata_enricher.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/ingestion/transform/metadata_enricher.py:1)
- 段落级向量写入与检索已经存在：
  - Upsert：[`src/ingestion/storage/vector_upserter.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/ingestion/storage/vector_upserter.py:1)
  - Dense Retriever：[`src/core/query_engine/dense_retriever.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/core/query_engine/dense_retriever.py:1)
  - Sparse Retriever：[`src/core/query_engine/sparse_retriever.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/core/query_engine/sparse_retriever.py:1)
  - Hybrid Search：[`src/core/query_engine/hybrid_search.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/core/query_engine/hybrid_search.py:1)

### 3.2 当前链路的缺口

- 缺少文档级索引，导致所有查询都直接打到全量段落。
- 现有 metadata 里虽然有 `title/summary/tags`，但更偏 Chunk 级语义摘要，不是稳定的“文档画像”。
- 对金融 PDF 很有价值的字段目前没有系统化抽取：
  - `company_name`
  - `stock_code`
  - `broker_name`
  - `report_date`
  - `report_type`
  - `rating`
  - `table_of_contents`
  - `key_metrics`
- 当前 `mineru_cached` loader 仍以原始 PDF 路径作为调用入口，再通过 PDF stem 映射到缓存目录；如果未来完全从 MinerU cache root 批量 ingest，需要补一个 cache discovery/manifest 层。

## 4. 外部开源参考

本设计不是照搬某个框架，而是结合当前仓库的实现边界，吸收三类成熟思路：

### 4.1 LangChain ParentDocumentRetriever

LangChain 的 `ParentDocumentRetriever` 核心思想是：先存小块 embedding，再返回更大的父文档上下文，平衡向量表达精度与返回上下文完整性。

参考：

- API 文档：<https://api.python.langchain.com/en/latest/langchain/retrievers/langchain.retrievers.parent_document_retriever.ParentDocumentRetriever.html>
- Reference：<https://reference.langchain.com/python/langchain-classic/retrievers/parent_document_retriever/ParentDocumentRetriever>

可借鉴点：

- “检索粒度”和“返回粒度”可以分离。
- 需要稳定的 `parent_id` / `doc_id` 作为子块和父文档关联键。

### 4.2 LlamaIndex Recursive Retriever + Node References

LlamaIndex 的递归检索示例强调：先检索引用节点，再回到更大的父节点；并且 `metadata references`（摘要、问题、结构信息）往往比直接检索原始 chunk 更稳。

参考：

- 官方文档：<https://developers.llamaindex.ai/python/framework/integrations/retrievers/recursive_retriever_nodes/>

其中有两点和本项目很契合：

- `Metadata references: Summaries + Generated Questions referring to a bigger chunk`
- 带引用关系的检索结果在评估里优于直接 raw chunk 检索

这和本设计中的 `doc_profile` 十分接近：文档级不是直接 embed 全文，而是 embed 一个“结构化画像”。

### 4.3 Haystack Metadata Filtering

Haystack 对 metadata filtering 的定位非常明确：先用 metadata 限定范围，可以减少 Retriever 工作量，并提高结果相关性。

参考：

- 官方文档：<https://docs.haystack.deepset.ai/docs/metadata-filtering>

本设计借鉴的不是其完整 DSL，而是它的工程原则：

- 先缩小候选集，再做深层检索。
- 时间、公司、类型等字段应作为结构化过滤条件，而不是仅仅作为正文词面的一部分。

## 5. 推荐方案

推荐采用“方案 2：文档 Dense + 段落 Hybrid”。

整体流程如下：

1. 摄取阶段从 MinerU cache root 发现每个已解析文档。
2. 读取 `*_content_list_v2.json` 或 `*.md`，为每个文档生成 `doc_profile`。
3. 对 `doc_profile` 生成文档级向量，写入 `doc_collection`。
4. 原有段落切分、增强、段落 embedding、BM25 建索引流程保持不变，写入 `chunk_collection`。
5. 查询阶段先在 `doc_collection` 上做一次文档级 Dense 检索，拿到 Top-N 文档。
6. 再把这些文档 ID 作为过滤条件，限制现有 `HybridSearch` 只在命中文档的段落范围内检索。
7. 如果启用了 Rerank，则仍在段落候选上执行，不改变当前重排模式。

这个方案的优点：

- 最大化复用现有段落级 Hybrid Search。
- 文档级粗筛只需新增一条轻量索引链，不需要重写查询主干。
- 对金融 PDF 的收益通常会很明显，因为“先找对报告”比“直接在全量段落里抢相关性”更关键。

## 6. 文档级画像 `doc_profile` 设计

### 6.1 原则

文档级粗筛不要直接 embed 全文，而是为每份 MinerU 已解析文档构造一个“用于检索的文档画像”。

原因：

- 全文过长，embedding 会被大量细节冲淡。
- 粗筛目标是“找对 PDF”，不是直接回答问题。
- 研报/财报的首页、文件名、目录、关键指标通常比正文细节更能代表整篇文档主题。

### 6.2 建议字段

建议 `doc_profile` 采用如下结构。示例中的 `source_path` 可以指向 MinerU 缓存目录或缓存内的 `*_origin.pdf`，不要再依赖原始数据集目录作为主入口。

```text
[cache_dir] data/mineru/aisumercamp_qwen3e06b_mineru/千味央厨-千寻百味乘势而上-22122726页/hybrid_auto
[source_path] data/mineru/aisumercamp_qwen3e06b_mineru/千味央厨-千寻百味乘势而上-22122726页/hybrid_auto/千味央厨-千寻百味乘势而上-22122726页_origin.pdf
[file_name] 千味央厨-千寻百味乘势而上-22122726页.pdf
[document_title] 千寻百味，乘势而上
[company_name] 千味央厨
[stock_code] UNKNOWN
[broker_name] 华泰研究
[report_date] 2022-12-27
[market] 中国内地
[report_type] 首次覆盖 / 公司深度报告
[industry] 食品
[rating] 买入
[toc_keywords] 核心观点, 生意模式, 盈利预测与估值, 风险提示
[abstract] 本报告旨在剖析千味央厨商业模式的独特性...
[key_metrics] EPS, PE, ROE, 营业收入, 净利润, CAGR, 市值
```

其中：

- `document_title`、`abstract`、`toc_keywords`、`key_metrics` 参与 embedding。
- `company_name`、`stock_code`、`broker_name`、`report_date`、`report_type`、`rating` 同时参与：
  - profile 文本拼接
  - metadata 结构化过滤

### 6.3 文档级 profile 文本模板

建议统一文本模板，避免不同来源格式漂移过大：

```text
报告标题：{document_title}
公司：{company_name}
股票代码：{stock_code}
机构：{broker_name}
发布日期：{report_date}
报告类型：{report_type}
行业：{industry}
评级：{rating}
目录关键词：{toc_keywords}
摘要：{abstract}
高频指标：{key_metrics}
```

## 7. 文档级 metadata 抽取策略

### 7.1 优先级

建议按以下优先级抽取：

1. MinerU 首页结构化内容抽取
2. Markdown 首页前 1000-1500 字规则抽取
3. MinerU 缓存目录名 / `*_origin.pdf` 文件名规则抽取
4. LLM 兜底抽取

### 7.2 MinerU 结构化内容抽取

对于 AISumerCamp 后续数据集，主路径固定为 `data/mineru/aisumercamp_qwen3e06b_mineru`，优先使用：

- `*_content_list_v2.json`
- `*.md`

原因：

- 首页标题、机构名、日期、评级、行业、目录通常能在 MinerU 结果中较稳定地定位。
- `content_list_v2.json` 的 `title`、`paragraph`、页级结构比纯 Markdown 更适合规则解析。
- 已解析缓存避免重复 PDF OCR/版面解析，摄取阶段只做轻量读取、字段抽取、切分和 embedding。

建议抽取位置：

- 第 1 页：标题、机构、日期、评级、行业、核心摘要
- 前 2-3 页：摘要/投资逻辑/风险提示
- 目录页：目录关键词
- 表格区域：高频财务指标词

### 7.3 缓存目录名 / 文件名规则抽取

你的数据集文件名已经包含大量金融语义，例如：

- `千味央厨-公司深度报告新品与渠道双轮驱动打开成长空间-23072461页.pdf`
- `伊利股份内蒙古伊利实业集团股份有限公司2024年年度报告.pdf`
- `广联达-公司动态报告触底反转向AI而生-25060315页.pdf`

可以优先解析出：

- `company_name`
- `report_type`
- 文件名中的日期片段
- 页数尾缀（可选）

注意：

- 文件名日期可能是 `YYMMDD`，也可能直接写在正文首页。
- 文件名中的 `公司研究/首次覆盖/深度报告/季度报告/年度报告` 可以映射到统一枚举。
- 在 MinerU-only 路径下，文件名来源优先取缓存目录名，其次取 `*_origin.pdf`，最后取 `*.md` stem。

### 7.4 LLM 兜底抽取

LLM 不建议作为第一优先级，而是作为规则失败时的兜底。

原因：

- 成本较高
- 同批文档大规模摄取时耗时明显
- 某些字段如日期、代码、机构名，规则法反而更稳定

推荐策略：

- 默认 `rule_first`
- 当 `document_title/company_name/report_date/report_type` 缺失超过阈值时，再调用 LLM

### 7.5 基于样本的字段提取分级

样本文档：

```text
data/mineru/aisumercamp_qwen3e06b_mineru/传音控股-公司研究报告-非洲手机领军者多元化布局品类扩张生态链延伸打开成长空间-25071636页
```

该样本的 MinerU 输出质量较好，首页 Markdown 与 `*_content_list_v2.json` 中能直接看到：

- `2025 年 07 月 16 日`
- `传音控股(688036.SH)`
- `SDIC`
- 标题：`“非洲手机领军者”多元化布局，品类扩张+生态链延伸打开成长空间`
- 侧栏表格：`公司深度分析`、`消费电子设备`、`投资评级 买入-A`、`维持评级`、`6个月目标价 98.8元`
- 分析师：`马良`，SAC：`S1450518060001`
- 目录：`内容目录` 下的 1-5 级章节
- 财务预测表：`主营收入`、`净利润`、`每股收益`、`市盈率`、`市净率`、`ROE` 等指标

据此建议把字段分成三类：

| 字段 | 推荐方法 | 样本依据 | 说明 |
| --- | --- | --- | --- |
| `cache_dir` | 直接提取 | MinerU 目录路径 | 从 cache discovery 结果直接写入。 |
| `source_path` | 直接提取 | `*_origin.pdf` | 作为溯源字段，不作为主入口。 |
| `file_name` | 直接提取 | 缓存目录名 / `*_origin.pdf` | 用于展示和兜底标题。 |
| `report_date` | 规则直接提取 | 首页第一行 `2025 年 07 月 16 日` | 用日期正则归一化为 `2025-07-16`。 |
| `company_name` | 规则直接提取 | `传音控股(688036.SH)` | 括号前为公司名。 |
| `stock_code` | 规则直接提取 | `688036.SH` | 用证券代码正则提取。 |
| `document_title` | 规则直接提取 | 首页第一个长标题 | 从 `type=title` 且位置靠前的内容提取。 |
| `industry` | 规则直接提取 | 表格 `消费电子设备` | 从证券研究报告侧栏表格抽取。 |
| `rating` | 规则直接提取 | 表格 `投资评级 买入-A` | 可额外保留 `rating_action=维持评级`。 |
| `target_price` | 规则直接提取 | 表格 `6个月目标价 98.8元` | 可作为 profile metadata，不一定参与 embedding。 |
| `analyst` / `sac_id` | 规则直接提取 | `马良`、`S1450518060001` | 对文档识别帮助一般，但适合结构化记录。 |
| `table_of_contents` | 规则直接提取 | `# 内容目录` 后章节 | 用于 `toc_keywords` 和章节导航。 |
| `key_metrics` | 规则 + 词表归一化 | 财务预测表、图表目录 | 先按指标词表抽取，再归一化同义词。 |
| `broker_name` | 规则 + 映射表 | `SDIC`、页脚 `国投证券证券研究所` | 首页缩写可映射为 `国投证券`；如果只出现缩写，需机构映射表。 |
| `report_type` | 规则 + 归一化 | 文件名 `公司研究报告`、侧栏 `公司深度分析` | 建议统一到枚举，如 `公司深度/公司研究/财报点评/行业研究`。 |
| `abstract` | 规则抽取 + LLM 可选压缩 | 首页前三段投资逻辑 | 可直接取首页摘要段；若要变成 100-200 字高质量摘要，建议 LLM 压缩。 |
| `investment_thesis` | LLM 辅助 | “全球化+多元化+高端化”等多段观点 | 需要综合多段内容，规则只能粗取标题。 |
| `risk_factors` | 规则抽取 + LLM 分类 | `风险提示` 段落 | 原文可规则抽取；分类为市场/经营/汇率/假设等建议 LLM。 |
| `profile_keywords` | LLM 辅助 | 全文主题分散在标题、摘要、目录、图表 | 用于提升文档粗筛召回，建议由 LLM 从规则字段中生成短关键词。 |

第一版实现建议：

1. 规则直接提取必须覆盖：`report_date/company_name/stock_code/document_title/industry/rating/table_of_contents/key_metrics`
2. 规则 + 映射表覆盖：`broker_name/report_type`
3. LLM 只处理高层语义字段：`abstract` 压缩、`investment_thesis`、`risk_factors` 分类、`profile_keywords`

这样做的好处是：稳定字段不依赖 LLM，减少成本和幻觉；真正需要理解和压缩的字段再交给 LLM，提高 `doc_profile` 的语义质量。

## 8. 索引与存储设计

### 8.1 双集合设计

建议将文档级与段落级分开存储：

- `doc_collection`
  - 每个 PDF 一条记录
  - 存 `doc_profile_embedding + structured metadata`
- `chunk_collection`
  - 每个段落一条记录
  - 保持当前存储方式

对当前项目而言，可以落到：

- Chroma 文档级 collection：如 `aisumercamp_docs`
- Chroma 段落级 collection：沿用现有 collection，如 `aisumercamp_qwen3e06b_mineru`
- BM25 仍只建段落级索引，第一阶段不额外构建文档级 BM25

### 8.2 主键与关联键

需要新增稳定的文档主键：

- `doc_id`: 文档级唯一标识，推荐优先使用 MinerU 缓存目录 / `*_content_list_v2.json` 内容 / `*_origin.pdf` 的稳定 hash 生成。

在 MinerU-only 路径下，不建议强依赖外部原始 PDF 路径计算 `doc_id`。当前 `MinerUCachedLoader` 仍会基于传入 PDF 计算 `doc_hash`，这是短期兼容方式；后续如果从 cache root 直接批量 ingest，应引入 `cache_doc_id`，保证没有外部 PDF 路径时仍能稳定索引。

段落级需要保证有：

- `doc_id`
- `cache_doc_id`
- `doc_hash`
- `cache_dir`
- `source_path`

这样 Query 阶段才能把文档粗筛结果转换成段落过滤条件。

### 8.3 metadata 字段建议

文档级 metadata 建议至少包含：

- `doc_id`
- `cache_doc_id`
- `doc_hash`
- `cache_dir`
- `source_path`
- `file_name`
- `document_title`
- `company_name`
- `stock_code`
- `broker_name`
- `report_date`
- `report_year`
- `report_type`
- `industry`
- `rating`
- `loader`
- `mineru_output_dir`
- `profile_version`

段落级 metadata 需补充：

- `doc_id`
- `cache_doc_id`
- `document_title`
- `company_name`
- `report_date`
- `report_type`

这样后续即便不查文档级 collection，也能在段落层做更稳的过滤和分析。

## 9. Ingestion 设计

### 9.1 新增模块

建议新增以下模块：

- `src/ingestion/mineru_cache_discovery.py`
  - 输入：`data/mineru/aisumercamp_qwen3e06b_mineru`
  - 输出：每个已解析文档的 `cache_dir`、`markdown_path`、`content_list_path`、`origin_pdf_path`
  - 只发现已处理缓存，不调用 MinerU
- `src/ingestion/transform/document_profiler.py`
  - 输入：`Document`
  - 输出：`DocumentProfile`
- `src/ingestion/storage/document_vector_upserter.py`
  - 负责文档级 profile embedding 与写入 `doc_collection`
- 可选新增类型定义：
  - 在 [`src/core/types.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/core/types.py:1) 中加入 `DocumentProfile`

### 9.2 Pipeline 插入位置

推荐把文档级 profile 生成放在：

- Loader 之后
- Chunking 之前或之后都可

推荐方案：

1. 从 `data/mineru/aisumercamp_qwen3e06b_mineru` 扫描已存在的 MinerU 缓存目录。
2. 如果某个文档已有 `*_content_list_v2.json` 或 `*.md`，直接进入读取流程，不再调用 `scripts/preparse_mineru.py`。
3. 如果缓存缺失，当前 ingestion 不自动补跑 MinerU；记录为 skipped/missing cache，由离线预处理任务单独补齐。
4. `mineru_cached` loader 或新的 cache loader 读取缓存，得到 `Document`。
5. `document_profiler.build(document)` 生成 `DocumentProfile`。
6. 文档级 embedding + upsert。
7. 再进入现有 chunking / transform / paragraph embedding / paragraph upsert。

这样做的原因：

- 文档级画像依赖原始文档整体视图，越早生成越自然。
- 文档级索引与段落级索引可以解耦，失败互不污染。
- MinerU 解析是重成本步骤，应该由独立预处理阶段负责；RAG ingestion 只消费稳定缓存，避免重复解析导致耗时、GPU 占用和结果漂移。

### 9.3 MinerU 缓存复用规则

后续 AISumerCamp 数据集应遵守 cache-first 规则：

- `data/mineru/aisumercamp_qwen3e06b_mineru/<doc_stem>/hybrid_auto/*_content_list_v2.json` 存在时，优先读取该文件。
- `*_content_list_v2.json` 不存在但 `*.md` 存在时，读取 Markdown，profile 字段抽取能力降级。
- 两者都不存在时，该文档不进入索引，不自动跑 MinerU。
- `*_origin.pdf` 仅用于溯源、hash、source_path 展示或人工排查。
- 重建索引时，优先比较 `content_list_v2.json` / `*.md` 的 mtime 或 hash；缓存未变时可以跳过 profile 与 chunk 重算。

### 9.4 失败策略

建议文档级画像失败不阻塞段落级摄取：

- profile 抽取失败：记录 warning，退化为最小 profile
- 最小 profile 至少包含：
  - `source_path`
  - `cache_dir`
  - `file_name`
  - `document_title`（可退化为文件名）
  - 首页前若干字摘要

## 10. Query 设计

### 10.1 两阶段检索流程

查询链建议改为：

1. Query Preprocess
2. 文档级 Dense Retrieval
3. 取 Top-N `doc_id`
4. 段落级 Hybrid Search（Dense + BM25 + RRF）
5. 段落级 Rerank
6. Response Build

### 10.2 文档级粗筛

输入：

- 原始 query

输出：

- `candidate_doc_ids`
- 每个文档的粗筛得分

Top-N 建议：

- 默认 `doc_top_k = 5~20`
- 可根据 collection 大小配置

### 10.3 段落级中筛

把当前 `HybridSearch.search()` 限定到粗筛文档内。

实现上有两种可行方式：

1. Dense 路径：
   - Chroma `where` 过滤 `doc_id in [...]`
2. Sparse 路径：
   - BM25 查询后，根据 `chunk_id -> metadata.doc_id` 进行后过滤

由于当前 `ChromaStore._build_where_clause()` 只做简单 equality，需要扩展为支持：

- `{"doc_id": {"$in": [...]}}`

当前 `HybridSearch` 已经有后置 metadata 过滤逻辑，因此段落级最差也可以先走：

- Dense 预过滤
- Sparse 后过滤
- Fusion 后再兜底过滤

### 10.4 查询失败回退

建议加入三种回退：

1. 文档粗筛为空：
   - 回退到全量段落级 Hybrid Search
2. 文档粗筛结果过少：
   - 放宽 `doc_top_k`
3. 文档粗筛结果质量不稳定：
   - 支持关闭粗筛，走旧链路做 A/B 对比

## 11. 配置设计

建议在 `settings.yaml` 中新增：

```yaml
hierarchical_retrieval:
  enabled: true
  data_source:
    kind: "mineru_cache"
    cache_root: "./data/mineru/aisumercamp_qwen3e06b_mineru"
    method_dir: "hybrid_auto"
    run_mineru_when_cache_missing: false
  doc_stage:
    enabled: true
    collection_name: "aisumercamp_docs"
    top_k: 10
    min_profile_length: 120
    extractor_mode: "rule_first"
    use_llm_fallback: true
  chunk_stage:
    use_existing_hybrid_search: true
    restrict_to_candidate_docs: true
  fallback:
    allow_global_chunk_search_when_doc_stage_empty: true
```

这样可以保证：

- 默认不开启时，行为与现在一致
- 开启后可渐进式灰度验证
- AISumerCamp 数据入口固定为 MinerU cache root，不在 RAG ingestion 中重复执行 MinerU 解析

## 12. Dashboard 与 MCP 设计

### 12.1 Dashboard

建议后续在 Dashboard 中新增可观测内容：

- 文档级 profile 预览
- 文档粗筛结果列表
- 文档粗筛命中后，段落级候选分布

适合扩展的位置：

- [`src/observability/dashboard/pages/query_traces.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/observability/dashboard/pages/query_traces.py:1)
- [`src/observability/dashboard/pages/data_browser.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/observability/dashboard/pages/data_browser.py:1)

### 12.2 MCP

对 MCP Tool 而言，用户接口可以先不变：

- `query`
- `top_k`
- `collection`

内部由 `query_knowledge_hub` 自动切换两阶段检索。

适合扩展的位置：

- [`src/mcp_server/tools/query_knowledge_hub.py`](/data/ljr/my_project/MODULAR-RAG-MCP-SERVER/src/mcp_server/tools/query_knowledge_hub.py:1)

未来如果要显式暴露控制项，可以考虑新增可选参数：

- `doc_top_k`
- `disable_doc_stage`
- `company_name`
- `report_year`
- `report_type`

## 13. 评估设计

建议把验证拆成两层：

### 13.1 离线检索评估

针对 AISumerCamp 问答集，比较：

- Baseline：当前全量段落 Hybrid Search
- Variant：文档级粗筛 + 段落级 Hybrid Search

关注指标：

- 文档命中率：gold 文档是否进入 `doc_top_k`
- 段落命中率：gold chunk 是否进入最终 Top-K
- MRR
- Hit Rate@K
- 端到端平均耗时

### 13.2 画像抽取质量评估

单独抽样检查 `doc_profile` 字段质量：

- 标题准确率
- 公司名准确率
- 日期解析准确率
- 报告类型分类准确率
- 指标词覆盖度

否则容易出现：

- 检索逻辑做对了，但 profile 抽错导致文档级粗筛失真

## 14. 实施建议

建议分三期落地：

### Phase 1

- 新增 MinerU cache discovery，支持从 `data/mineru/aisumercamp_qwen3e06b_mineru` 批量发现已解析文档
- 新增 `DocumentProfile`
- 新增规则抽取器
- 新增文档级向量写入
- Query 侧接入文档级粗筛
- 段落级只做 Dense 过滤 + Sparse 后过滤

### Phase 2

- 加入 LLM 兜底抽取
- 增强 `doc_id in [...]` 的向量库过滤表达
- Dashboard 增加文档粗筛可视化

### Phase 3

- 做行业化字段扩展
- 尝试文档级 BM25 辅助
- 预留句子级精筛接口

## 15. 风险与权衡

### 15.1 风险

- `doc_profile` 质量不足时，粗筛会把正确文档挡在外面。
- 缓存目录名 / 文件名格式不统一时，规则抽取容易漂移。
- 如果 MinerU 缓存内容过期但原始 PDF 已变化，cache-first 策略会继续使用旧解析结果；需要通过缓存 hash/mtime 或预处理任务保证缓存刷新。
- 当前 `MinerUCachedLoader` 仍要求传入 PDF path 来定位缓存；若要完全脱离原始 PDF 路径，需要新增 cache-root discovery/loader。
- 当前 BM25 是段落级索引，文档过滤只能靠后处理，第一版实现要接受一定技术债。

### 15.2 权衡

- 不直接做“双层 Hybrid”，是为了控制第一版复杂度。
- 不直接做句子级向量，是为了避免索引膨胀和在线复杂度失控。
- 不直接 embed 全文，是为了让文档级粗筛更稳定、更可解释。
- 不在 ingestion 阶段自动跑 MinerU，是为了让重解析和向量索引两个生命周期分开，减少重复计算和不可控耗时。

### 15.3 方案合理性检查

整体方案是合理的，但需要按“缓存读取”和“索引构建”两个生命周期来落地：

- 数据入口固定为 `data/mineru/aisumercamp_qwen3e06b_mineru` 是合理的，因为该目录已经包含 Markdown、content list、图片和 origin PDF，足够支撑 profile 抽取与段落切分。
- MinerU 处理过后不再处理文档是合理的，尤其适合当前实验配置里的 `ingestion.loader: mineru_cached`；重复跑 PDF 解析只会增加耗时，并可能造成同一文档不同版本解析结果不一致。
- 第一版应补齐 `cache_doc_id/cache_dir` 这类稳定关联字段，否则从“文档级粗筛结果”回到“段落级过滤”时会依赖外部 PDF path，后续迁移到纯 cache-root ingestion 会不稳。
- 段落级继续沿用现有 Hybrid Search 是合理的，因为当前项目已经有 Dense、BM25、RRF、Rerank 与 trace 能力；新增文档级粗筛只负责缩小候选 PDF，不应该重写成熟链路。
- 需要明确一个降级策略：如果文档级粗筛没有命中，应允许回退到旧的全量段落检索，避免 profile 抽取质量不足时直接损害召回率。

## 16. 结论

对当前项目和 AISumerCamp 数据集，最合适的演进方向不是推翻现有段落级 Hybrid Search，而是在它前面加一层“文档画像驱动的 PDF 粗筛”。

推荐落地方式：

- 用 MinerU 首页/目录 + Markdown 首页 + 缓存目录名/文件名 + 规则/LLM 兜底，生成 `doc_profile`
- 对 `doc_profile` 建文档级向量索引
- 查询时先找相关 PDF，再把现有段落级 `Dense + BM25 + RRF + Rerank` 限定在这些 PDF 内执行

这样可以用较小改动获得更符合金融研报场景的检索行为，同时保留后续扩展到句子级精筛、文档级 BM25、结构化过滤 DSL 的空间。
