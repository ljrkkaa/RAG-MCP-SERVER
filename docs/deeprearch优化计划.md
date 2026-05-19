# 基于 Hierarchical-retrieval 分支与外部 RAG 资料的 RAG 性能提升研究

## 执行摘要

我先按你的要求通过已启用连接器做了覆盖式检查；当前唯一启用的连接器是 **GitHub**。随后我围绕 `ljrkkaa/RAG-MCP-SERVER` 的 `Hierarchical-retrieval` 分支，读取了 `results`、实验配置、训练/摄取/检索/索引代码、README、评估脚本、日志与分层检索设计文档，并补充查阅了原始论文/官方文档，以及你指定的 Datawhale 2025 夏令营与 `AISumerCamp_multiModal_RAG` 任务说明资料。Issue / PR 侧，GitHub connector 没有返回该仓库的可用命中，因此这部分我只标为“未检索到”，不把它当作不存在。  

核心结论很明确：**你当前最值得优先优化的，不是继续堆“更深的层级检索”，也不是马上做 Embedding/LLM 微调，而是先修好候选召回、元数据表达、稀疏检索延迟和多模态入索引这四个工程瓶颈。** 从仓库现有结果看，当前 branch 里检索上限最高的组合是 **E5-large hybrid**，其 `Recall@10=0.779661`、`MRR@10=0.547289`，优于 qwen3-embedding 0.6B 的 MinerU hybrid（`Recall@10=0.720339`、`MRR@10=0.537130`）。在同一 E5 candidate pool 上再接 **Qwen3-Reranker-0.6B** 后，`Recall@10` 不变，但 `MRR@10` 升到 `0.585334`，`Context Precision@10` 升到 `0.327119`。相比之下，同配置下的 hierarchical 只把 `Recall@10` 从 `0.720339` 提到 `0.728814`，却把 `MRR@10` 从 `0.532456` 拉低到 `0.515315`，总均延迟还从 `1018.078ms` 上升到 `1932.868ms`。fileciteturn54file0L3-L3 fileciteturn53file0L3-L3 fileciteturn55file0L3-L3 fileciteturn57file0L3-L3

为什么会这样，也很清楚。第一，**当前分层检索的实现方式是“dense-only 文档粗筛 + chunk 级 hard filter”**，不是文献里那种真正靠多粒度摘要/引用关系工作的层级 RAG；你自己的诊断文件也显示，`doc_recall@10` 已经到 `0.813559`，但最终 chunk 结果掉到 `0.728814`，并且有 `22` 个 `doc_stage_miss`、`18` 个 `doc_to_chunk_drop`、`8` 个 `filter_damage`，只救回了 `4` 个 flat miss。第二，`DocumentProfiler` 当前只把 `document_title / report_date / toc_keywords / abstract / key_metrics` 放进 profile 文本，还显式要求 LLM **不要抽公司名、股票代码和发布日期**；而设计文档里原本建议的 `company_name / stock_code / broker_name / report_type / rating` 等关键金融元数据，并没有真正进入现有 profile 主体。这就非常容易在“同公司多份报告”场景下把文档粗筛到错误 PDF。第三，`SparseRetriever` 会在查询时反复加载 BM25 索引；而一旦带 filter，它的 `_bm25_top_k_for_filters()` 会把 over-fetch 直接放大到 `num_docs`，这正好解释了为什么 hierarchical chunk stage 的延迟会明显高于 flat。fileciteturn58file0L3-L3 fileciteturn59file0L3-L3 fileciteturn33file0L3-L3 fileciteturn37file0L3-L3 fileciteturn29file0L3-L3 fileciteturn30file0L3-L3

我给你的优先级建议是这样的。**第一优先级**：用 E5-large hybrid 作为主检索底座，并把 hierarchical 从“硬裁剪”改成“带 metadata 的软约束/候选并集”；同时修掉 sparse 路径的过度 over-fetch 和 BM25 重载。**第二优先级**：把文档标题、公司名、日期、报告类型、章节标题、页码、表头/图注前缀化，做成 contextual chunks，再进入 embedding 与 BM25；这类“上下文化 chunk”做法在 Anthropic 的 Contextual Retrieval 里能显著降低检索失败率，而 LlamaIndex 的 metadata references 示例也说明，真正有用的递归检索，依赖的是“摘要/问题/父子引用”等 metadata，而不是简单地把第二阶段检索范围硬砍小。**第三优先级**：补齐图表/表格内容入索引，因为你当前 dataset 本来就是图文混排财报问答，任务本身要求文件名和页码可溯源，且基线 badcase 已经出现 `image_or_chart_parse_error=8`、`table_parse_error=4`；但当前实验配置里 `vision_llm.enabled=false`，等于多模态输入并没有真正转成可检索信号。fileciteturn53file0L3-L3 fileciteturn52file0L3-L3 fileciteturn60file0L3-L3 citeturn14view2turn14view3turn15view3turn12view0turn17view1 citeturn5view0turn17view0

一句话版建议是：**先把主路径收敛到 “E5-large hybrid → metadata/contextual retrieval → blended rerank → generation”，再决定 hierarchical 要不要保留；如果保留，也要改成“软过滤 + 元数据增强”的 hierarchy，而不是现在这种 dense-only doc stage + hard chunk filter。**fileciteturn54file0L3-L3 fileciteturn53file0L3-L3 fileciteturn57file0L3-L3

## 研究范围与证据边界

这次分析只围绕 **`ljrkkaa/RAG-MCP-SERVER`** 这一个仓库展开，重点覆盖了：`README.md`、`config/experiments/*.yaml`、`config/settings.yaml`、`src/core/query_engine/*`、`src/ingestion/*`、`src/observability/evaluation/*`、`scripts/*`、`results/*`，再结合外部原始论文/官方文档来解释为什么这些结果会出现。仓库 README 也把当前框架定位成一个“模块化 RAG MCP Server”，核心链路包括 Ingestion、Hybrid Search、Rerank、多模态 Image Captioning、评估与可观测性。fileciteturn47file0L3-L3

外部资料中，我只把两类内容纳入“主证据”：一类是原始论文/官方文档，例如 Lewis 等人的 RAG 论文、RAPTOR、Haystack metadata filtering、LlamaIndex recursive retriever、Anthropic contextual retrieval、MinerU 论文；另一类是你点名要求参考的中文资料，即 Datawhale 2025 夏令营 / `AISumerCamp_multiModal_RAG` 任务说明文章。这个 CSDN 文章说明，任务目标是对图文混排财报 PDF 做**可溯源多模态问答**，评分由“答案内容相似度 0.5 + 文件名匹配准确率 0.25 + 页码匹配准确率 0.25”组成，数据包括 `train.json`、`test.json` 和 `财报数据库.zip`。这点很重要，因为它意味着你的系统不只是“答得像”，还必须“找对文件、找对页码”。citeturn5view0

我还特别保留了一个证据边界：**目前仓库里的实验只能很有限地证明生成端结论。** 原因是 hierarchical 路径的 `generation_metrics.csv` 是 `generation_skipped`，E5 rerank 路径也只完成到 retrieval/rerank，没有对应的 end-to-end generation/judge 结果；因此凡是涉及“prompt 工程是不是主瓶颈”“层级检索的 retrieval 提升会不会自然变成 answer 提升”的结论，我都不会下过头，只会标为“待验证”。fileciteturn51file0L3-L3 fileciteturn45file0L3-L3

## 当前系统画像

下面这张表按**当前 branch 中可见的实验配置与代码**来整理；如果仓库没有明确给出，我会直接写“未指定/无数据”。表中的“当前主实验”以 `aisumercamp_qwen3e06b_mineru` 与 `aisumercamp_hierarchical_20260517_eval` 为主，另参考 `e5large` 与 `e5large_rerank` 结果。fileciteturn25file0L3-L3 fileciteturn27file0L3-L3 fileciteturn60file0L3-L3 fileciteturn32file0L3-L3 fileciteturn48file0L3-L3

| 维度 | 当前已知属性 | 备注 |
| --- | --- | --- |
| 生成模型类型 | 实验配置里为 `openai / gpt-4o` | 底层架构类型未指定；仓库默认 settings 不是本次实验主依据 |
| 文档级辅助 LLM | 可选 `ollama / qcwind/qwen3-8b-instruct-Q4-K-M` | 仅用于 `DocumentProfiler` 的 LLM fallback |
| 检索器类型 | chunk 级 `Dense + BM25 + RRF`；hierarchical 额外加一层 **doc-level dense** 粗筛 | rerank 为可选第二阶段 |
| 向量模型 | qwen 路径为 `qwen3-embedding:0.6b`；E5 路径为 `intfloat-multilingual-e5-large-instruct` | 两条实验线并存 |
| 向量维度 | `1024` | qwen / E5 两条线均为 1024 |
| 索引类型 | `Chroma` + `BM25 JSON` | hierarchical 额外有 `doc_collection=aisumercamp_docs` |
| 召回/检索阈值 | 未见 score threshold；主要靠 `top_k` 裁剪 | 例如 hierarchical eval 使用 `doc_top_k=10`、`dense_top_k=50`、`sparse_top_k=50`、`fusion_top_k=30`、`final_top_k=10` |
| chunk 策略 | qwen 路径：`semantic`，`chunk_size=1400`，`overlap=220`；E5 路径：`recursive`，`chunk_size=512`，`overlap=80` | 这是后面分析里的关键混杂因素 |
| 训练/微调数据量 | 模型微调数据量：未指定；评估样本量：`118`；索引 PDF 数：`132` | 仓库现有主线更像“索引/检索/评估”，不是 embedding/LLM 微调工程 |
| 硬件 | 局部可见：reranker 在 `cuda:0`；MinerU 默认 `CUDA_VISIBLE_DEVICES=1,3`；rerank 配置记录到 `0,1,3`；CPU 未指定 | 只能确认 GPU 可用性，不能确认完整机器规格 |
| 评估指标 | retrieval：`Recall@k / MRR@10 / nDCG@10 / Context Precision@10 / Context Recall@10 / latency`；generation：`EM / token_f1 / rouge_l / citation_correctness / answer_correctness / faithfulness / answer_relevancy` | 指标体系比较完整 |
| 运行延迟要求 | 未指定 | 只能根据已有实验时延反推 |
| 多模态输入 | **是**，数据源是图文混排财报 PDF，MinerU 解析开启了 `formula/table/image-analysis` | 但当前实验 `vision_llm.enabled=false`，所以图像 captioning 并未真正启用 |
| 是否使用分层检索 | **是**，但只在 hierarchical 实验里启用 | E5 基线路径不使用 hierarchy |

一个很重要的补充是：**当前最优的 E5 结果，并不能被简单解释为“只是 embedding 更强”。** 因为 E5 实验同时还换了 chunk 策略，从 qwen 路径的 `semantic 1400/220` 换成了 `recursive 512/80`。所以，现有证据只能确定“E5-large + 当前这套较小 chunk 配置”的**组合**表现最好；不能直接把全部收益都归给 embedding 模型本身。相反，hierarchical 对 flat 的影响，是在同一 qwen/MinerU 底座上比较出来的，那个结论是可以单独拿来用的。fileciteturn25file0L3-L3 fileciteturn27file0L3-L3 fileciteturn55file0L3-L3 fileciteturn54file0L3-L3 fileciteturn57file0L3-L3

## 实验结果与瓶颈定位

下表摘的是 branch 里最关键的一组实验数值。我特意只放“可直接拿来决策”的结果：一个 PdfLoader qwen 基线、一个 MinerU qwen 基线、同底座的 hierarchical/flat 对比、E5 best baseline，以及 E5 + Qwen rerank。表中数据来自仓库里的结果文件与评估 CSV。fileciteturn56file0L3-L3 fileciteturn55file0L3-L3 fileciteturn57file0L3-L3 fileciteturn54file0L3-L3 fileciteturn53file0L3-L3

| 实验 | 关键配置 | Recall@10 | MRR@10 | Context Precision@10 | 平均总时延 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen PdfLoader Hybrid | qwen3-embedding 0.6B + semantic 1400/220 | 0.711864 | 0.495134 | 0.314407 | 无数据 |
| Qwen MinerU Hybrid | qwen3-embedding 0.6B + semantic 1400/220 | 0.720339 | 0.537130 | 0.294068 | 920.85ms |
| Qwen Flat Hybrid | 与 hierarchical 同底座、不开 doc filter | 0.720339 | 0.532456 | 0.293220 | 1018.078ms |
| Qwen Hierarchical | doc dense + chunk hybrid hard filter | 0.728814 | 0.515315 | 0.316949 | 1932.868ms |
| E5 Hybrid | multilingual-e5-large + recursive 512/80 | 0.779661 | 0.547289 | 0.304237 | 940.79ms |
| E5 + Qwen3 Rerank | 上述 E5 candidate pool + Qwen3-Reranker-0.6B | 0.779661 | 0.585334 | 0.327119 | 1179.925ms |

第一层结论：**MinerU 值得保留，但“继续堆 hierarchy”目前不是最优主线。** qwen 路径上，MinerU hybrid 相比 PdfLoader hybrid 的 `Recall@10` 从 `0.711864` 升到 `0.720339`，`MRR@10` 从 `0.495134` 升到 `0.537130`；这说明更高质量的文档解析确实有帮助。可问题在于，hierarchical 并没有把这个方向继续放大：它只把 `Recall@10` 小幅抬到了 `0.728814`，但 `MRR@10` 反而从 flat 的 `0.532456` 掉到 `0.515315`，意味着“平均第一个正确文件的排序位置”变差了。fileciteturn56file0L3-L3 fileciteturn55file0L3-L3 fileciteturn57file0L3-L3

第二层结论：**目前最明确的主瓶颈是“同公司多报告混淆 + 第二阶段过滤伤 recall”，不是“没有 hierarchy”。** qwen MinerU 报告把 dense 与 hybrid 的高频失败都归在 `same_company_confusion`、`ranking_error`、`retrieval_miss` 上，其中 dense 有 `same_company_confusion=48`、`ranking_error=42`，hybrid 也还有 `same_company_confusion=39`、`ranking_error=28`。hierarchical 的诊断又进一步说明，这种混淆在加了 doc filter 后并没有根治：`doc_recall@10=0.813559` 已经不低，但最后 `chunk recall@10` 掉回 `0.728814`；诊断里累计出现 `22` 个 `doc_stage_miss`、`18` 个 `doc_to_chunk_drop`、`8` 个 `filter_damage`。用你仓库中的真实 badcase 看得更直观：在 `train-0024` 这个“广联达”样本里，flat top10 已经把 gold 文件排到第 2/3 位，但 hierarchical 的 doc stage 直接没把 gold 文档放进候选 top10，第二阶段自然无从救回。fileciteturn22file0L3-L3 fileciteturn58file0L3-L3 fileciteturn59file0L3-L3 fileciteturn46file0L3-L3

第三层结论：**doc stage 现在太“语义化”，不够“金融元数据化”。** 代码里，hierarchical 的 doc stage 通过 `_create_doc_retriever()` 创建的是**纯 dense retriever**；`DocumentProfiler` 生成的 profile 文本只有“报告标题、发布日期、目录关键词、摘要、高频指标”，并没有把 `company_name / stock_code / broker_name / report_type / rating` 等结构化字段真正拼进去；更关键的是，它给 LLM fallback 的 prompt 还专门写了“不要抽取公司名、股票代码或发布日期”。这套设计对于“同一家公司几十份研报”的金融集合来说，天然会削弱 filename/date/report-type 这些高判别度信号。反过来，Haystack 的 metadata filtering 文档明确建议在年报/公司文档场景里先用 `year/company` 等 metadata 缩小范围；Anthropic 也强调 BM25 对精确术语、唯一标识符特别有效。你的系统现在最缺的恰恰就是这部分信号。fileciteturn32file0L3-L3 fileciteturn33file0L3-L3 citeturn12view0turn14view1

第四层结论：**延迟问题不是抽象的，而是代码层面能直接定位到。** E5 路径里，dense 的平均吞吐对应 `Recall@10=0.618644`，而 hybrid 把效果抬到 `0.779661`，但检索平均时延也来到了 `940.79ms`；hierarchical 更夸张，总均时延 `1932.868ms`，几乎是 flat 的两倍。挖代码能看到两个明确原因：其一，`SparseRetriever._ensure_index_loaded()` 每次检索都会 `load()` BM25 JSON；其二，只要带 filters，`_bm25_top_k_for_filters()` 就会把 over-fetch 扩到 `num_docs`，也就是“过滤后反而查得更大更慢”。而 hierarchical evaluator 自己在 report 里也写明了，当前 sparse 路径是“BM25 over-fetch + post-filtering”。所以这里不是“层级本来就慢”，而是“当前稀疏实现方式让 hierarchy 额外变慢”。fileciteturn54file0L3-L3 fileciteturn53file0L3-L3 fileciteturn57file0L3-L3 fileciteturn30file0L3-L3 fileciteturn32file0L3-L3

第五层结论：**多模态信息还没有真正喂进检索。** Datawhale 任务本身就把“答案可能藏在表格单元格或图表特定区域”列为核心难点；MinerU 论文也正是为了解决复杂文档高精度提取问题。仓库的 pipeline 其实也支持 `ImageCaptioner`，README 里还把“多模态视觉处理（Image Captioning）”列为亮点。但当前主实验配置里 `vision_llm.enabled=false`，`chunk_refiner.use_llm=false`，`metadata_enricher.use_llm=false`；与之对应，baseline generation badcases 里已经出现了 `image_or_chart_parse_error=8`、`table_parse_error=4`、`context_noise=27`。这说明当前“多模态 PDF”虽然被 MinerU 预解析了，但图表/表格信息并没有系统地变成高质量检索特征。citeturn5view0turn17view0 fileciteturn35file0L3-L3 fileciteturn47file0L3-L3 fileciteturn60file0L3-L3 fileciteturn52file0L3-L3

最后一个不能忽略的点是：**生成端证据明显不够。** 现有 branch 里，只有 qwen PdfLoader 基线跑出了 generation 指标：`answer_exact_match=0.0`、`token_f1=0.415747`、`rouge_l=0.27618`、`citation_correctness=0.542373`、`faithfulness=4.161017`；同时 badcases 里有 `answer_format_error=4`、`generation_hallucination=4`。但 hierarchical 路径直接 `generation_skipped`。所以当前我能确认“生成端还有问题”，却不能确认“主要问题就是 prompt”，更不能确认“hierarchy 的 retrieval 改动已经成功转化成生成收益”。这个验证缺口必须补上。fileciteturn45file0L3-L3 fileciteturn52file0L3-L3 fileciteturn51file0L3-L3

## 优先级改进方案

先给你一张“当前配置 vs 建议配置”的总览表，后面再把每一项展开到可执行步骤。表格本身是我根据仓库配置、代码和实验结果整理的。fileciteturn25file0L3-L3 fileciteturn27file0L3-L3 fileciteturn33file0L3-L3 fileciteturn29file0L3-L3 fileciteturn30file0L3-L3 fileciteturn48file0L3-L3

| 维度 | 当前可见配置 | 建议下一轮配置 |
| --- | --- | --- |
| 主检索底座 | qwen3-embedding 0.6B + semantic 1400/220；E5-large 另有一条更强基线 | 以 **E5-large hybrid** 作为主底座，再做受控 ablation |
| 分层检索 | dense-only doc stage + hard chunk filter | 改成 **metadata-rich doc stage + soft filtering / candidate union** |
| 文档画像 | 只有 title/date/toc/abstract/key_metrics | 明确加入 `company_name / stock_code / broker_name / report_type / rating / year` |
| 稀疏检索 | 每次 reload BM25；带 filter 时 over-fetch 到 `num_docs` | mtime-cache + capped over-fetch + 尽量 pre-filter |
| rerank | 纯按 `rerank_score` 覆盖原排序 | 改成 **blended score**，按 SLA 在 Qwen/BGE 间切换 |
| chunk 文本 | 原文 chunk 为主，缺少上下文化前缀 | 增加 `公司/标题/章节/页码/图表题注` 前缀后再 embed + BM25 |
| 多模态 | MinerU 开启，vision caption 关闭 | 启用 caption / 表格摘要，把图表和表头真正入索引 |
| 评估闭环 | hierarchical / e5 路径生成没跑完 | retrieval 选型后必须补 generation/judge |

**优先级最高的动作，是把主检索底座切到 E5-large hybrid。**  
**问题描述**：当前最强结果已经不在 qwen3-embedding 0.6B 路径，而在 E5-large 路径。  
**根本原因**：仓库结果显示，E5 hybrid 的 `Recall@10=0.779661 / MRR@10=0.547289`，而 qwen MinerU hybrid 只有 `0.720339 / 0.537130`。这说明至少在当前 AISumerCamp 任务上，E5-large 这条 dense signal 组合得更好。fileciteturn54file0L3-L3 fileciteturn55file0L3-L3  
**具体步骤**：先不要马上改太多东西，直接把 E5-large 现有最佳配置复现成你的主 collection，然后再做单因素 ablation。你可以先沿用仓库已有的 E5 配置，再新建一个目标 collection，例如：

```yaml
# config/experiments/aisumercamp_e5large_main.yaml
embedding:
  provider: "ollama"
  model: "jeffh/intfloat-multilingual-e5-large-instruct:f16"
  dimensions: 1024

vector_store:
  provider: "chroma"
  persist_directory: "./data/db/chroma/aisumercamp_e5large_main"
  collection_name: "aisumercamp_e5large_main"

ingestion:
  chunk_size: 512
  chunk_overlap: 80
  splitter: "recursive"
  batch_size: 16
```

然后直接复用现有 ingestion 脚本：

```bash
COLLECTION=aisumercamp_e5large_main \
CONFIG_PATH=config/experiments/aisumercamp_e5large_main.yaml \
DATA_PATH=AISumerCamp_multiModal_RAG/datas/财报数据库 \
bash scripts/run_aisumercamp_qwen3e06b_mineru_ingestion.sh
```

**预期影响**：在不碰 hierarchy 的前提下，你最有把握拿到一轮基础 recall uplift。  
**风险与验证方法**：风险是“E5 的收益里混进了更小 chunk 的收益”。验证时必须做两组受控实验：一组只换 embedding、不换 chunk；一组只换 chunk、不换 embedding。否则你以后很难知道该继续投资 embedding 还是 chunking。fileciteturn27file0L3-L3 fileciteturn25file0L3-L3

**第二优先级，是把 hierarchical 从硬过滤改成 metadata-aware 的软约束。**  
**问题描述**：现在的 hierarchy 只能小幅抬高 Recall@10，却显著拖慢延迟，还伤害 MRR。  
**根本原因**：你的 doc stage 是 pure dense；`DocumentProfiler` 没有真正把 `company_name / report_type / stock_code` 放进 profile 主体；badcase 又集中在同公司多报告混淆。也就是说，现在 doc stage 并没有拿到最应该拿到的“金融判别字段”。同时第二阶段直接按 doc candidates 硬裁 chunk 搜索范围，导致`filter_damage`。fileciteturn32file0L3-L3 fileciteturn33file0L3-L3 fileciteturn59file0L3-L3 fileciteturn46file0L3-L3  
**具体步骤**：第一步不是“继续加层”，而是**补字段**。你可以直接照仓库设计文档里已经写过的方向，把 doc profile 扩成：

```python
profile_text = "\n".join([
    f"报告标题：{metadata['document_title']}",
    f"公司：{metadata['company_name']}",
    f"股票代码：{metadata['stock_code']}",
    f"机构：{metadata['broker_name']}",
    f"发布日期：{metadata['report_date']}",
    f"报告类型：{metadata['report_type']}",
    f"目录关键词：{metadata['toc_keywords']}",
    f"摘要：{metadata['abstract']}",
    f"高频指标：{metadata['key_metrics']}",
])
```

同时建议先把 hierarchical eval 的 `doc_top_k` 从 10 拉到 20，并给 flat 增加一个保底并集策略：如果 doc stage 分数差距不明显，或 top-N 文档高度集中在同一公司，就把 `flat top-5` 与 `hier filtered top-10` 做 union 后再重排，而不是硬裁掉全局候选。

```bash
python scripts/run_aisumercamp_hierarchical_eval.py \
  --config config/experiments/aisumercamp_e5large_main.yaml \
  --doc-collection aisumercamp_docs_e5_meta \
  --chunk-collection aisumercamp_e5large_main \
  --bm25-path data/db/bm25/aisumercamp_e5large_main/aisumercamp_e5large_main_bm25.json \
  --doc-top-k 20 \
  --dense-top-k 50 \
  --sparse-top-k 50 \
  --fusion-top-k 30 \
  --final-top-k 10 \
  --output-dir results/e5_hier_meta_eval
```

**预期影响**：这一步主要解决 `doc_stage_miss / filter_damage / same_company_confusion`。  
**风险与验证方法**：风险是 top-k 放大后延迟上升。验证指标不要只看总 Recall@10，要同时看 `doc_stage_miss`、`filter_damage`、`doc_to_chunk_drop` 是否下降；如果这三个数不掉，说明 hierarchy 只是更慢，没有更准。fileciteturn58file0L3-L3 fileciteturn59file0L3-L3

**第三优先级，是先把 sparse 路径的延迟 bug 修掉。**  
**问题描述**：hierarchical 总均时延接近 flat 的两倍，而且 hybrid 整体也明显慢于 dense-only。  
**根本原因**：`SparseRetriever` 每次查询都重载 BM25 索引；而一旦带 filters，`_bm25_top_k_for_filters()` 直接把 over-fetch 开到 `num_docs`。这会让“本来应该更小的 filtered retrieval”反而变成“更大的全局扫描”。fileciteturn30file0L3-L3 fileciteturn57file0L3-L3  
**具体步骤**：最低成本 patch 有两个。第一，给 BM25 加一个 mtime-cache，只在索引文件变更时 reload。第二，把 filter 场景的 top-k 设成**有上限的倍率 over-fetch**，不要再直接扫全量。例如：

```python
def _bm25_top_k_for_filters(self, collection: str, effective_top_k: int,
                            filters: dict[str, Any] | None) -> int:
    if not filters:
        return effective_top_k
    # 旧逻辑：return max(effective_top_k, num_docs)
    # 新逻辑：给过滤场景一个上限，先用 4x 做起点
    return min(max(effective_top_k * 4, effective_top_k), 300)
```

**预期影响**：这是最快能“又不改模型、又不改数据”拿到的时延收益。  
**风险与验证方法**：风险是 cap 太低会伤 recall。建议本地做三档 sweep：`3x / 4x / 6x`，在 Recall@10 下降不超过 `0.005` 的前提下取最低时延档。验证时要分别看 `avg_chunk_stage_latency_ms` 和 `avg_total_latency_ms`。fileciteturn57file0L3-L3

**第四优先级，是做 contextual chunks，而不是只纠结 chunk size。**  
**问题描述**：你现在已经能把 chunk 切出来，但这些 chunk 在检索时仍然“脱离所属文档和章节”，导致 context_noise 与同主题混淆。  
**根本原因**：当前 chunking 主要做的是“边界切分”，不是“上下文化”。而 Anthropic 的 Contextual Retrieval 明确展示了：把 chunk-specific context 前缀化后再做 embedding/BM25，可以明显降低检索失败率；LlamaIndex 的 recursive retriever 示例也说明，metadata references 这类“先检索小块，再回到大块语境”的做法，hit-rate 和 MRR 都会优于直接 raw chunk 检索。citeturn14view0turn14view2turn15view3  
**具体步骤**：别直接改生成 prompt，先改**入索引文本**。可以在 chunk metadata 里拼一个 `index_text`：

```python
index_text = "\n".join([
    f"公司：{chunk.metadata.get('company_name', '未明确')}",
    f"报告标题：{chunk.metadata.get('document_title', '未明确')}",
    f"发布日期：{chunk.metadata.get('report_date', '未明确')}",
    f"章节：{chunk.metadata.get('section_title', '未明确')}",
    f"页码：{chunk.metadata.get('page', '未指定')}",
    f"图表标题：{chunk.metadata.get('figure_title', '未指定')}",
    f"表格标题：{chunk.metadata.get('table_title', '未指定')}",
    f"正文：{chunk.text}",
])
```

embedding 和 BM25 都用 `index_text`，但 generation 仍然保留原始 `chunk.text`。另外，进入最终 top-k 前建议加一个 `per_doc_cap`，例如每个文件最多 2 个 chunk，避免上下文窗口被同一错误文档的重复片段吃满。  
**预期影响**：更大概率提升 `Context Precision@10` 和 generation 侧的 faithfulness。  
**风险与验证方法**：风险是 index text 变长、索引成本上升。验证时不要只看 Recall@10，重点看 `Context Precision@10`、`citation_correctness` 和 `badcases` 中的 `context_noise` 是否下降。fileciteturn52file0L3-L3 fileciteturn45file0L3-L3

**第五优先级，是把图表/表格内容真正转成检索特征。**  
**问题描述**：当前系统面对财报类问题时，仍存在明显的 `image_or_chart_parse_error` 和 `table_parse_error`。  
**根本原因**：任务数据本身就是图文混排 PDF；MinerU 是高精度结构化解析器没错，但你当前实验里 `vision_llm.enabled=false`，因此 pipeline 里的 `ImageCaptioner` 基本没有发挥作用。换句话说，解析出来的图/表还没有系统地进入 retrieval text。citeturn5view0turn17view0 fileciteturn35file0L3-L3 fileciteturn60file0L3-L3  
**具体步骤**：如果你能接受一点成本，最直接的办法就是在实验配置里把 vision caption 打开，并优先给“图表页、财务预测表、目录页”做 caption/summary：

```yaml
vision_llm:
  enabled: true
  provider: "openai"
  model: "gpt-4o"
  deployment_name: "gpt-4o"
  api_version: "2024-02-15-preview"
  max_image_size: 2048
```

如果暂时不想启用 vision API，也至少要从 MinerU 的 `content_list_v2.json` 中抽取 **表题、列头、行头、图注**，再拼进 chunk metadata。  
**预期影响**：优先改善那些“答案在图表、但检索只看正文”的样本。  
**风险与验证方法**：风险是成本和摄取时延增加。验证时建议单独切一套“图表类问题子集”做 A/B，而不是只看全量均值。fileciteturn43file0L3-L3 fileciteturn52file0L3-L3

**第六优先级，是把 rerank 从“纯覆盖排序”改成“融合排序”。**  
**问题描述**：E5 rerank 已经证明 reranker 能提升排序质量，但仍然有 `damaged@10`，而且 candidate pool 里其实还有没被充分吃到的 recall 空间。  
**根本原因**：`_run_rerank_group()` 现在是直接按 `rerank_score` 排序，完全覆盖原始 hybrid 分数；而 `rerank_metrics.csv` 又显示，E5 候选池的 `candidate_recall@30=0.915254`，`oracle_lift_room@10=0.135593`，说明候选池里还有 13.56 个百分点的理论空间，但当前 rerank 更擅长提升排序位置，不擅长把 recall 真正拉满。fileciteturn48file0L3-L3 fileciteturn53file0L3-L3  
**具体步骤**：建议改成 blended score，而不是 one-shot override。例如：

```python
def blend_score(orig_score: float, rerank_score: float,
                alpha: float = 0.35, beta: float = 0.65) -> float:
    return alpha * orig_score + beta * rerank_score

# reranked_items = sorted(scored, key=lambda item: item["rerank_score"], reverse=True)
reranked_items = sorted(
    scored,
    key=lambda item: blend_score(item["score"], item["rerank_score"]),
    reverse=True,
)
```

如果你追求绝对质量，优先保留 Qwen3 reranker；如果你有在线 SLA，`BAAI/bge-reranker-v2-m3` 也值得保留成一个“低时延档”，因为它的平均 rerank 时延更低。  
**预期影响**：有机会在不丢 recall 的情况下保留 MRR 提升，并减少 damaged cases。  
**风险与验证方法**：风险是权重难调。验证时至少同时看 `MRR@10`、`rescued@10`、`damaged@10` 和 `total_avg_latency_ms` 四个指标，不要只看单点 recall。fileciteturn53file0L3-L3 fileciteturn39file0L3-L3

**第七优先级，是把 generation 评估补齐，再决定要不要微调。**  
**问题描述**：现在很多“提示工程/生成质量”的讨论都还停留在猜测。  
**根本原因**：hierarchical 路径和 E5 rerank 路径的 generation 并没有跑起来；只有 qwen PdfLoader 基线有 generation 结果。fileciteturn51file0L3-L3 fileciteturn45file0L3-L3  
**具体步骤**：下一轮实验不要一上来就做 embedding/LLM 微调，先把 best retrieval config 接到 generation/judge 上，至少比较这四个指标：`citation_correctness / answer_correctness / faithfulness / answer_relevancy`。  
**预期影响**：避免你把大量时间花在“检索已经解决、但生成没证实”的方向上。  
**风险与验证方法**：风险只有实验成本；收益是能避免盲调。我的建议是把它设成上线前的硬门槛，而不是可选项。fileciteturn45file0L3-L3

## 流程改造图

下面这张图不是“另起炉灶”，而是在你当前仓库结构上做最小破坏的改造方案。它保留了现有 Hybrid Search、Rerank、MCP 与评估链路，只把当前最伤性能的地方替换掉：doc stage 不再纯 dense + hard filter，而是转成 metadata-aware candidate generation；chunk 不再裸文本入索引，而是 contextual text；rerank 不再纯覆盖，而是做 blended ranking。这个方向同时符合 Haystack 的 metadata filtering、Anthropic 的 contextual retrieval，以及 LlamaIndex / RAPTOR 在多粒度检索上的基本经验。citeturn12view0turn14view0turn15view3turn17view1

```mermaid
flowchart LR
    A[用户问题] --> B[Query Normalize + 公司/日期/报告类型线索抽取]
    B --> C[文档候选召回\nE5-large Dense + 文档元数据词法加权]
    C --> D{文档置信度高吗}
    D -- 是 --> E[候选文档内 Chunk Hybrid Search\nDense + BM25 + Contextual Text]
    D -- 否 --> F[全局 Flat Hybrid Recall Top-N]
    E --> G[候选并集去重\n限制单文档 chunk 数]
    F --> G
    G --> H[Blended Rerank\nQwen3-Reranker 或 BGE]
    H --> I[Top-K 上下文]
    I --> J[LLM 生成]
    J --> K[答案 + 文件名/页码引用]
```

## 主要来源

本次报告最主要的依据，是以下这些仓库文件与外部原始资料；我把它们按“仓库内主证据”和“外部主证据”拆开列，方便你后续自己复查。

- **仓库内主证据**：`results/qwen306b/aisumercamp_hierarchical_20260517_eval/*`、`results/qwen306b/aisumercamp_qwen3e06b_eval/*`、`results/qwen306b/aisumercamp_qwen3e06b_mineru_eval/*`、`results/e5large/*`、`results/e5large_rerank/*`、`config/experiments/*.yaml`、`src/core/query_engine/hierarchical_search.py`、`hybrid_search.py`、`sparse_retriever.py`、`src/ingestion/transform/document_profiler.py`、`src/ingestion/pipeline.py`、`src/observability/evaluation/aisumercamp_hierarchical_eval.py`、`scripts/run_aisumercamp_*`、`README.md`。fileciteturn47file0L3-L3 fileciteturn52file0L3-L3 fileciteturn55file0L3-L3 fileciteturn57file0L3-L3 fileciteturn58file0L3-L3 fileciteturn59file0L3-L3 fileciteturn54file0L3-L3 fileciteturn53file0L3-L3

- **RAG 原始论文**：Lewis 等人的 *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*。它给了 RAG 的基本目标：把 parametric memory 和 non-parametric memory 结合起来，同时提升 factuality 与 provenance。citeturn18view0turn18view2

- **层级/递归检索原始资料**：Sarthi 等人的 *RAPTOR* 与 LlamaIndex 官方 recursive retriever 文档。前者说明真正有效的层级检索依赖“递归摘要树”；后者直接展示了 metadata references／chunk references 比 raw node baseline 有更高的 hit-rate 和 MRR。citeturn17view1turn15view3

- **metadata/filtering 官方资料**：Haystack 的 metadata filtering 文档，明确建议在公司/年份等结构化条件上先裁剪检索范围，以减少 retriever 工作量并提高相关性。citeturn12view0

- **chunk 上下文化官方资料**：Anthropic 的 Contextual Retrieval。它直接把“chunk-specific context + BM25 + rerank”说明成一个完整方案，并量化了对 retrieval failure rate 的改善。citeturn14view0turn14view2turn14view3

- **文档解析原始资料**：MinerU 技术报告。它支持你继续坚持 MinerU 路线，而不是退回普通 PDF 文本抽取。citeturn17view0

- **中文任务资料**：你指定的 Datawhale 2025 夏令营 / `AISumerCamp_multiModal_RAG` 文章。我只把它用于说明任务目标、评分方式、数据组成和夏令营建议，不拿它替代原始论文或仓库证据。citeturn5view0