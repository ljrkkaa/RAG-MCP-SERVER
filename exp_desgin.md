# RAG 实验设计方案：基于 MMLongBench 的长上下文与多模态 RAG 评测

> 目标：在现有网络 RAG 实验仓库基础上，按照字节 RAG 的工程化设计标准，使用 MMLongBench 数据集设计一套可复现实验，用于验证不同数据处理、Embedding 模型、检索策略、重排策略、上下文构造与生成策略对 RAG 效果的影响。

---

## 1. 实验背景与目标

### 1.1 背景

现有网络 RAG 仓库已经具备完整的 RAG 工程链路，包括：

- PDF / Markdown 文档摄取
- Chunk 切分与 Metadata 增强
- Embedding 与向量入库
- BM25 + Dense Hybrid Search
- RRF 融合排序
- Reranker 精排
- MCP Server 工具接口
- Streamlit Dashboard
- Ragas + Custom 评估
- 全链路 Query / Ingestion Trace

这套能力适合作为实验基座。字节 RAG 实践标准强调：RAG 系统应从数据层、索引层、检索层、生成层、评估层、监控层进行分层设计，并围绕“质量优先、效率适配、成本可控”持续迭代。

MMLongBench 适合用来评估长上下文、多文档、多模态、跨文档信息整合与长文档问答能力。它的任务类型覆盖 Visual RAG、NIAH、Many-Shot ICL、Summarization、Long-Document VQA，并提供 8K 到 128K 的不同长度设置，因此适合验证 RAG 在长上下文场景下是否真的有效。

### 1.2 实验核心问题

本实验重点回答以下问题：

1. Semantic Chunk 的参数配置对 Recall、Faithfulness、答案准确率和成本的影响有多大？
2. Dense、Sparse、Hybrid、Hybrid + Rerank 哪种检索链路最适合 MMLongBench？
3. Embedding 模型应该如何选择？中文、英文、多语言、长文档、多模态描述检索分别使用什么模型？
4. 长文档 RAG 中应该检索多少上下文？Top-k、Rerank 阈值如何设置？
5. 对多模态数据，当前项目的 Image-to-Text 路线在多大程度上能支撑 MMLongBench 任务？

---

## 2. 实验总体设计

### 2.1 实验对象

实验对象为基于 MMLongBench 构建的 RAG 问答任务，优先选取以下子任务：


| 子任务            | 主要考察能力                           | 是否纳入第一阶段 |
| ------------------- | ---------------------------------------- | ------------------ |
| Long-Document VQA | 长文档视觉问答、跨页定位、图文信息融合 | 是               |
| Visual RAG        | 图文混合检索与问答                     | 是               |
| Summarization     | 长文档摘要、信息压缩                   | 是               |
| NIAH              | 长上下文 needle 定位能力               | 是               |
| Many-Shot ICL     | 多示例上下文利用能力                   | 第二阶段         |

第一阶段先聚焦“文档问答 + 图文检索 + 长文档摘要”，因为这三类任务最贴近真实 RAG 系统。

### 2.2 实验分层

按照字节 RAG 的分层标准，实验分为六层：

1. 数据层：MMLongBench 数据解析、图片转文本、文档结构保留、清洗与格式标准化。
2. 索引层：Semantic Chunk 配置、Embedding 模型、向量维度、索引构建、Metadata 设计。
3. 检索层：BM25、Dense、Hybrid、RRF、Rerank、Top-k、阈值过滤。
4. 生成层：Prompt 模板、引用来源、模型选择。
5. 评估层：检索指标、生成指标、任务准确率、成本与延迟指标。
6. 观测层：Trace、Bad Case 归因、实验版本记录、Dashboard 可视化。

## 4. Embedding 模型选择与实验设计

### 4.1 选择原则

Embedding 模型不直接只选“榜单最高”的一个，而是按任务特征分层选择：

1. 多语言能力：MMLongBench 可能涉及英文、中文或混合文本，优先选择多语言模型。
2. 长文本能力：长文档 Chunk 可能超过普通 512 token，优先选择支持长输入的模型。
3. 检索模式兼容：当前仓库支持 Hybrid Search，应优先选择能与 BM25、Sparse、Rerank 组合良好的模型。
4. 成本与部署：需要区分本地可复现模型和高性能 API 模型。
5. 可解释与可调参：实验需要可控变量，模型维度、max_length、normalize、instruction 都应显式记录。

### 4.2 候选模型池


| 模型                 | 类型                 |                维度 / 长度 | 优点                                                              | 风险                          | 实验定位           |
| ---------------------- | ---------------------- | ---------------------------: | ------------------------------------------------------------------- | ------------------------------- | -------------------- |
| BAAI/bge-m3          | 开源多语言 Embedding | 1024 dim，最长 8192 tokens | 同时支持 dense、sparse、multi-vector；适合 Hybrid RAG；本地可复现 | 模型较大，推理慢于 small 模型 | 主实验默认模型     |
| Qwen3-Embedding-0.6B | 开源多语言 Embedding |         1024 dim，最长 32K | 速度和效果平衡，支持 instruction-aware                            | 新模型，需验证本地部署稳定性  | 轻量高性能对照     |
| Qwen3-Embedding-4B   | 开源多语言 Embedding |         2560 dim，最长 32K | 长文本能力强，多语言效果好                                        | 存储和推理成本更高            | 高质量组           |
| Qwen3-Embedding-8B   | 开源多语言 Embedding |         4096 dim，最长 32K | 高性能上限组                                                      | 成本最高，索引体积大          | 上限探索，不作为默 |
|                      |                      |                            |                                                                   |                               |                    |

### 4.3 推荐默认选择

第一阶段默认选择：

```yaml
embedding:
  primary_model: BAAI/bge-m3
  embedding_dim: 1024
  max_length: 8192
  normalize_embeddings: true
  use_fp16: true
  output_modes:
    dense: true
    sparse: true
    colbert: false
```

选择理由：

- BGE-M3 是多语言、多粒度、多功能 Embedding 模型，能同时输出 dense、sparse、multi-vector 表征。
- 它支持最长 8192 tokens，适合长文档 Chunk 或图文 Caption 合并后的较长文本。
- 它能与当前仓库的 Hybrid Search 思路自然结合：Dense 负责语义召回，Sparse/BM25 负责关键词和专有名词匹配，Reranker 负责最终精排。
- 它可以本地部署，适合做可复现实验。

### 4.4 Embedding 对照实验

设计四组 Embedding 对照：


| 实验组 | Embedding                      | 检索方式        | 目的                     |
| -------- | -------------------------------- | ----------------- | -------------------------- |
| E0     | bge-small / bge-base           | Dense only      | 轻量 baseline            |
| E1     | BGE-M3 dense                   | Dense only      | 验证强语义模型效果       |
| E2     | BGE-M3 dense + BM25            | Hybrid + RRF    | 验证混合检索收益         |
| E3     | BGE-M3 dense + sparse + Rerank | Hybrid + Rerank | 验证完整链路上限         |
| E4     | Qwen3-Embedding-0.6B           | Dense / Hybrid  | 验证新模型性价比         |
| E5     | Qwen3-Embedding-4B             | Dense / Hybrid  | 验证长文本高质量模型收益 |

### 4.5 Embedding 评估指标

Embedding 模型单独评估以下指标：


| 指标                             | 说明                             |
| ---------------------------------- | ---------------------------------- |
| Recall@5 / Recall@10 / Recall@20 | 检索结果中是否包含 gold evidence |
| MRR@10                           | 正确证据排在越前越好             |
| nDCG@10                          | 排序质量                         |
| Context Precision                | 检索上下文中有用信息比例         |
| Context Recall                   | gold answer 所需信息是否被召回   |
| Index Size                       | 向量库体积                       |
| Embedding Latency                | 单文档 / 单 Chunk 编码耗时       |
| Query Latency                    | 查询向量化耗时                   |
| Cost per 1k Queries              | 每千次查询成本                   |

### 4.6 Embedding 维度与存储策略

如果使用 Qwen3-Embedding-4B / 8B，维度较高，建议增加降维实验：

```yaml
embedding_dimension_ablation:
  qwen3_embedding_4b:
    dims: [512, 1024, 1536, 2560]
  qwen3_embedding_8b:
    dims: [1024, 2048, 4096]
```

需要记录：

- Recall 是否下降
- Index Size 是否明显降低
- 查询 latency 是否改善
- 成本收益是否值得

默认生产候选建议：


| 场景               | 推荐模型                         |
| -------------------- | ---------------------------------- |
| 本地可复现实验默认 | BAAI/bge-m3                      |
| 低资源机器         | Qwen3-Embedding-0.6B 或 bge-base |
| 长文本质量优先     | Qwen3-Embedding-4B               |
| 追求上限           | Qwen3-Embedding-8B + Reranker    |
| API baseline       | text-embedding-3-large           |

---

## 5. 检索策略设计

### 5.1 Baseline 设计

至少设置以下 Baseline：


| Baseline        | 说明                                            |
| ----------------- | ------------------------------------------------- |
| BM25 Only       | 仅关键词检索                                    |
| Dense Only      | 仅向量检索                                      |
| Hybrid Search   | BM25 + Dense + RRF                              |
| Hybrid + Rerank | BM25 + Dense + RRF + Cross-Encoder / LLM Rerank |

### 5.2 推荐主链路

```text
Query
  -> Dense Retrieval Top-50
  -> BM25 Retrieval Top-50
  -> RRF Fusion Top-30
  -> Reranker Top-10
  -> Context Filter / Dedup / Merge
  -> LLM Generation
  -> Citation
```

### 5.3 Top-k 实验


| 参数                 | 取值           |
| ---------------------- | ---------------- |
| dense_top_k          | 20 / 50 / 100  |
| bm25_top_k           | 20 / 50 / 100  |
| rrf_top_k            | 10 / 30 / 50   |
| rerank_top_k         | 5 / 10 / 20    |
| final_context_chunks | 3 / 5 / 8 / 12 |

核心观察：

- Top-k 增大是否提升 Recall？
- Top-k 增大是否引入噪声，导致 Faithfulness 下降？
- final_context_chunks 从 5 增加到 12 是否真的提升答案质量？
- 长上下文模型是否能处理更多上下文，还是会被噪声干扰？

### 5.4 当前多模态处理策略

当前项目采用 Image-to-Text：

```text
Image Page / Chart / Table
  -> Vision Caption
  -> Caption + surrounding text
  -> Text Chunk
  -> Text Embedding
  -> Text Retrieval
```

---

## 7. 评估体系

### 7.1 检索评估


| 指标              | 目标                       |
| ------------------- | ---------------------------- |
| Recall@10         | 主实验 >= 90% 为目标       |
| Precision@10      | 越高越好，重点关注噪声控制 |
| MRR@10            | 衡量正确证据是否靠前       |
| nDCG@10           | 衡量排序质量               |
| Context Precision | 评估上下文是否干净         |
| Context Recall    | 评估是否召回足够证据       |

### 7.2 生成评估


| 指标              | 说明                     |
| ------------------- | -------------------------- |
| Exact Match / F1  | 对短答案任务使用         |
| ROUGE-L           | 对摘要任务使用           |
| Faithfulness      | 答案是否忠于检索上下文   |
| Answer Relevancy  | 是否回答了问题           |
| Citation Accuracy | 引用来源是否真的支持结论 |

### 7.3 效率与成本评估


| 指标              | 说明                               |
| ------------------- | ------------------------------------ |
| Ingestion Latency | 单文档解析、切分、Embedding 总耗时 |
| Query Latency     | 检索 + 重排 + 生成总耗时           |
| Embedding Cost    | 向量化成本                         |
| Generation Cost   | 生成成本                           |
| Index Size        | 向量库与稀疏索引体积               |
| Throughput        | QPS 或 batch 处理能力              |

---

## 8. 实验矩阵

### 8.1 第一阶段最小可行实验


| 编号 | Chunk    | Embedding  | Retrieval  | Rerank | 目的                  |
| ------ | ---------- | ------------ | ------------ | -------- | ----------------------- |
| A0   | Semantic | BGE-M3     | Dense      | 否     | Semantic baseline     |
| A1   | Semantic | BGE-M3     | Hybrid RRF | 否     | 混合检索收益          |
| A2   | Semantic | BGE-M3     | Hybrid RRF | 是     | Rerank 收益           |
| A3   | Semantic | BGE-M3     | Hybrid RRF | 是     | 完整链路              |
| A4   | Semantic | Qwen3-0.6B | Hybrid RRF | 是     | 新轻量模型对照        |
| A5   | Semantic | Qwen3-4B   | Hybrid RRF | 是     | 高质量 Embedding 对照 |

### 8.2 第二阶段扩展实验


| 方向     | 实验                                     |
| ---------- | ------------------------------------------ |
| 长上下文 | 8K / 16K / 32K / 64K / 128K 分桶评估     |
| Reranker | Cross-Encoder vs LLM Rerank vs 无 Rerank |
| Prompt   | 普通回答 vs 强引用回答                   |
| 成本     | 高性能模型 vs 轻量模型                   |

---

## 9. Bad Case 归因方案

每条失败样本记录以下信息：

```json
{
  "sample_id": "...",
  "question": "...",
  "gold_answer": "...",
  "pred_answer": "...",
  "failure_type": "retrieval_miss | rerank_error | context_noise | generation_hallucination | visual_parse_error | answer_format_error",
  "retrieved_chunks": ["..."],
  "gold_evidence_in_top_k": true,
  "notes": "..."
}
```

失败类型定义：


| 类型                     | 说明                     | 优化方向                             |
| -------------------------- | -------------------------- | -------------------------------------- |
| retrieval_miss           | gold evidence 没有被召回 | 调整 Chunk / Embedding / Hybrid 权重 |
| rerank_error             | 召回了但排序靠后         | 更换 Reranker / 增加特征             |
| context_noise            | 召回太多噪声             | 提高过滤阈值 / 压缩上下文            |
| generation_hallucination | 上下文有答案但模型编造   | 加强 Prompt / 引用约束               |
| visual_parse_error       | 图片或表格解析错误       | 改进 Caption                         |
| answer_format_error      | 答案正确但格式不匹配     | 优化输出模板                         |

---

## 10. 实施计划

### Week 1：数据接入与基线

- 下载并抽样 MMLongBench。
- 编写数据转换脚本。
- 跑通 No-RAG、BM25、Dense 三个 baseline。
- 建立统一日志格式。

### Week 2：Embedding 与 Semantic Chunk 实验

- 接入 BGE-M3。
- 接入 Qwen3-Embedding-0.6B / 4B。
- 调整 Semantic Chunk 的 `buffer_size`、`breakpoint_threshold_type`、`breakpoint_threshold_amount` 等参数。
- 输出第一版 Recall / MRR / Latency 报告。

### Week 3：Hybrid + Rerank

- 跑 BM25 + Dense + RRF。
- 增加 Reranker。
- 调参 Top-k 与 RRF 参数。
- 建立 Bad Case 集合。

### Week 4：生成与完整评估

- 接入 Prompt 模板与引用来源。
- 使用 Ragas + Custom 指标评估生成质量。
- 输出最终实验报告和优化建议。

---

## 11. 推荐最终方案

如果目标是“效果优先且本地可复现”，建议最终链路为：

```yaml
rag_experiment:
  dataset: MMLongBench
  data_pipeline:
    parser: PDF_or_image_to_markdown
    vision_strategy: image_to_text_caption
    chunking: semantic_dynamic
    metadata: page_section_modality_source

  embedding:
    model: BAAI/bge-m3
    dim: 1024
    max_length: 8192
    normalize: true
    use_fp16: true

  retrieval:
    dense_top_k: 50
    sparse_top_k: 50
    fusion: rrf
    fusion_top_k: 30

  rerank:
    enabled: true
    rerank_top_k: 10

  context:
    final_chunks: 5

  generation:
    answer_with_citation: true

  evaluation:
    retrieval_metrics:
      - recall@10
      - mrr@10
      - ndcg@10
      - context_precision
      - context_recall
    generation_metrics:
      - exact_match
      - f1
      - rouge_l
      - faithfulness
      - answer_relevancy
      - citation_accuracy
    system_metrics:
      - query_latency
      - index_size
      - cost_per_1k_queries
```

如果目标是“成本优先”，建议：

```yaml
embedding:
  model: Qwen3-Embedding-0.6B
retrieval:
  mode: hybrid_rrf
rerank:
  enabled: true
context:
  final_chunks: 3-5
```

如果目标是“质量上限探索”，建议：

```yaml
embedding:
  model: Qwen3-Embedding-4B 或 Qwen3-Embedding-8B
retrieval:
  mode: hybrid_rrf
rerank:
  enabled: true
  model: cross-encoder/ms-marco-MiniLM-L-6-v2 或 LLM reranker
context:
  final_chunks: 5-8
```

---

## 12. 预期结论

预期实验结果可能呈现以下趋势：

1. Semantic Chunk 是当前链路的唯一切分方案，参数调优预计会显著影响长文档问答和摘要任务效果。
2. Hybrid Search 会明显优于 Dense Only，因为 MMLongBench 中存在大量实体、数字、表格、页码和专有名词。
3. Rerank 会提升 Precision 和 Faithfulness，但会增加 latency。
4. BGE-M3 是第一阶段最稳妥的默认选择，因为它兼顾本地复现、多语言、长文本和 Hybrid 检索。
5. Qwen3-Embedding-0.6B 可能在成本和速度上有优势，适合作为部署候选。
6. Qwen3-Embedding-4B / 8B 更适合质量上限探索，但需要控制索引体积与推理成本。
7. Image-to-Text 足以支撑第一阶段 Visual RAG 实验，但在图表密集型样本上可能出现解析错误，需要单独归因。

---

## 13. 参考依据

- 字节 RAG 实践手册：用于抽取分层架构、数据处理、索引构建、检索策略、生成质量控制、评估与监控标准。
- 网络 RAG 仓库 `ljrkkaa/RAG-MCP-SERVER`：用于确定现有工程能力，包括 Ingestion Pipeline、Hybrid Search、RRF、Rerank、MCP Server、Dashboard、Evaluation 与 Observability。
- MMLongBench GitHub：用于确定数据集任务类型与长上下文评测设置。
- BGE-M3 官方文档与 Hugging Face Model Card：用于确定 BGE-M3 的多语言、多粒度、dense/sparse/multi-vector 能力。
- Qwen3 Embedding 官方博客与 Hugging Face Model Card：用于确定 Qwen3 Embedding 系列的模型规模、上下文长度、维度和多语言能力。
- Ragas 官方文档：用于确定 Context Precision、Context Recall、Faithfulness、Answer Relevancy 等 RAG 评估指标。
