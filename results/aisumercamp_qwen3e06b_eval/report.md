# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report

- Index status: `valid`
- Chroma vector count: `16365`
- BM25 num_docs: `16337`
- Indexed PDF count: `132`

## Retrieval Metrics

- A06B-Q0 (dense): R@10=0.669492, MRR@10=0.458949
- A06B-Q1 (hybrid): R@10=0.711864, MRR@10=0.495134

## Generation Metrics

- A06B-G1: `completed`

## Bad Cases

- answer_format_error: 4
- context_noise: 27
- generation_hallucination: 4
- image_or_chart_parse_error: 8
- ranking_error: 54
- retrieval_miss: 51
- table_parse_error: 4

## Recommendation

Filename Recall@10 低于 0.75，建议先优化检索或 PDF 解析。
