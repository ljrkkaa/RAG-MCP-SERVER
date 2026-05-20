# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report

- Index status: `valid`
- Chroma vector count: `5810`
- BM25 num_docs: `5845`
- Indexed PDF count: `132`

## Retrieval Metrics

- A06B-Q0 (dense): R@10=0.584746, MRR@10=0.410472
- A06B-Q1 (hybrid): R@10=0.720339, MRR@10=0.541953

## Generation Metrics

- A06B-G1: `generation_skipped`

## Bad Cases

- ranking_error: 41
- retrieval_miss: 41

## Recommendation

Filename Recall@10 低于 0.75，建议先优化检索或 PDF 解析。
