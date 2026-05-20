# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report

- Index status: `valid`
- Chroma vector count: `6163`
- BM25 num_docs: `6163`
- Indexed PDF count: `131`

## Retrieval Metrics

- A06B-Q0 (dense): R@10=0.59322, MRR@10=0.439249
- A06B-Q1 (hybrid): R@10=0.762712, MRR@10=0.51932

## Generation Metrics

- A06B-G1: `generation_skipped`

## Bad Cases

- ranking_error: 54
- retrieval_miss: 22

## Recommendation

Hybrid RRF 相比 Dense 提升超过 3%，建议下一轮默认使用 Hybrid。
