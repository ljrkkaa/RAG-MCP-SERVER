# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report

- Index status: `valid`
- Chroma vector count: `6163`
- BM25 num_docs: `6163`
- Indexed PDF count: `131`

## Retrieval Metrics

- A06B-Q0 (dense): R@10=0.779661, MRR@10=0.597239
- A06B-Q1 (hybrid): R@10=0.90678, MRR@10=0.733942

## Generation Metrics

- A06B-G1: `generation_skipped`

## Bad Cases

- ranking_error: 28
- retrieval_miss: 9

## Recommendation

Hybrid RRF 相比 Dense 提升超过 3%，建议下一轮默认使用 Hybrid。
