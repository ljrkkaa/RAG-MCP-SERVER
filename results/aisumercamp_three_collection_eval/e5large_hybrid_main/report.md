# AISumerCamp Qwen3-Embedding-0.6B Evaluation Report

- Index status: `valid`
- Chroma vector count: `6265`
- BM25 num_docs: `6264`
- Indexed PDF count: `132`

## Retrieval Metrics

- A06B-Q0 (dense): R@10=0.576271, MRR@10=0.429681
- A06B-Q1 (hybrid): R@10=0.762712, MRR@10=0.511199

## Generation Metrics

- A06B-G1: `generation_skipped`

## Bad Cases

- ranking_error: 55
- retrieval_miss: 23

## Recommendation

Hybrid RRF 相比 Dense 提升超过 3%，建议下一轮默认使用 Hybrid。
