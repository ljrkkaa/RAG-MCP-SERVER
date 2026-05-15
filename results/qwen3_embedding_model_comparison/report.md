# Qwen3 Embedding Model Comparison Report

## Index Validation

| Model | Status | Chroma Count | Dimension | BM25 Docs | Source PDFs | Errors |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| E06B | valid | 18799 | 1024 | 18390 | 135 |  |
| E4B | valid | 18824 | 2560 | 18403 | 135 |  |
| E8B | valid | 18905 | 4096 | 18480 | 135 |  |

## Retrieval Metrics

| Group | Queries | Recall@10 | MRR@10 | nDCG@10 | Context Precision | Avg Latency ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E06B-Q0 | 60 | 0.2167 | 0.2167 | 0.2167 | 0.1583 | 1970.4 |
| E06B-Q1 | 60 | 0.2167 | 0.1958 | 0.2010 | 0.1750 | 1970.4 |
| E4B-Q0 | 60 | 0.2833 | 0.2310 | 0.2437 | 0.1417 | 2015.5 |
| E4B-Q1 | 60 | 0.2333 | 0.1986 | 0.2070 | 0.1667 | 2015.5 |
| E8B-Q0 | 60 | 0.2667 | 0.2431 | 0.2488 | 0.1700 | 2063.4 |
| E8B-Q1 | 60 | 0.2667 | 0.2200 | 0.2312 | 0.1800 | 2063.4 |

## Skipped Groups

- `E06B-Q2`: reranker unavailable or disabled in config.
- `E4B-Q2`: reranker unavailable or disabled in config.
- `E8B-Q2`: reranker unavailable or disabled in config.

## Notes

- This run is read-only with respect to ingestion indexes.
- Metrics are document-level: a hit means the retrieved chunk source PDF basename matches `doc_id`.
- Index statuses: {'E06B': 'valid', 'E4B': 'valid', 'E8B': 'valid'}
