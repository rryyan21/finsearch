# FinSearch

FinSearch is a financial document search engine for SEC filings.

It indexes tens of thousands of passages from public-company 10-K and 10-Q filings and supports three retrieval modes:

- BM25 lexical search
- Semantic vector search
- Hybrid BM25 + semantic retrieval

The system includes SEC ingestion, parsing, chunking, custom indexing, FAISS vector search, evaluation, a FastAPI backend, and a React frontend.

---

## Overview

FinSearch was built to explore how traditional information retrieval and semantic search perform on financial disclosures.

The pipeline:

1. Downloads SEC filings
2. Extracts and cleans filing text
3. Splits documents into overlapping passages
4. Builds a BM25 inverted index
5. Generates dense vector embeddings
6. Stores embeddings in FAISS
7. Retrieves results using lexical, semantic, or hybrid ranking
8. Evaluates ranking quality using graded relevance labels and NDCG@10
9. Serves results through a FastAPI API
10. Displays ranked results in a React frontend

---

## Dataset

Current corpus:

| Metric                 |        Value |
| ---------------------- | -----------: |
| Companies              |           50 |
| SEC filings            |          192 |
| Searchable passages    |       36,599 |
| Filing types           |   10-K, 10-Q |
| Embedding dimension    |          384 |
| Unique lexical terms   |       25,428 |
| Average passage length | 225.59 words |

The corpus includes companies across technology, finance, consumer, healthcare, energy, industrials, and telecommunications.

---

## Search Modes

### BM25

FinSearch implements BM25 lexical retrieval using a custom inverted index.

The index stores:

- document frequency
- term frequency
- document length
- posting lists
- corpus statistics

BM25 scoring uses:

```text
k1 = 1.5
b = 0.75
```
