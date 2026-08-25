import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch
from backend.indexing.hybrid_search import HybridSearch


app = FastAPI(
    title="FinSearch API",
    description=(
        "Search SEC filings using lexical, semantic, "
        "or hybrid retrieval."
    ),
    version="0.3.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


print("Loading search engines...")

bm25_engine = BM25Search()
semantic_engine = SemanticSearch()

hybrid_engine = HybridSearch(
    bm25_engine=bm25_engine,
    semantic_engine=semantic_engine,
)

print("All search engines loaded.")


def make_snippet(
    text: str,
    max_chars: int = 500
):
    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


@app.get("/")
def root():
    return {
        "name": "FinSearch",
        "status": "running",
        "search_modes": [
            "bm25",
            "semantic",
            "hybrid",
        ],
    }


@app.get("/search")
def search(
    q: str = Query(
        ...,
        min_length=1
    ),
    top_k: int = Query(
        10,
        ge=1,
        le=50
    ),
    mode: str = Query(
        "hybrid"
    ),
):
    mode = mode.lower()

    engines = {
        "bm25": bm25_engine,
        "semantic": semantic_engine,
        "hybrid": hybrid_engine,
    }

    if mode not in engines:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid mode. "
                "Use bm25, semantic, or hybrid."
            ),
        )

    engine = engines[mode]

    start = time.perf_counter()

    results = engine.search(
        query=q,
        top_k=top_k,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    cleaned_results = []

    for result in results:
        cleaned_results.append(
            {
                "ticker": result["ticker"],
                "company_name": result["company_name"],
                "form": result["form"],
                "filing_date": result["filing_date"],
                "accession_number": result["accession_number"],
                "source_url": result["source_url"],
                "chunk_index": result["chunk_index"],
                "score": result["score"],
                "snippet": make_snippet(
                    result["text"]
                ),
            }
        )

    return {
        "query": q,
        "mode": mode,
        "count": len(cleaned_results),
        "latency_ms": round(latency_ms, 2),
        "results": cleaned_results,
    }