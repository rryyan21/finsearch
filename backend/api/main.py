from fastapi import FastAPI, Query

from backend.indexing.bm25 import BM25Search


app = FastAPI(
    title="FinSearch API",
    description="Search SEC filings using BM25 ranking.",
    version="0.1.0",
)

engine = BM25Search()


def make_snippet(text: str, max_chars: int = 500):
    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


@app.get("/")
def root():
    return {
        "name": "FinSearch",
        "status": "running"
    }


@app.get("/search")
def search(
    q: str = Query(..., min_length=1),
    top_k: int = Query(10, ge=1, le=50),
):
    results = engine.search(
        query=q,
        top_k=top_k
    )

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
                "snippet": make_snippet(result["text"])
            }
        )

    return {
        "query": q,
        "count": len(cleaned_results),
        "results": cleaned_results
    }