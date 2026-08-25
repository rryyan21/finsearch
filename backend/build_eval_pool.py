import json
from pathlib import Path

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch
from backend.indexing.hybrid_search import HybridSearch


QUERY_PATH = Path("data/evaluation/queries.json")
OUTPUT_PATH = Path("data/evaluation/chunk_pool.json")

RESULTS_PER_ENGINE = 10


def main():
    queries = json.loads(
        QUERY_PATH.read_text(encoding="utf-8")
    )

    print(f"Loaded {len(queries)} queries.")

    bm25 = BM25Search()
    semantic = SemanticSearch()
    hybrid = HybridSearch()

    evaluation_pool = []

    for query_item in queries:
        query = query_item["query"]

        print(f"\nPooling: {query}")

        engine_results = {
            "bm25": bm25.search(
                query=query,
                top_k=RESULTS_PER_ENGINE
            ),
            "semantic": semantic.search(
                query=query,
                top_k=RESULTS_PER_ENGINE
            ),
            "hybrid": hybrid.search(
                query=query,
                top_k=RESULTS_PER_ENGINE
            ),
        }

        pooled = {}

        for engine_name, results in engine_results.items():
            for rank, result in enumerate(results, start=1):
                chunk_id = result["chunk_id"]

                if chunk_id not in pooled:
                    pooled[chunk_id] = {
                        "chunk_id": chunk_id,
                        "ticker": result["ticker"],
                        "company_name": result["company_name"],
                        "form": result["form"],
                        "filing_date": result["filing_date"],
                        "accession_number": result["accession_number"],
                        "chunk_index": result["chunk_index"],
                        "text": result["text"],
                        "retrieved_by": [],
                        "relevance": None,
                    }

                pooled[chunk_id]["retrieved_by"].append(
                    {
                        "engine": engine_name,
                        "rank": rank,
                    }
                )

        candidates = list(pooled.values())

        candidates.sort(
            key=lambda item: (
                min(
                    retrieval["rank"]
                    for retrieval in item["retrieved_by"]
                ),
                item["ticker"],
            )
        )

        evaluation_pool.append(
            {
                "query": query,
                "candidates": candidates,
            }
        )

        print(
            f"Unique candidates: {len(candidates)} "
            f"(max possible: {RESULTS_PER_ENGINE * 3})"
        )

    OUTPUT_PATH.write_text(
        json.dumps(
            evaluation_pool,
            indent=2
        ),
        encoding="utf-8"
    )

    total_candidates = sum(
        len(item["candidates"])
        for item in evaluation_pool
    )

    print("\nDone.")
    print(f"Queries: {len(evaluation_pool)}")
    print(f"Total candidates to label: {total_candidates}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()