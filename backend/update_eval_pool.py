import json
from pathlib import Path

from backend.indexing.hybrid_search import HybridSearch


POOL_PATH = Path("data/evaluation/chunk_pool.json")
TOP_K = 10


def main():
    pool = json.loads(
        POOL_PATH.read_text(encoding="utf-8")
    )

    engine = HybridSearch()

    added = 0

    for query_item in pool:
        query = query_item["query"]
        candidates = query_item["candidates"]

        existing = {
            candidate["chunk_id"]
            for candidate in candidates
        }

        results = engine.search(
            query=query,
            top_k=TOP_K
        )

        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id in existing:
                continue

            candidates.append(
                {
                    "chunk_id": chunk_id,
                    "ticker": result["ticker"],
                    "company_name": result["company_name"],
                    "form": result["form"],
                    "filing_date": result["filing_date"],
                    "accession_number": result["accession_number"],
                    "chunk_index": result["chunk_index"],
                    "text": result["text"],
                    "retrieved_by": [
                        {
                            "engine": "hybrid_70_30",
                            "rank": rank
                        }
                    ],
                    "relevance": None
                }
            )

            existing.add(chunk_id)
            added += 1

            print(
                f"Added: {query} | "
                f"{result['ticker']} | "
                f"rank {rank}"
            )

    POOL_PATH.write_text(
        json.dumps(pool, indent=2),
        encoding="utf-8"
    )

    total = sum(
        len(item["candidates"])
        for item in pool
    )

    labeled = sum(
        1
        for item in pool
        for candidate in item["candidates"]
        if candidate["relevance"] is not None
    )

    print()
    print(f"New candidates added: {added}")
    print(f"Total candidates: {total}")
    print(f"Labeled: {labeled}/{total}")


if __name__ == "__main__":
    main()