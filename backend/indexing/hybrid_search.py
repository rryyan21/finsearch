from collections import defaultdict

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch


RRF_K = 60

BM25_WEIGHT = 0.7
SEMANTIC_WEIGHT = 0.3


class HybridSearch:
    def __init__(
        self,
        bm25_engine=None,
        semantic_engine=None
    ):
        print("Loading hybrid search...")

        self.bm25 = (
            bm25_engine
            if bm25_engine is not None
            else BM25Search()
        )

        self.semantic = (
            semantic_engine
            if semantic_engine is not None
            else SemanticSearch()
        )

        print("Hybrid search loaded.")

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 50
    ):
        bm25_results = self.bm25.search(
            query=query,
            top_k=candidate_k
        )

        semantic_results = self.semantic.search(
            query=query,
            top_k=candidate_k
        )

        rrf_scores = defaultdict(float)
        documents = {}

        for rank, result in enumerate(
            bm25_results,
            start=1
        ):
            chunk_id = result["chunk_id"]

            rrf_scores[chunk_id] += (
                BM25_WEIGHT
                / (RRF_K + rank)
            )

            documents[chunk_id] = result

        for rank, result in enumerate(
            semantic_results,
            start=1
        ):
            chunk_id = result["chunk_id"]

            rrf_scores[chunk_id] += (
                SEMANTIC_WEIGHT
                / (RRF_K + rank)
            )

            documents[chunk_id] = result

        ranked_chunk_ids = sorted(
            rrf_scores,
            key=lambda chunk_id: rrf_scores[chunk_id],
            reverse=True
        )[:top_k]

        results = []

        for chunk_id in ranked_chunk_ids:
            result = documents[chunk_id].copy()

            result["score"] = round(
                rrf_scores[chunk_id],
                6
            )

            results.append(result)

        return results


if __name__ == "__main__":
    engine = HybridSearch()

    query = "AI infrastructure spending"

    print(f"\nQuery: {query}")
    print("Results:\n")

    results = engine.search(
        query=query,
        top_k=5
    )

    for i, result in enumerate(
        results,
        start=1
    ):
        print(
            f"{i}. "
            f"{result['ticker']} | "
            f"{result['form']} | "
            f"score={result['score']}"
        )

        print(
            f"Accession: "
            f"{result['accession_number']} | "
            f"Chunk: {result['chunk_index']}"
        )

        print()
        print(result["text"][:600])
        print("-" * 100)