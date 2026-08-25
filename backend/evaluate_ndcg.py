import json
import math
from pathlib import Path

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch
from backend.indexing.hybrid_search import HybridSearch


POOL_PATH = Path("data/evaluation/chunk_pool.json")
TOP_K = 10


def dcg(relevances):
    score = 0.0

    for rank, relevance in enumerate(relevances, start=1):
        gain = (2 ** relevance) - 1
        discount = math.log2(rank + 1)

        score += gain / discount

    return score


def ndcg(relevances):
    actual_dcg = dcg(relevances)

    ideal_relevances = sorted(
        relevances,
        reverse=True
    )

    ideal_dcg = dcg(ideal_relevances)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def build_label_lookup(pool):
    lookup = {}

    for query_item in pool:
        query = query_item["query"]

        lookup[query] = {}

        for candidate in query_item["candidates"]:
            lookup[query][candidate["chunk_id"]] = (
                candidate["relevance"]
            )

    return lookup


def evaluate_engine(
    name,
    engine,
    queries,
    label_lookup
):
    scores = []

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    for query in queries:
        results = engine.search(
            query=query,
            top_k=TOP_K
        )

        relevance_scores = []
        fully_labeled = True

        for result in results:
            label = label_lookup[
                query
            ].get(result["chunk_id"])

            if label is None:
                fully_labeled = False
                break

            relevance_scores.append(label)

        if not fully_labeled:
            print(
                f"{query}: skipped "
                f"(top {TOP_K} not fully labeled)"
            )
            continue

        query_ndcg = ndcg(relevance_scores)

        scores.append(query_ndcg)

        print()
        print(f"Query: {query}")
        print(f"Labels: {relevance_scores}")
        print(f"NDCG@{TOP_K}: {query_ndcg:.4f}")

    if not scores:
        print("\nNo fully labeled queries available.")
        return None

    mean_ndcg = sum(scores) / len(scores)

    print("\n" + "-" * 80)
    print(
        f"{name} Mean NDCG@{TOP_K}: "
        f"{mean_ndcg:.4f}"
    )

    print(
        f"Evaluated queries: {len(scores)}"
    )

    return mean_ndcg


def main():
    pool = json.loads(
        POOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    queries = [
        item["query"]
        for item in pool
    ]

    label_lookup = build_label_lookup(pool)

    labeled_count = sum(
        1
        for query_item in pool
        for candidate in query_item["candidates"]
        if candidate["relevance"] is not None
    )

    total_count = sum(
        len(query_item["candidates"])
        for query_item in pool
    )

    print(
        f"Labeled passages: "
        f"{labeled_count}/{total_count}"
    )

    bm25 = BM25Search()
    semantic = SemanticSearch()
    hybrid = HybridSearch()

    bm25_score = evaluate_engine(
        "BM25",
        bm25,
        queries,
        label_lookup
    )

    semantic_score = evaluate_engine(
        "Semantic",
        semantic,
        queries,
        label_lookup
    )

    hybrid_score = evaluate_engine(
        "Hybrid",
        hybrid,
        queries,
        label_lookup
    )

    print("\n" + "=" * 80)
    print("PRELIMINARY NDCG COMPARISON")
    print("=" * 80)

    if bm25_score is not None:
        print(
            f"BM25     NDCG@10: "
            f"{bm25_score:.4f}"
        )

    if semantic_score is not None:
        print(
            f"Semantic NDCG@10: "
            f"{semantic_score:.4f}"
        )

    if hybrid_score is not None:
        print(
            f"Hybrid   NDCG@10: "
            f"{hybrid_score:.4f}"
        )


if __name__ == "__main__":
    main()