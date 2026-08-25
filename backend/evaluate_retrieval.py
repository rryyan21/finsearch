import json
from pathlib import Path

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch
from backend.indexing.hybrid_search import HybridSearch


EVAL_PATH = Path("data/evaluation/queries.json")
TOP_K = 5


def precision_at_k(results, relevant_tickers, k):
    results = results[:k]

    if not results:
        return 0.0

    relevant = 0

    for result in results:
        if result["ticker"] in relevant_tickers:
            relevant += 1

    return relevant / k


def reciprocal_rank(results, relevant_tickers):
    for rank, result in enumerate(results, start=1):
        if result["ticker"] in relevant_tickers:
            return 1.0 / rank

    return 0.0


def evaluate_engine(name, engine, queries):
    precisions = []
    reciprocal_ranks = []

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    for item in queries:
        query = item["query"]
        relevant_tickers = set(item["relevant_tickers"])

        results = engine.search(
            query=query,
            top_k=TOP_K
        )

        precision = precision_at_k(
            results,
            relevant_tickers,
            TOP_K
        )

        rr = reciprocal_rank(
            results,
            relevant_tickers
        )

        precisions.append(precision)
        reciprocal_ranks.append(rr)

        tickers = [
            result["ticker"]
            for result in results
        ]

        print(f"\nQuery: {query}")
        print(f"Results: {tickers}")
        print(f"Precision@{TOP_K}: {precision:.2f}")
        print(f"RR: {rr:.2f}")

    mean_precision = (
        sum(precisions) / len(precisions)
    )

    mrr = (
        sum(reciprocal_ranks)
        / len(reciprocal_ranks)
    )

    print("\n" + "-" * 80)
    print(
        f"{name} Mean Precision@{TOP_K}: "
        f"{mean_precision:.3f}"
    )
    print(
        f"{name} MRR: "
        f"{mrr:.3f}"
    )

    return {
        "precision": mean_precision,
        "mrr": mrr
    }


def main():
    queries = json.loads(
        EVAL_PATH.read_text(
            encoding="utf-8"
        )
    )

    print(
        f"Loaded {len(queries)} evaluation queries."
    )

    bm25 = BM25Search()
    semantic = SemanticSearch()
    hybrid = HybridSearch()

    bm25_metrics = evaluate_engine(
        "BM25",
        bm25,
        queries
    )

    semantic_metrics = evaluate_engine(
        "Semantic",
        semantic,
        queries
    )

    hybrid_metrics = evaluate_engine(
        "Hybrid",
        hybrid,
        queries
    )

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)

    print(
        f"BM25     | "
        f"P@5={bm25_metrics['precision']:.3f} | "
        f"MRR={bm25_metrics['mrr']:.3f}"
    )

    print(
        f"Semantic | "
        f"P@5={semantic_metrics['precision']:.3f} | "
        f"MRR={semantic_metrics['mrr']:.3f}"
    )

    print(
        f"Hybrid   | "
        f"P@5={hybrid_metrics['precision']:.3f} | "
        f"MRR={hybrid_metrics['mrr']:.3f}"
    )


if __name__ == "__main__":
    main()