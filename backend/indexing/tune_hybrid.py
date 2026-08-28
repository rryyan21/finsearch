import json
import math
from pathlib import Path

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch
from backend.indexing.hybrid_search import HybridSearch


POOL_PATH = Path("data/evaluation/chunk_pool.json")
TOP_K = 10

# Grid to search. Add/remove values as you like.
RRF_K_GRID = [5, 10, 15, 20, 30, 60]
WEIGHT_GRID = [
    (0.7, 0.3),
    (0.6, 0.4),
    (0.5, 0.5),
    (0.4, 0.6),
    (0.3, 0.7),
]


def dcg(relevances):
    score = 0.0
    for rank, relevance in enumerate(relevances, start=1):
        gain = (2 ** relevance) - 1
        discount = math.log2(rank + 1)
        score += gain / discount
    return score


def ndcg(relevances):
    actual_dcg = dcg(relevances)
    ideal_dcg = dcg(sorted(relevances, reverse=True))
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def build_label_lookup(pool):
    lookup = {}
    for query_item in pool:
        query = query_item["query"]
        lookup[query] = {
            candidate["chunk_id"]: candidate["relevance"]
            for candidate in query_item["candidates"]
        }
    return lookup


def mean_ndcg_for_engine(engine, queries, label_lookup):
    scores = []

    for query in queries:
        results = engine.search(query=query, top_k=TOP_K)

        relevance_scores = []
        fully_labeled = True

        for result in results:
            label = label_lookup[query].get(result["chunk_id"])
            if label is None:
                fully_labeled = False
                break
            relevance_scores.append(label)

        if not fully_labeled:
            continue

        scores.append(ndcg(relevance_scores))

    if not scores:
        return None, 0

    return sum(scores) / len(scores), len(scores)


def main():
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    queries = [item["query"] for item in pool]
    label_lookup = build_label_lookup(pool)

    print("Loading base engines (BM25 + semantic) once...")
    bm25 = BM25Search()
    semantic = SemanticSearch()

    # Baselines for reference.
    bm25_score, bm25_n = mean_ndcg_for_engine(bm25, queries, label_lookup)
    semantic_score, semantic_n = mean_ndcg_for_engine(semantic, queries, label_lookup)

    print("\n" + "=" * 80)
    print("BASELINES")
    print("=" * 80)
    print(f"BM25     Mean NDCG@{TOP_K}: {bm25_score:.4f}  (n={bm25_n})")
    print(f"Semantic Mean NDCG@{TOP_K}: {semantic_score:.4f}  (n={semantic_n})")

    print("\n" + "=" * 80)
    print("GRID SEARCH: rrf_k x (bm25_weight, semantic_weight)")
    print("=" * 80)

    results_table = []

    for rrf_k in RRF_K_GRID:
        for bm25_weight, semantic_weight in WEIGHT_GRID:
            hybrid = HybridSearch(
                bm25_engine=bm25,
                semantic_engine=semantic,
                rrf_k=rrf_k,
                bm25_weight=bm25_weight,
                semantic_weight=semantic_weight,
            )

            mean_score, n = mean_ndcg_for_engine(hybrid, queries, label_lookup)

            print(
                f"rrf_k={rrf_k:>3} | "
                f"bm25_w={bm25_weight:.1f} sem_w={semantic_weight:.1f} | "
                f"NDCG@{TOP_K}={mean_score:.4f} (n={n})"
            )

            results_table.append((mean_score, rrf_k, bm25_weight, semantic_weight, n))

    results_table.sort(key=lambda row: row[0], reverse=True)

    print("\n" + "=" * 80)
    print("TOP 5 CONFIGS")
    print("=" * 80)

    for mean_score, rrf_k, bm25_weight, semantic_weight, n in results_table[:5]:
        improvement = (
            (mean_score - bm25_score) / bm25_score * 100
            if bm25_score
            else 0
        )
        print(
            f"rrf_k={rrf_k:>3} | bm25_w={bm25_weight:.1f} sem_w={semantic_weight:.1f} "
            f"| NDCG@{TOP_K}={mean_score:.4f} | vs BM25: {improvement:+.1f}% | n={n}"
        )

    best = results_table[0]
    print("\nBest config:")
    print(
        f"  rrf_k={best[1]}, bm25_weight={best[2]}, "
        f"semantic_weight={best[3]} -> NDCG@{TOP_K}={best[0]:.4f}"
    )


if __name__ == "__main__":
    main()