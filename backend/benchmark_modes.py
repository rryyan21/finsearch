import statistics
import time

from backend.indexing.bm25 import BM25Search
from backend.indexing.semantic_search import SemanticSearch
from backend.indexing.hybrid_search import HybridSearch


QUERIES = [
    "AI infrastructure spending",
    "cybersecurity risk",
    "supply chain risk in China",
    "data center investment",
    "advertising revenue",
    "interest rate exposure",
    "semiconductor demand",
    "capital expenditures",
    "cloud computing revenue",
    "AI regulatory risk",
]

RUNS_PER_QUERY = 3


def percentile(values, percentile_value):
    values = sorted(values)

    index = int(
        round(
            (percentile_value / 100)
            * (len(values) - 1)
        )
    )

    return values[index]


def benchmark_engine(name, engine):
    latencies = []

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    # Warm-up
    engine.search(
        query="AI infrastructure spending",
        top_k=10
    )

    for query in QUERIES:
        query_latencies = []

        for _ in range(RUNS_PER_QUERY):
            start = time.perf_counter()

            engine.search(
                query=query,
                top_k=10
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            query_latencies.append(
                elapsed_ms
            )

            latencies.append(
                elapsed_ms
            )

        avg_query_latency = statistics.mean(
            query_latencies
        )

        print(
            f"{query}: "
            f"{avg_query_latency:.2f} ms"
        )

    average = statistics.mean(latencies)
    median = statistics.median(latencies)
    p95 = percentile(latencies, 95)

    print("\nResults")
    print(
        f"Average latency: "
        f"{average:.2f} ms"
    )
    print(
        f"P50 latency: "
        f"{median:.2f} ms"
    )
    print(
        f"P95 latency: "
        f"{p95:.2f} ms"
    )

    return {
        "average": average,
        "p50": median,
        "p95": p95,
    }


def main():
    print("Loading engines...")

    bm25 = BM25Search()
    semantic = SemanticSearch()

    hybrid = HybridSearch(
        bm25_engine=bm25,
        semantic_engine=semantic
    )

    bm25_metrics = benchmark_engine(
        "BM25",
        bm25
    )

    semantic_metrics = benchmark_engine(
        "Semantic",
        semantic
    )

    hybrid_metrics = benchmark_engine(
        "Hybrid",
        hybrid
    )

    print("\n" + "=" * 80)
    print("FINAL LATENCY COMPARISON")
    print("=" * 80)

    print(
        f"BM25     | "
        f"avg={bm25_metrics['average']:.2f} ms | "
        f"p50={bm25_metrics['p50']:.2f} ms | "
        f"p95={bm25_metrics['p95']:.2f} ms"
    )

    print(
        f"Semantic | "
        f"avg={semantic_metrics['average']:.2f} ms | "
        f"p50={semantic_metrics['p50']:.2f} ms | "
        f"p95={semantic_metrics['p95']:.2f} ms"
    )

    print(
        f"Hybrid   | "
        f"avg={hybrid_metrics['average']:.2f} ms | "
        f"p50={hybrid_metrics['p50']:.2f} ms | "
        f"p95={hybrid_metrics['p95']:.2f} ms"
    )


if __name__ == "__main__":
    main()