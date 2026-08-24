import json
import sqlite3
import time
from pathlib import Path

from backend.indexing.bm25 import BM25Search


DB_PATH = Path("data/processed/finsearch.db")
METADATA_PATH = Path("data/processed/metadata.json")


def get_dataset_stats():
    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    chunk_count = cursor.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()[0]

    company_count = cursor.execute(
        "SELECT COUNT(DISTINCT ticker) FROM chunks"
    ).fetchone()[0]

    conn.close()

    return {
        "filings": len(metadata),
        "chunks": chunk_count,
        "companies": company_count,
    }


def benchmark_queries(engine):
    queries = [
        "AI infrastructure spending",
        "cybersecurity risk",
        "supply chain risk in China",
        "data center investment",
        "advertising revenue",
        "interest rate exposure",
        "semiconductor demand",
        "regulatory risk",
        "capital expenditures",
        "cloud computing revenue",
    ]

    latencies = []

    for query in queries:
        start = time.perf_counter()

        engine.search(query, top_k=10)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed_ms)

        print(
            f"{query}: {elapsed_ms:.2f} ms"
        )

    latencies.sort()

    avg_latency = sum(latencies) / len(latencies)

    p50 = latencies[len(latencies) // 2]

    p95_index = min(
        int(len(latencies) * 0.95),
        len(latencies) - 1
    )

    p95 = latencies[p95_index]

    return {
        "average_ms": avg_latency,
        "p50_ms": p50,
        "p95_ms": p95,
    }


if __name__ == "__main__":
    stats = get_dataset_stats()

    print("Dataset")
    print(f"Companies: {stats['companies']}")
    print(f"Filings: {stats['filings']}")
    print(f"Searchable chunks: {stats['chunks']}")

    print("\nLoading search engine...")

    load_start = time.perf_counter()

    engine = BM25Search()

    load_time = time.perf_counter() - load_start

    print(
        f"Index load time: {load_time:.2f} seconds"
    )

    print("\nQuery benchmark")

    latency = benchmark_queries(engine)

    print("\nResults")
    print(
        f"Average query latency: "
        f"{latency['average_ms']:.2f} ms"
    )
    print(
        f"P50 query latency: "
        f"{latency['p50_ms']:.2f} ms"
    )
    print(
        f"P95 query latency: "
        f"{latency['p95_ms']:.2f} ms"
    )