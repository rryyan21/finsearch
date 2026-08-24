import argparse

from backend.indexing.bm25 import BM25Search


def print_results(results):
    if not results:
        print("No results found.")
        return

    for i, result in enumerate(results, start=1):
        print(
            f"\n{i}. {result['ticker']} | "
            f"{result['form']} | "
            f"score={result['score']}"
        )

        print(
            f"Accession: {result['accession_number']} | "
            f"Chunk: {result['chunk_index']}"
        )

        print()

        text = result["text"]

        if len(text) > 600:
            text = text[:600] + "..."

        print(text)
        print("-" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="Search SEC filings with FinSearch."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Search query"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of results to return"
    )

    args = parser.parse_args()

    engine = BM25Search()

    results = engine.search(
        query=args.query,
        top_k=args.top_k
    )

    print(f"\nQuery: {args.query}")
    print(f"Results: {len(results)}")

    print_results(results)


if __name__ == "__main__":
    main()