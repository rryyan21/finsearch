from backend.indexing.bm25 import BM25Search


QUERIES = [
    "AI infrastructure spending",
    "cybersecurity risk",
    "supply chain risk in China",
    "data center investment",
    "advertising revenue",
    "interest rate exposure",
    "semiconductor demand",
    "capital expenditures",
]


def main():
    engine = BM25Search()

    for query in QUERIES:
        print("\n" + "=" * 100)
        print(f"QUERY: {query}")
        print("=" * 100)

        results = engine.search(query, top_k=5)

        for i, result in enumerate(results, start=1):
            snippet = result["text"][:300].replace("\n", " ")

            print(
                f"\n{i}. "
                f"{result['ticker']} | "
                f"{result['form']} | "
                f"{result['filing_date']} | "
                f"score={result['score']}"
            )

            print(snippet + "...")


if __name__ == "__main__":
    main()