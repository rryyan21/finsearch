import json
from pathlib import Path


INDEX_PATH = Path("data/processed/inverted_index.json")
STATS_PATH = Path("data/processed/index_stats.json")
TERM_STATS_PATH = Path("data/processed/term_stats.json")


def build_term_stats():
    print("Loading inverted index...")

    with INDEX_PATH.open("r", encoding="utf-8") as file:
        inverted_index = json.load(file)

    print("Loading document statistics...")

    with STATS_PATH.open("r", encoding="utf-8") as file:
        index_stats = json.load(file)

    term_stats = {}

    for term, postings in inverted_index.items():
        term_stats[term] = {
            "df": len(postings)
        }

    with TERM_STATS_PATH.open("w", encoding="utf-8") as file:
        json.dump(term_stats, file)

    print(f"\nTotal documents: {index_stats['total_documents']}")
    print(
        f"Average document length: "
        f"{index_stats['average_document_length']:.2f}"
    )
    print(f"Terms with document frequencies: {len(term_stats)}")
    print(f"Saved term statistics to {TERM_STATS_PATH}")


if __name__ == "__main__":
    build_term_stats()