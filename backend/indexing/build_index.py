import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from backend.indexing.tokenizer import tokenize


DB_PATH = Path("data/processed/finsearch.db")
INDEX_PATH = Path("data/processed/inverted_index.json")
STATS_PATH = Path("data/processed/index_stats.json")


def build_index():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    rows = cursor.execute(
        """
        SELECT id, chunk_id, text
        FROM chunks
        """
    )

    inverted_index = defaultdict(list)

    document_lengths = {}
    total_document_length = 0
    total_documents = 0

    for row_id, chunk_id, text in rows:
        tokens = tokenize(text)

        document_length = len(tokens)

        document_lengths[str(row_id)] = document_length
        total_document_length += document_length
        total_documents += 1

        term_counts = Counter(tokens)

        for term, frequency in term_counts.items():
            inverted_index[term].append(
                {
                    "doc_id": row_id,
                    "tf": frequency
                }
            )

        if total_documents % 1000 == 0:
            print(f"Indexed {total_documents} chunks...")

    conn.close()

    average_document_length = (
        total_document_length / total_documents
        if total_documents > 0
        else 0
    )

    with INDEX_PATH.open("w", encoding="utf-8") as file:
        json.dump(inverted_index, file)

    stats = {
        "total_documents": total_documents,
        "average_document_length": average_document_length,
        "document_lengths": document_lengths
    }

    with STATS_PATH.open("w", encoding="utf-8") as file:
        json.dump(stats, file)

    print(f"\nIndexed {total_documents} chunks.")
    print(f"Unique terms: {len(inverted_index)}")
    print(
        f"Average document length: "
        f"{average_document_length:.2f} tokens"
    )
    print(f"Inverted index saved to {INDEX_PATH}")
    print(f"Index stats saved to {STATS_PATH}")


if __name__ == "__main__":
    build_index()