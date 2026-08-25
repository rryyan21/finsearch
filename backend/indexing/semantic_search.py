import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DB_PATH = Path("data/processed/finsearch.db")
VECTOR_INDEX_PATH = Path("data/processed/vector_index.faiss")
VECTOR_METADATA_PATH = Path("data/processed/vector_metadata.json")
METADATA_PATH = Path("data/processed/metadata.json")

MODEL_NAME = "all-MiniLM-L6-v2"


class SemanticSearch:
    def __init__(self):
        print("Loading semantic search index...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.index = faiss.read_index(
            str(VECTOR_INDEX_PATH)
        )

        with VECTOR_METADATA_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:
            self.vector_metadata = json.load(file)

        with METADATA_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:
            metadata_records = json.load(file)

        self.filing_metadata = {
            record["accession_number"]: record
            for record in metadata_records
        }

        print(
            f"Semantic index loaded with "
            f"{self.index.ntotal} vectors."
        )

    def search(self, query: str, top_k: int = 10):
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        return self.get_documents(
            indices[0],
            scores[0]
        )

    def get_documents(self, indices, scores):
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        results = []

        for vector_index, score in zip(
            indices,
            scores
        ):
            if vector_index < 0:
                continue

            vector_info = self.vector_metadata[
                int(vector_index)
            ]

            doc_id = vector_info["doc_id"]

            row = cursor.execute(
                """
                SELECT
                    chunk_id,
                    ticker,
                    form,
                    accession_number,
                    chunk_index,
                    text
                FROM chunks
                WHERE id = ?
                """,
                (doc_id,)
            ).fetchone()

            if row is None:
                continue

            accession_number = row[3]

            filing_info = self.filing_metadata.get(
                accession_number,
                {}
            )

            results.append(
                {
                    "score": round(float(score), 4),
                    "chunk_id": row[0],
                    "ticker": row[1],
                    "company_name": filing_info.get(
                        "company_name"
                    ),
                    "form": row[2],
                    "filing_date": filing_info.get(
                        "filing_date"
                    ),
                    "accession_number": accession_number,
                    "source_url": filing_info.get(
                        "source_url"
                    ),
                    "chunk_index": row[4],
                    "text": row[5],
                }
            )

        conn.close()

        return results


if __name__ == "__main__":
    engine = SemanticSearch()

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