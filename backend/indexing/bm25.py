import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from backend.indexing.tokenizer import tokenize


INDEX_PATH = Path("data/processed/inverted_index.json")
STATS_PATH = Path("data/processed/index_stats.json")
TERM_STATS_PATH = Path("data/processed/term_stats.json")
METADATA_PATH = Path("data/processed/metadata.json")
DB_PATH = Path("data/processed/finsearch.db")

K1 = 1.5
B = 0.75


class BM25Search:
    def __init__(self):
        print("Loading inverted index...")

        with INDEX_PATH.open("r", encoding="utf-8") as file:
            self.inverted_index = json.load(file)

        with STATS_PATH.open("r", encoding="utf-8") as file:
            self.index_stats = json.load(file)

        with TERM_STATS_PATH.open("r", encoding="utf-8") as file:
            self.term_stats = json.load(file)

        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata_records = json.load(file)

        self.metadata_lookup = {
            record["accession_number"]: record
            for record in metadata_records
        }

        self.total_documents = self.index_stats["total_documents"]
        self.avg_doc_length = self.index_stats["average_document_length"]
        self.document_lengths = self.index_stats["document_lengths"]

        print("BM25 index loaded.")

    def idf(self, term: str) -> float:
        term_info = self.term_stats.get(term)

        if not term_info:
            return 0.0

        df = term_info["df"]

        return math.log(
            1
            + (
                (self.total_documents - df + 0.5)
                / (df + 0.5)
            )
        )

    def search(self, query: str, top_k: int = 10):
        query_tokens = tokenize(query)

        scores = defaultdict(float)

        for term in query_tokens:
            postings = self.inverted_index.get(term)

            if not postings:
                continue

            idf_score = self.idf(term)

            for posting in postings:
                doc_id = posting["doc_id"]
                tf = posting["tf"]

                doc_length = self.document_lengths[str(doc_id)]

                numerator = tf * (K1 + 1)

                denominator = (
                    tf
                    + K1
                    * (
                        1
                        - B
                        + B
                        * (doc_length / self.avg_doc_length)
                    )
                )

                scores[doc_id] += (
                    idf_score
                    * (numerator / denominator)
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )[:top_k]

        return self.get_documents(ranked)

    def get_documents(self, ranked):
        if not ranked:
            return []

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        results = []

        for doc_id, score in ranked:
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

            metadata = self.metadata_lookup.get(
                accession_number,
                {}
            )

            results.append(
                {
                    "score": round(score, 4),
                    "chunk_id": row[0],
                    "ticker": row[1],
                    "company_name": metadata.get("company_name"),
                    "form": row[2],
                    "filing_date": metadata.get("filing_date"),
                    "accession_number": accession_number,
                    "source_url": metadata.get("source_url"),
                    "chunk_index": row[4],
                    "text": row[5],
                }
            )

        conn.close()

        return results


if __name__ == "__main__":
    engine = BM25Search()

    query = "AI infrastructure spending"

    print(f"\nQuery: {query}\n")

    results = engine.search(
        query=query,
        top_k=5
    )

    for i, result in enumerate(results, start=1):
        print(
            f"{i}. "
            f"{result['ticker']} | "
            f"{result['form']} | "
            f"{result['filing_date']} | "
            f"score={result['score']}"
        )

        print(result["text"][:500])
        print("-" * 100)