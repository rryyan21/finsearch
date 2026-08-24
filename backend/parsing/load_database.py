import json
import sqlite3
from pathlib import Path

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DB_PATH = Path("data/processed/finsearch.db")


def create_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        DROP TABLE IF EXISTS chunks
    """)

    cursor.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_id TEXT UNIQUE NOT NULL,
            ticker TEXT NOT NULL,
            form TEXT NOT NULL,
            accession_number TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE INDEX idx_ticker
        ON chunks(ticker)
    """)

    cursor.execute("""
        CREATE INDEX idx_form
        ON chunks(form)
    """)

    conn.commit()

    count = 0
    batch = []

    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            batch.append(
                (
                    record["chunk_id"],
                    record["ticker"],
                    record["form"],
                    record["accession_number"],
                    record["chunk_index"],
                    record["text"],
                )
            )

            if len(batch) >= 1000:
                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        ticker,
                        form,
                        accession_number,
                        chunk_index,
                        text
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )

                count += len(batch)
                batch = []

        if batch:
            cursor.executemany(
                """
                INSERT INTO chunks (
                    chunk_id,
                    ticker,
                    form,
                    accession_number,
                    chunk_index,
                    text
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                batch,
            )

            count += len(batch)

    conn.commit()
    conn.close()

    print(f"Inserted {count} chunks into {DB_PATH}")


if __name__ == "__main__":
    create_database()