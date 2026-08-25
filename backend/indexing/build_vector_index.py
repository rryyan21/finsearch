import json
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DB_PATH = Path("data/processed/finsearch.db")
VECTOR_INDEX_PATH = Path("data/processed/vector_index.faiss")
VECTOR_METADATA_PATH = Path("data/processed/vector_metadata.json")

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 128


def load_chunks():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    rows = cursor.execute(
        """
        SELECT
            id,
            chunk_id,
            ticker,
            form,
            accession_number,
            chunk_index,
            text
        FROM chunks
        ORDER BY id
        """
    ).fetchall()

    conn.close()

    return rows


def main():
    print("Loading chunks...")

    rows = load_chunks()

    print(f"Loaded {len(rows)} chunks.")

    texts = [row[6] for row in rows]

    metadata = [
        {
            "doc_id": row[0],
            "chunk_id": row[1],
            "ticker": row[2],
            "form": row[3],
            "accession_number": row[4],
            "chunk_index": row[5],
        }
        for row in rows
    ]

    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings...")

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    elapsed = time.perf_counter() - start

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    print(f"Embedding dimension: {dimension}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding time: {elapsed:.2f} seconds")

    print("Building FAISS index...")

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print(f"Vectors in index: {index.ntotal}")

    faiss.write_index(
        index,
        str(VECTOR_INDEX_PATH)
    )

    VECTOR_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print(f"Saved FAISS index to {VECTOR_INDEX_PATH}")
    print(f"Saved metadata to {VECTOR_METADATA_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()