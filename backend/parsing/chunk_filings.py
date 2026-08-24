import json
from pathlib import Path

METADATA_PATH = Path("data/processed/metadata.json")
CHUNKS_PATH = Path("data/processed/chunks.jsonl")

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def chunk_text(text: str):
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = start + CHUNK_SIZE
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def build_chunks():
    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    total_chunks = 0

    with CHUNKS_PATH.open("w", encoding="utf-8") as output_file:

        for filing in metadata:
            path = Path(filing["processed_path"])

            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            chunks = chunk_text(text)

            for chunk_index, chunk in enumerate(chunks):
                record = {
                    "chunk_id": f"{filing['ticker']}_{filing['accession_number']}_{chunk_index}",
                    "ticker": filing["ticker"],
                    "form": filing["form"],
                    "accession_number": filing["accession_number"],
                    "chunk_index": chunk_index,
                    "text": chunk
                }

                output_file.write(
                    json.dumps(record) + "\n"
                )

                total_chunks += 1

            print(
                f"{filing['ticker']} {filing['form']} -> {len(chunks)} chunks"
            )

    print(f"\nCreated {total_chunks} searchable chunks.")
    print(f"Saved to {CHUNKS_PATH}")


if __name__ == "__main__":
    build_chunks()