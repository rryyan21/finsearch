import json
from pathlib import Path


POOL_PATH = Path("data/evaluation/chunk_pool.json")


def save_pool(pool):
    POOL_PATH.write_text(
        json.dumps(pool, indent=2),
        encoding="utf-8"
    )


def display_candidate(query, candidate):
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    print(
        f"{candidate['ticker']} | "
        f"{candidate['form']} | "
        f"{candidate['filing_date']} | "
        f"chunk {candidate['chunk_index']}"
    )

    print()

    text = candidate["text"]

    if len(text) > 1200:
        text = text[:1200] + "..."

    print(text)

    print()
    print("Retrieved by:", candidate["retrieved_by"])
    print(
        f"Current relevance: "
        f"{candidate['relevance']}"
    )


def review_mode(pool):
    labeled = [
        (query_item["query"], candidate)
        for query_item in pool
        for candidate in query_item["candidates"]
        if candidate["relevance"] is not None
    ]

    print(f"\nReviewing {len(labeled)} labeled passages.")
    print("Enter 0/1/2 to change label.")
    print("Press Enter to keep current label.")
    print("q = save and quit.")

    for index, (query, candidate) in enumerate(
        labeled,
        start=1
    ):
        display_candidate(query, candidate)

        print(
            f"\nReview progress: "
            f"{index}/{len(labeled)}"
        )

        while True:
            value = input(
                "New label [0/1/2/Enter/q]: "
            ).strip().lower()

            if value == "":
                break

            if value in {"0", "1", "2"}:
                candidate["relevance"] = int(value)
                save_pool(pool)
                print("Updated.")
                break

            if value == "q":
                save_pool(pool)
                print("Progress saved.")
                return

            print("Invalid input.")

    save_pool(pool)
    print("Review complete.")


def label_mode(pool):
    total = sum(
        len(item["candidates"])
        for item in pool
    )

    labeled_count = sum(
        1
        for item in pool
        for candidate in item["candidates"]
        if candidate["relevance"] is not None
    )

    print(f"\nProgress: {labeled_count}/{total}")

    for query_item in pool:
        query = query_item["query"]

        for candidate in query_item["candidates"]:
            if candidate["relevance"] is not None:
                continue

            display_candidate(query, candidate)

            while True:
                label = input(
                    "\nLabel [0/1/2/s/q]: "
                ).strip().lower()

                if label in {"0", "1", "2"}:
                    candidate["relevance"] = int(label)

                    save_pool(pool)

                    labeled_count += 1

                    print(
                        f"Saved. Progress: "
                        f"{labeled_count}/{total}"
                    )

                    break

                if label == "s":
                    break

                if label == "q":
                    save_pool(pool)

                    print(
                        f"Saved progress: "
                        f"{labeled_count}/{total}"
                    )

                    return

                print("Invalid input.")


def main():
    pool = json.loads(
        POOL_PATH.read_text(encoding="utf-8")
    )

    print("FinSearch Evaluation Labeler")
    print()
    print("2 = directly/highly relevant")
    print("1 = partially relevant")
    print("0 = irrelevant")
    print()

    mode = input(
        "Choose mode: [l]abel new / [r]eview existing: "
    ).strip().lower()

    if mode == "r":
        review_mode(pool)
    else:
        label_mode(pool)


if __name__ == "__main__":
    main()