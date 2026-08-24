import re


STOPWORDS = {
    "a", "an", "the", "and", "or", "but",
    "if", "then", "than", "to", "of", "in",
    "on", "for", "with", "by", "at", "from",
    "as", "is", "are", "was", "were", "be",
    "been", "being", "this", "that", "these",
    "those", "it", "its", "into", "about",
    "over", "under", "between", "through",
    "during", "before", "after"
}


def normalize_text(text: str) -> str:
    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def tokenize(text: str):
    normalized = normalize_text(text)

    tokens = normalized.split()

    tokens = [
        token
        for token in tokens
        if token not in STOPWORDS
    ]

    return tokens


if __name__ == "__main__":
    sample = """
    Apple increased spending on AI infrastructure
    and data centers during fiscal 2025.
    """

    print(normalize_text(sample))
    print(tokenize(sample))