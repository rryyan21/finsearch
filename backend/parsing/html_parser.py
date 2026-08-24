from pathlib import Path
from bs4 import BeautifulSoup

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def clean_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")

    # Remove non-visible / irrelevant content
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # SEC inline-XBRL filings contain large hidden metadata blocks.
    # These are not part of the human-readable filing.
    for tag in soup.find_all(
        lambda t: t.name and (
            t.name.lower() in ["ix:header", "ix:hidden"]
            or t.name.lower().endswith(":header")
            or t.name.lower().endswith(":hidden")
        )
    ):
        tag.decompose()

    text = soup.get_text(separator=" ")

    # Normalize whitespace
    cleaned = " ".join(text.split())

    return cleaned


def parse_file(input_path: Path, output_path: Path):
    html = input_path.read_text(encoding="utf-8", errors="ignore")

    cleaned_text = clean_html(html)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned_text, encoding="utf-8")


def parse_all_filings():
    count = 0

    for input_path in RAW_DIR.rglob("*.html"):
        relative_path = input_path.relative_to(RAW_DIR)

        output_path = (
            PROCESSED_DIR
            / relative_path.parent
            / f"{input_path.stem}.txt"
        )

        parse_file(input_path, output_path)

        count += 1
        print(f"Parsed {input_path} -> {output_path}")

    print(f"\nFinished parsing {count} filings.")


if __name__ == "__main__":
    parse_all_filings()