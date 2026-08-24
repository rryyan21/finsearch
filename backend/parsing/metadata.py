import json
import re
from pathlib import Path

from backend.ingestion.download_filings import get_ticker_map, get_company_submissions

PROCESSED_DIR = Path("data/processed")
METADATA_PATH = Path("data/processed/metadata.json")


def parse_filename(path: Path):
    match = re.match(
        r"(?P<form>10-K|10-Q)_(?P<accession>.+)\.txt",
        path.name
    )

    if not match:
        return None

    return {
        "form": match.group("form"),
        "accession_number": match.group("accession")
    }


def build_metadata():
    records = []

    ticker_map = get_ticker_map()
    submissions_cache = {}

    for path in PROCESSED_DIR.rglob("*.txt"):
        parsed = parse_filename(path)

        if not parsed:
            continue

        ticker = path.parent.name
        cik = ticker_map.get(ticker)

        company_name = None
        filing_date = None
        primary_document = None

        if cik:
            if ticker not in submissions_cache:
                submissions_cache[ticker] = get_company_submissions(cik)

            submissions = submissions_cache[ticker]
            company_name = submissions.get("name")

            recent = submissions["filings"]["recent"]

            for i, accession in enumerate(recent["accessionNumber"]):
                if accession == parsed["accession_number"]:
                    filing_date = recent["filingDate"][i]
                    primary_document = recent["primaryDocument"][i]
                    break

        source_url = None

        if cik and primary_document:
            accession_no_dashes = parsed["accession_number"].replace("-", "")

            source_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{int(cik)}/{accession_no_dashes}/{primary_document}"
            )

        record = {
            "ticker": ticker,
            "company_name": company_name,
            "form": parsed["form"],
            "filing_date": filing_date,
            "accession_number": parsed["accession_number"],
            "source_url": source_url,
            "processed_path": str(path),
            "raw_path": str(
                Path("data/raw")
                / ticker
                / f"{path.stem}.html"
            )
        }

        records.append(record)

    records.sort(
        key=lambda x: (
            x["ticker"],
            x["form"],
            x["accession_number"]
        )
    )

    METADATA_PATH.write_text(
        json.dumps(records, indent=2),
        encoding="utf-8"
    )

    print(f"Created metadata for {len(records)} filings.")
    print(f"Saved to {METADATA_PATH}")


if __name__ == "__main__":
    build_metadata()