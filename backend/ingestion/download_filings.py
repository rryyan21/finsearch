import json
import time
from pathlib import Path

import requests

from backend.ingestion.companies import COMPANIES

SEC_HEADERS = {
    "User-Agent": "FinSearch ryangpt@umich.edu"
}

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def get_ticker_map():
    url = "https://www.sec.gov/files/company_tickers.json"

    response = requests.get(url, headers=SEC_HEADERS, timeout=30)
    response.raise_for_status()

    data = response.json()

    ticker_map = {}

    for item in data.values():
        ticker = item["ticker"].upper()
        cik = str(item["cik_str"])
        ticker_map[ticker] = cik

    return ticker_map


def get_company_submissions(cik: str):
    cik = cik.zfill(10)

    url = f"https://data.sec.gov/submissions/CIK{cik}.json"

    response = requests.get(url, headers=SEC_HEADERS, timeout=30)
    response.raise_for_status()

    return response.json()


def download_filing(cik, accession_number, primary_document, ticker, form):
    accession_no_dashes = accession_number.replace("-", "")

    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{accession_no_dashes}/{primary_document}"
    )

    response = requests.get(url, headers=SEC_HEADERS, timeout=30)
    response.raise_for_status()

    company_dir = RAW_DIR / ticker
    company_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{form}_{accession_number}.html"
    filepath = company_dir / filename

    filepath.write_text(response.text, encoding="utf-8")

    return filepath


def download_recent_filings(ticker, cik, max_per_type=2):
    data = get_company_submissions(cik)

    recent = data["filings"]["recent"]

    counts = {
        "10-K": 0,
        "10-Q": 0
    }

    downloaded = []

    for i, form in enumerate(recent["form"]):
        if form not in counts:
            continue

        if counts[form] >= max_per_type:
            continue

        accession_number = recent["accessionNumber"][i]
        primary_document = recent["primaryDocument"][i]

        filepath = download_filing(
            cik=cik,
            accession_number=accession_number,
            primary_document=primary_document,
            ticker=ticker,
            form=form
        )

        downloaded.append(str(filepath))
        counts[form] += 1

        print(f"Downloaded {ticker} {form}: {filepath}")

        time.sleep(0.15)

        if all(count >= max_per_type for count in counts.values()):
            break

    return downloaded


if __name__ == "__main__":
    ticker_map = get_ticker_map()

    all_downloaded = {}

    for ticker in COMPANIES:
        cik = ticker_map.get(ticker)

        if not cik:
            print(f"Could not find CIK for {ticker}")
            continue

        print(f"\nProcessing {ticker}...")

        try:
            downloaded = download_recent_filings(
                ticker=ticker,
                cik=cik,
                max_per_type=2
            )

            all_downloaded[ticker] = downloaded

        except Exception as e:
            print(f"Error processing {ticker}: {e}")

        time.sleep(0.15)

    output_file = RAW_DIR / "download_manifest.json"

    output_file.write_text(
        json.dumps(all_downloaded, indent=2),
        encoding="utf-8"
    )

    print(f"\nFinished. Manifest saved to {output_file}")