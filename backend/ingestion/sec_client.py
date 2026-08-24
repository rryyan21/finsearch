import requests

SEC_HEADERS = {
    "User-Agent": "FinSearch ryangpt@umich.edu"
}

def get_company_submissions(cik: str):
    cik = cik.zfill(10)

    url = f"https://data.sec.gov/submissions/CIK{cik}.json"

    response = requests.get(url, headers=SEC_HEADERS, timeout=30)
    response.raise_for_status()

    return response.json()


if __name__ == "__main__":
    # Apple CIK
    apple_cik = "320193"

    data = get_company_submissions(apple_cik)

    print("Company:", data["name"])

    recent = data["filings"]["recent"]

    for i in range(10):
        print(
            recent["form"][i],
            recent["filingDate"][i],
            recent["accessionNumber"][i]
        )