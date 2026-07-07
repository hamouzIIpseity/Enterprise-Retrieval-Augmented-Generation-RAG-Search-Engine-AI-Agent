"""
Télécharge les derniers dépôts 10-K (annual report) de plusieurs entreprises
depuis SEC EDGAR (https://www.sec.gov/edgar).

La SEC exige un header User-Agent identifiable (nom + email) pour toute
requête automatisée. Remplace CONTACT_EMAIL avant de lancer le script.

Usage:
    python download_filings.py

Doc API EDGAR:
    https://www.sec.gov/os/accessing-edgar-data
"""

import json
import time
from pathlib import Path

import requests

CONTACT_EMAIL = "hamzabelea2000@gmail.com"  # <-- à remplacer, exigé par la SEC
HEADERS = {"User-Agent": f"llm-router-rag-project {CONTACT_EMAIL}"}

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_pdfs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# CIK (Central Index Key) des entreprises ciblées.
# On peut les retrouver ici: https://www.sec.gov/cgi-bin/browse-edgar
COMPANIES = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
    "AMZN": "0001018724",
    "TSLA": "0001318605",
}


def get_latest_10k_filing(cik: str) -> dict | None:
    """Interroge l'API 'submissions' EDGAR et retourne les métadonnées
    du dernier 10-K déposé pour un CIK donné."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    recent = data["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            return {
                "accessionNumber": recent["accessionNumber"][i],
                "primaryDocument": recent["primaryDocument"][i],
                "filingDate": recent["filingDate"][i],
                "cik": cik,
            }
    return None


def download_filing(ticker: str, cik: str) -> None:
    filing = get_latest_10k_filing(cik)
    if filing is None:
        print(f"[{ticker}] Aucun 10-K trouvé.")
        return

    accession_nodash = filing["accessionNumber"].replace("-", "")
    doc_url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{accession_nodash}/{filing['primaryDocument']}"
    )

    resp = requests.get(doc_url, headers=HEADERS, timeout=60)
    resp.raise_for_status()

    ext = Path(filing["primaryDocument"]).suffix or ".htm"
    out_path = OUTPUT_DIR / f"{ticker}_10K_{filing['filingDate']}{ext}"
    out_path.write_bytes(resp.content)
    print(f"[{ticker}] Téléchargé -> {out_path.name}")


def main():
    for ticker, cik in COMPANIES.items():
        try:
            download_filing(ticker, cik)
        except Exception as e:
            print(f"[{ticker}] Erreur: {e}")
        time.sleep(0.3)  # rate limiting poli envers l'API SEC


if __name__ == "__main__":
    main()
