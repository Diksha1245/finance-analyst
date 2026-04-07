#!/usr/bin/env python3
# scripts/download_filings.py
"""
Download SEC 10-K and 10-Q filings for given tickers.

Usage:
    python scripts/download_filings.py AAPL TSLA MSFT NVDA
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sec_edgar_downloader import Downloader
from config.settings import settings


def download_filings(tickers: list[str], forms: list[str] = ("10-K", "10-Q")):
    dl = Downloader("FinancialAnalystBot", "analyst@example.com", str(settings.FILINGS_DIR))

    for ticker in tickers:
        for form in forms:
            try:
                print(f"  Downloading {form} for {ticker}…")
                dl.get(form, ticker, limit=3, download_details=False)
                print(f"  ✓ {ticker} {form}")
            except Exception as e:
                print(f"  ✗ Failed {ticker} {form}: {e}")


if __name__ == "__main__":
    tickers = sys.argv[1:] if len(sys.argv) > 1 else ["AAPL", "TSLA", "MSFT"]
    print(f"Downloading filings for: {tickers}")
    settings.FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    download_filings(tickers)
    print("\nDone! Now run: python -m rag.indexer")
