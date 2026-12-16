"""Download adjusted daily closes for the current S&P 500 members.

Run from anywhere:  .venv/bin/python download_dataset.py
Outputs (next to this script, stamped with today's date):
  sp500_constituents_<date>.csv        ticker, name, sector (today's members)
  sp500_close_2021_2025_<date>.csv     rows = trading days, columns = tickers
"""
import datetime as dt
import io
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

START, END = "2021-01-01", "2026-01-01"  # END is exclusive in yfinance: last day is 2025-12-31
HERE = Path(__file__).resolve().parent
TODAY = dt.date.today().isoformat()

# 1. Current members from Wikipedia. Wikipedia refuses requests without a browser-like
#    User-Agent (HTTP 403), so fetch the page ourselves and hand the HTML to pandas.
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (course project)"}, timeout=60)
resp.raise_for_status()
table = pd.read_html(io.StringIO(resp.text))[0]
table["Ticker"] = table["Symbol"].str.replace(".", "-", regex=False)  # Yahoo: BRK.B -> BRK-B
members = table[["Ticker", "Symbol", "Security", "GICS Sector"]]
members.to_csv(HERE / f"sp500_constituents_{TODAY}.csv", index=False)
tickers = members["Ticker"].tolist()
print(f"{len(tickers)} tickers from Wikipedia")

# 2. Adjusted daily closes (splits and dividends) in one call.
data = yf.download(tickers, start=START, end=END, auto_adjust=True, threads=True, progress=True)
closes = data["Close"].reindex(columns=tickers)

# 3. Report what came back, so gaps are visible before any analysis.
empty = closes.columns[closes.isna().all()].tolist()
partial = closes.columns[closes.isna().any() & ~closes.isna().all()].tolist()
complete = closes.shape[1] - len(empty) - len(partial)
print(f"{closes.shape[0]} trading days, {closes.index.min().date()} to {closes.index.max().date()}")
print(f"complete history: {complete}; partial: {len(partial)}; no data: {len(empty)}")
if empty:
    print("no data:", " ".join(empty))
if partial:
    print("partial (joined or listed later, or gaps):", " ".join(partial))

# 4. Save the raw table untouched; drop incomplete tickers later, in the analysis script.
out = HERE / f"sp500_close_2021_2025_{TODAY}.csv"
closes.to_csv(out)
print("saved", out)
