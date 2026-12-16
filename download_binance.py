"""Download daily closes for many coins from Binance's public market-data mirror.

Run:  python download_binance.py            (full download, about 10 minutes)
      python download_binance.py --limit 5  (quick test on 5 coins)

Coins: every spot pair quoted in USDT that Binance lists today, minus stablecoins,
wrapped/staked copies and leveraged tokens. Window 2021-01-01 .. 2025-12-31 (UTC days),
matching the S&P 500 download.

Outputs (next to this script, stamped with today's date):
  binance_close_2021_2025_<date>.csv   rows = UTC days, columns = coins (raw, untouched)
  binance_coins_<date>.csv             per coin: first/last day, days present, complete?,
                                       mean daily USDT volume in 2021, rank by that volume
  binance_top100_close_2021_2025_<date>.csv
                                       the 100 complete coins with the most 2021 volume

Why rank by 2021 volume: it uses only information available at the start of the window,
which reduces (but cannot remove) survivorship bias. Binance's list contains only pairs
still listed today; coins delisted during 2021-2025 are missing. Say so in the paper.

api.binance.com refuses US connections (HTTP 451); data-api.binance.vision is Binance's
public mirror for market data and serves the same candles.
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data-api.binance.vision/api/v3"
START, END = dt.datetime(2021, 1, 1, tzinfo=dt.timezone.utc), dt.datetime(2025, 12, 31, tzinfo=dt.timezone.utc)
STABLES = {"USDT", "USDC", "BUSD", "TUSD", "USDP", "DAI", "FDUSD", "PYUSD", "USDD", "USDE", "EUR", "EURI",
           "GBP", "AUD", "TRY", "BRL", "AEUR", "UST", "USTC", "PAX", "SUSD", "XUSD", "USD1", "BFUSD", "RLUSD", "PAXG"}
WRAPPED = {"WBTC", "WETH", "WBETH", "STETH", "WSTETH", "BETH", "CBETH", "RETH", "BNSOL", "WBNB"}
HERE = Path(__file__).resolve().parent
TODAY = dt.date.today().isoformat()


def get(path, **params):
    for attempt in range(5):
        r = requests.get(f"{BASE}/{path}", params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (418, 429):  # rate limited: back off
            time.sleep(int(r.headers.get("Retry-After", 30)))
            continue
        time.sleep(2 ** attempt)
    r.raise_for_status()


def symbols():
    info = get("exchangeInfo", permissions="SPOT")
    out = []
    for s in info["symbols"]:
        base = s["baseAsset"]
        if s["quoteAsset"] != "USDT" or base in STABLES or base in WRAPPED:
            continue
        if base.endswith(("UP", "DOWN", "BULL", "BEAR")) and len(base) > 4:  # leveraged tokens
            continue
        out.append((s["symbol"], base))
    return sorted(out)


def daily(symbol):
    """All daily candles in the window (a request returns at most 1000)."""
    rows, t = [], int(START.timestamp() * 1000)
    end = int((END + dt.timedelta(days=1)).timestamp() * 1000) - 1
    while t <= end:
        k = get("klines", symbol=symbol, interval="1d", startTime=t, endTime=end, limit=1000)
        if not k:
            break
        rows += k
        t = k[-1][0] + 86_400_000
        time.sleep(0.1)
    if not rows:
        return None
    df = pd.DataFrame(rows).iloc[:, [0, 4, 7]]
    df.columns = ["day", "close", "quote_volume"]
    df["day"] = pd.to_datetime(df["day"], unit="ms").dt.date
    return df.set_index("day").astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N coins (test)")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args()
    out_dir = Path(a.out_dir)

    syms = symbols()
    if a.limit:
        syms = syms[: a.limit]
    print(f"{len(syms)} USDT pairs after removing stablecoins, wrapped and leveraged tokens")

    days = pd.date_range(START.date(), END.date(), freq="D").date
    closes, info = {}, []
    for i, (sym, base) in enumerate(syms, 1):
        df = daily(sym)
        if df is None:
            print(f"[{i}/{len(syms)}] {base}: no data in window")
            continue
        df = df.reindex(days)
        closes[base] = df["close"]
        v21 = df.loc[[d for d in days if d.year == 2021], "quote_volume"]
        info.append({"coin": base, "symbol": sym, "first_day": df["close"].first_valid_index(),
                     "last_day": df["close"].last_valid_index(), "days_present": int(df["close"].notna().sum()),
                     "complete": bool(df["close"].notna().all()), "mean_volume_2021_usdt": float(v21.mean())})
        print(f"[{i}/{len(syms)}] {base}: {info[-1]['days_present']}/{len(days)} days", flush=True)

    close = pd.DataFrame(closes, index=pd.Index(days, name="day"))
    close.to_csv(out_dir / f"binance_close_2021_2025_{TODAY}.csv")
    info = pd.DataFrame(info)
    full = info[info.complete].sort_values("mean_volume_2021_usdt", ascending=False)
    info["rank_2021_volume"] = info["coin"].map({c: r for r, c in enumerate(full.coin, 1)})
    info.sort_values(["complete", "rank_2021_volume"], ascending=[False, True]).to_csv(
        out_dir / f"binance_coins_{TODAY}.csv", index=False)
    top = full.coin.head(a.top).tolist()
    close[top].to_csv(out_dir / f"binance_top{a.top}_close_2021_2025_{TODAY}.csv")
    print(f"{len(days)} days; complete coins: {len(full)} of {len(info)}; saved top {len(top)}:")
    print(" ".join(top))


if __name__ == "__main__":
    main()
