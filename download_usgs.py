"""Download the USGS global earthquake catalog (ComCat) for RMT analysis.

Run:  python download_usgs.py [--start 1990] [--end 2025] [--minmag 4.5]

Source: USGS FDSN event web service, https://earthquake.usgs.gov/fdsnws/event/1/
The service returns at most 20,000 events per request, so the catalog is fetched
one calendar year at a time (about 6-9k events per year at M >= 4.5).

Output (next to this script):
  usgs_M4.5_1990_2025.csv.gz   one row per earthquake:
      time (UTC), latitude, longitude, depth (km), mag, magType, id, place
Only events of type "earthquake" are kept (no explosions, quarry blasts, ...).
"""
import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
KEEP = ["time", "latitude", "longitude", "depth", "mag", "magType", "id", "place"]


def fetch_year(session, year, minmag):
    params = dict(format="csv", starttime=f"{year}-01-01", endtime=f"{year + 1}-01-01",
                  minmagnitude=minmag, eventtype="earthquake", orderby="time-asc")
    for attempt in range(5):
        try:
            r = session.get(URL, params=params, timeout=120)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text))
        except Exception as e:
            print(f"  {year}: attempt {attempt + 1} failed ({e}); retrying")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {year}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1990)
    ap.add_argument("--end", type=int, default=2025, help="last year included")
    ap.add_argument("--minmag", type=float, default=4.5)
    a = ap.parse_args()

    frames = []
    with requests.Session() as s:
        s.headers.update({"User-Agent": "rmt-course-project"})
        for y in range(a.start, a.end + 1):
            d = fetch_year(s, y, a.minmag)
            if len(d) >= 20000:
                raise RuntimeError(f"{y} hit the 20,000-event limit; raise --minmag or split the year")
            frames.append(d[KEEP])
            print(f"{y}: {len(d)} events", flush=True)
            time.sleep(1)

    cat = pd.concat(frames, ignore_index=True).drop_duplicates("id").sort_values("time")
    out = HERE / f"usgs_M{a.minmag:g}_{a.start}_{a.end}.csv.gz"
    cat.to_csv(out, index=False, compression="gzip")
    print(f"saved {len(cat)} earthquakes -> {out}")


if __name__ == "__main__":
    main()
