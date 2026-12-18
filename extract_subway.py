"""Extract a small analysis file from the daily subwaydata.nyc archives.

Run:  python extract_subway.py [--archives subway_data_2021_2025] [--routes 1 6]

Keeps: routes 1 and 6 (not the 6X express), weekdays except Columbus Day,
arrivals between 08:00 and 18:00 New York time, and only the window
Sep 14 - Oct 23 of each year 2021-2025 (same season as Jagannath & Trogdon's 2016 data).

Output (next to this script): subway_lines_1_6_autumn_2021_2025.csv.gz with columns
  date, route, direction (N/S), station (3-character stop id, e.g. 112), t (Unix seconds)
One row per train arrival at a platform. Gaps between consecutive rows of the same
(date, route, direction, station) are the headways.
"""
import argparse
import datetime as dt
import io
import tarfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def columbus_day(year):
    d = dt.date(year, 10, 8)
    while d.weekday() != 0:
        d += dt.timedelta(days=1)
    return d


def days(years):
    for y in years:
        d, end = dt.date(y, 9, 14), dt.date(y, 10, 23)
        while d <= end:
            if d.weekday() < 5 and d != columbus_day(y):
                yield d
            d += dt.timedelta(days=1)


def read_day(path, day, routes):
    with tarfile.open(path, mode="r:xz") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        trips_name = next(n for n in members if n.endswith("_trips.csv"))
        stops_name = next(n for n in members if n.endswith("_stop_times.csv"))
        trips = pd.read_csv(io.BytesIO(tar.extractfile(members[trips_name]).read()), dtype={"route_id": str})
        stops = pd.read_csv(io.BytesIO(tar.extractfile(members[stops_name]).read()), dtype={"stop_id": str})
    trips = trips[trips["route_id"].isin(routes)][["trip_uid", "route_id"]]
    d = stops.merge(trips, on="trip_uid", how="inner")
    d["t"] = d["arrival_time"].fillna(d["departure_time"])
    d = d.dropna(subset=["t"])
    loc = pd.to_datetime(d["t"], unit="s", utc=True).dt.tz_convert("America/New_York")
    hour = loc.dt.hour + loc.dt.minute / 60
    d = d[(hour >= 8) & (hour < 18) & (loc.dt.date == day)]
    d = d.assign(date=day.isoformat(), route=d["route_id"], station=d["stop_id"].str[:3],
                 direction=d["stop_id"].str[3])
    d = d[d["direction"].isin(["N", "S"])]
    # keep each route's own stations (1xx for the 1, 6xx for the 6)
    d = d[d.apply(lambda r: r["station"].startswith(r["route"]), axis=1)]
    return d[["date", "route", "direction", "station", "t"]].astype({"t": "int64"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", default=str(HERE / "subway_data_2021_2025"))
    ap.add_argument("--routes", nargs="+", default=["1", "6"])
    ap.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023, 2024, 2025])
    a = ap.parse_args()
    frames, missing = [], []
    for day in days(a.years):
        path = Path(a.archives) / f"subwaydatanyc_{day.isoformat()}_csv.tar.xz"
        if not path.exists():
            missing.append(day.isoformat())
            continue
        frames.append(read_day(path, day, set(a.routes)))
        print(day, len(frames[-1]), flush=True)
    out = pd.concat(frames, ignore_index=True).sort_values(["date", "route", "direction", "station", "t"])
    name = HERE / f"subway_lines_{'_'.join(a.routes)}_autumn_{min(a.years)}_{max(a.years)}.csv.gz"
    out.to_csv(name, index=False, compression="gzip")
    print(f"rows {len(out)}, days {out['date'].nunique()}, missing archives: {missing or 'none'}")
    print(out.groupby(out["date"].str[:4])["date"].nunique().to_dict(), "->", name)


if __name__ == "__main__":
    main()
