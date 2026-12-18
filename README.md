# random-matrix-theory-applications-primer
Primer on random matrix theory applications.

The four datasets below are each turned into an N × M data matrix (N observations, M variables)
whose sample correlation/covariance spectrum is compared against random-matrix predictions
(Marchenko–Pastur, Tracy–Widom). The processed data files are committed under [`data/`](data/) (see below); the scripts fetch fresh copies.
Raw downloads (1000 Genomes VCFs, NYC subway archives) are not committed because of their size.
Machine-readable copy of this table: [`datasets.json`](datasets.json).

## Data in this repo

| Folder | File | Shape | Notes |
|---|---|---|---|
| `data/sp500/` | `sp500_close_2021_2025_2026-12-16.csv` | 1,255 days × 503 tickers | adjusted closes; 487 complete, 13 partial, 3 empty |
| | `sp500_constituents_2026-12-16.csv` | 503 × 4 | ticker, symbol, name, GICS sector |
| `data/crypto/` | `binance_top100_close_2021_2025_2026-12-16.csv` | 1,826 days × 100 coins | complete histories, ranked by 2021 volume |
| | `binance_close_2021_2025_2026-12-16.csv` | 1,826 days × all coins | raw, NaN before listing |
| | `binance_coins_2026-12-16.csv` | one row per coin | coverage and 2021 volume rank |
| `data/genomes_1000g/` | `genotypes_chr18_19_20_21_22.npz` | 2,504 people × 24,650 SNPs | int8 0/1/2, key `genotypes`; chr18–22, MAF ≥ 5%, SNPs ≥ 10 kb apart |
| | `samples.csv` | 2,504 × 4 | row order of the genotype matrix |
| | `snps_chr18_19_20_21_22.csv` | 24,650 × 6 | column order of the genotype matrix |

| `data/nyc_subway/` | `subway_lines_1_6_autumn_2021_2025.csv.gz` | 2,357,009 arrivals, 137 weekdays | lines 1 and 6, 08:00–18:00, Sep 14–Oct 23 of 2021–2025; columns `date, route, direction, station, t` (Unix s) |
| `data/earthquakes/` | `usgs_M4.5_1990_2025.csv.gz` | 224,700 earthquakes | USGS ComCat, M ≥ 4.5, 1990–2025; columns `time, latitude, longitude, depth, mag, magType, id, place`; from `download_usgs.py` |

The full NYC subway archives (~2 GB) are not in the repo: `download_subway.py` fetches them and
`extract_subway.py` builds the file above from them.

### Load in Colab

```python
!git clone -q https://github.com/as21403/random-matrix-theory-applications-primer.git
import numpy as np, pandas as pd
D = "random-matrix-theory-applications-primer/data"

# S&P 500: keep stocks with a complete history, daily log returns
px = pd.read_csv(f"{D}/sp500/sp500_close_2021_2025_2026-12-16.csv", index_col=0, parse_dates=True)
px = px.loc[:, px.notna().all()]
R_stocks = np.log(px).diff().dropna()                         # ~1254 x 487

# Crypto: top 100 coins; keep only NYSE trading days to match the stocks
cx = pd.read_csv(f"{D}/crypto/binance_top100_close_2021_2025_2026-12-16.csv", index_col=0, parse_dates=True)
cx = cx.loc[cx.index.isin(px.index)]
R_crypto = np.log(cx).diff().dropna()

# 1000 Genomes: people x SNPs, thinned to one SNP per 50 kb (removes linkage artefacts)
G = np.load(f"{D}/genomes_1000g/genotypes_chr18_19_20_21_22.npz")["genotypes"]
samples = pd.read_csv(f"{D}/genomes_1000g/samples.csv")
snps = pd.read_csv(f"{D}/genomes_1000g/snps_chr18_19_20_21_22.csv")
keep, last = [], {}
for i, (c, pos) in enumerate(zip(snps.chrom, snps.pos)):
    if pos - last.get(c, -10**9) >= 50_000:
        keep.append(i); last[c] = pos
X = G[:, keep].astype(float)
X = (X - X.mean(0)) / X.std(0)                                 # unit variance per SNP

# NYC subway: arrivals; headways are differences within (date, route, direction, station)
sub = pd.read_csv(f"{D}/nyc_subway/subway_lines_1_6_autumn_2021_2025.csv.gz", dtype={"route": str, "station": str})
```

## Summary

| Script | Dataset | Source | Window / scope | Matrix (rows × cols) | Download size | Output format |
|---|---|---|---|---|---|---|
| `download_dataset.py` | S&P 500 adjusted daily closes | Yahoo Finance (`yfinance`) + Wikipedia constituent list | 2021-01-01 – 2025-12-31 | ~1,255 trading days × ~503 tickers | ~10–15 MB CSV | CSV, float64 prices |
| `download_binance.py` | Crypto daily closes (USDT pairs) | Binance public market-data mirror | 2021-01-01 – 2025-12-31 (UTC) | 1,826 days × all eligible coins; top-100 subset 1,826 × 100 | ~5–15 MB CSV | CSV, float64 prices |
| `download_1000g.py` | 1000 Genomes phase 3 genotypes | EBI FTP (HTTPS), release 20130502 | chr22 by default (`--chrom` for more) | 2,504 individuals × M SNPs (M ≈ 10⁴ for chr22 after filters; printed at end) | 196 MB raw VCF (chr22) + 54 KB panel | NumPy `.npz` (compressed) int8 + CSV |
| `download_subway.py` | NYC subway trip/stop times | subwaydata.nyc (MTA GTFS-realtime derived) | 2021-04-01 – 2025-12-31 | 1,736 daily archives; matrix built downstream | ~0.9–1.5 MB/day → ~2 GB total (`.tar.xz`) | CSV inside `.tar.xz`, Unix timestamps |

Sizes marked "~" are estimates from row/column counts or per-file sizes listed on the source site
(checked 2026-12-16); exact values depend on the run date.

Dependencies: `numpy`, `pandas`, `requests`, `yfinance`, `lxml` (for `pandas.read_html`).

---

## 1. S&P 500 — `download_dataset.py`

- **Source URLs**
  - Constituents: <https://en.wikipedia.org/wiki/List_of_S%26P_500_companies> (first table)
  - Prices: Yahoo Finance via `yfinance.download(..., auto_adjust=True)`
- **Run:** `python download_dataset.py` (no arguments)
- **Window:** `START = 2021-01-01`, `END = 2026-01-01` (exclusive) → last day 2025-12-31
- **Universe:** *today's* S&P 500 members (survivorship bias — delisted/removed names are absent)
- **Outputs** (stamped with run date `<date>` = `YYYY-MM-DD`):

| File | Shape | Columns / headers | dtype |
|---|---|---|---|
| `sp500_constituents_<date>.csv` | ~503 × 4 | `Ticker` (Yahoo form, `BRK-B`), `Symbol` (Wikipedia form, `BRK.B`), `Security`, `GICS Sector` | str |
| `sp500_close_2021_2025_<date>.csv` | ~1,255 × (1 + ~503) | `Date` (index), then one column per `Ticker` | float64 (split- and dividend-adjusted close, USD); NaN where no data |

- Raw table saved untouched; incomplete tickers are reported on stdout and should be dropped in analysis.

## 2. Binance crypto — `download_binance.py`

- **Source URL:** `https://data-api.binance.vision/api/v3` (endpoints `exchangeInfo`, `klines` with `interval=1d`).
  `api.binance.com` returns HTTP 451 from the US; the `binance.vision` mirror serves identical candles.
- **Run:** `python download_binance.py [--limit N] [--top 100] [--out-dir DIR]` (~10 min full run)
- **Window:** 2021-01-01 – 2025-12-31 UTC = 1,826 daily rows
- **Universe:** all spot pairs quoted in USDT listed *today*, minus stablecoins/fiat, wrapped/staked tokens,
  and leveraged tokens (`*UP/*DOWN/*BULL/*BEAR`). Coins delisted during the window are missing (survivorship bias).
- **Ranking:** by mean daily USDT quote volume in 2021 (only information from the start of the window).
- **Outputs** (stamped with run date):

| File | Shape | Columns / headers | dtype |
|---|---|---|---|
| `binance_close_2021_2025_<date>.csv` | 1,826 × (1 + n_coins) | `day` (UTC date, index), then one column per base asset (`BTC`, `ETH`, …) | float64 close in USDT; NaN before listing / gaps |
| `binance_coins_<date>.csv` | n_coins × 8 | `coin`, `symbol`, `first_day`, `last_day`, `days_present`, `complete`, `mean_volume_2021_usdt`, `rank_2021_volume` | str / date / int / bool / float |
| `binance_top100_close_2021_2025_<date>.csv` | 1,826 × (1 + 100) | `day`, then the 100 complete coins with highest 2021 volume | float64, no NaN |

## 3. 1000 Genomes — `download_1000g.py`

- **Source URL:** <https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/>
  - `integrated_call_samples_v3.20130502.ALL.panel` (54 KB)
  - `ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz` (chr22: 196 MB, chr21: 200 MB; chr1: 1.1 GB)
- **Run:** `python download_1000g.py [--chrom 21 22] [--maf 0.05] [--spacing 2000]`
- **Population:** 2,504 individuals, 26 populations, 5 super-populations (AFR, AMR, EAS, EUR, SAS)
- **Filters:** biallelic SNPs (`VT=SNP`, single-base REF/ALT); minor-allele frequency ≥ `--maf`;
  at most one SNP per `--spacing` bp (LD thinning, after Patterson, Price & Reich 2006)
- **Outputs** (`<tag>` = `chr22`, `chr21_22`, …):

| File | Shape | Columns / headers | dtype |
|---|---|---|---|
| `raw/` | — | untouched downloads (VCF + panel) | gzip VCF / TSV |
| `genotypes_<tag>.npz` | 2,504 × M (compressed; key `genotypes`) | rows = individuals (order of `samples.csv`), cols = SNPs (order of `snps_<tag>.csv`); entries 0/1/2 = ALT allele count | int8 |
| `snps_<tag>.csv` | M × 6 | `chrom`, `pos`, `id`, `ref`, `alt`, `alt_freq` | str / int / str / str / str / float |
| `samples.csv` | 2,504 × 4 | `sample`, `population`, `group`, `sex` | str |

- The script prints N, M and the aspect ratio γ = N/M at the end.

## 4. NYC subway — `download_subway.py`

- **Source URL pattern:** `https://subwaydata.nyc/data/subwaydatanyc_YYYY-MM-DD_csv.tar.xz`
  (project home <https://subwaydata.nyc>, schema <https://subwaydata.nyc/data-schema>).
  Built from the MTA's GTFS-realtime feeds; data begins 2021-04-01.
- **Run:** `python download_subway.py` (no arguments; resumable — existing non-empty files are skipped, 404 days counted as missing)
- **Window:** 2021-04-01 – 2025-12-31 = 1,736 days
- **Output directory:** `subway_data_2021_2025/` (relative to the current working directory, not the script)
- **Size:** each daily CSV archive is ~0.9 MB (weekends) to ~1.5 MB (weekdays), so ~2 GB for the full window.
- **Archive contents** (per day; all times are Unix seconds, empty = unavailable):

| File | Rows | Columns / headers |
|---|---|---|
| `subwaydatanyc_YYYY-MM-DD_trips.csv` | one per trip | `trip_uid`, `trip_id`, `route_id`, `direction_id`, `start_time`, `vehicle_id`, `last_observed`, `marked_past`, `num_updates`, `num_schedule_changes`, `num_schedule_rewrites` |
| `subwaydatanyc_YYYY-MM-DD_stop_times.csv` | one per stop of each trip | `trip_uid`, `stop_id`, `track`, `arrival_time`, `departure_time`, `last_observed`, `marked_past` |

- Types: IDs/routes/tracks are strings; times and counts are integers; `direction_id` is 0/1.
- No matrix is built by this script; the RMT matrix (e.g. days × station/route headways or delays) is constructed downstream.

## Citations / licences
- 1000 Genomes Project Consortium, *Nature* 526, 68–74 (2015).
- subwaydata.nyc asks that public projects cite the site.
- Yahoo Finance and Binance data are subject to their respective terms of use.
