"""Load HSCEI and KOSPI 200 daily closes, check them, plot both, and compute realised vol.

Sources (see README, "Data", for how to get the files)
- HSCEI: yfinance (^HSCE), saved to data/raw/HSCE.csv. Run with --download to fetch it.
- KOSPI 200: yfinance (^KS200) returns no history, so we read a CSV downloaded by hand from
  investing.com: data/raw/KS200_investing.csv.

Both series run from 2008-01-01 to LAST_DATE (18 Dec 2026, the last date used in the results).
Change LAST_DATE to use newer data; keep it at least one trading day before the day you download,
because a row for the current day may hold an intraday price rather than a close.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to file without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "results" / "figures"

START = "2008-01-01"
LAST_DATE = "2026-12-18"   # last close used in the results
TRADING_DAYS = 252         # used to annualise daily volatility

HSCEI_TICKER = "^HSCE"
HSCEI_CSV = RAW / "HSCE.csv"
KS200_CSV = RAW / "KS200_investing.csv"


# ---------------------------------------------------------------- loaders
def download_hscei() -> bool:
    """Download HSCEI daily data from yfinance and save it to data/raw/HSCE.csv.

    Returns False if yfinance gives nothing back, so we never carry on with empty data.
    """
    import yfinance as yf  # only needed when downloading

    end = (pd.Timestamp(LAST_DATE) + pd.Timedelta(days=1)).date().isoformat()  # yfinance end is exclusive
    df = yf.download(HSCEI_TICKER, start=START, end=end, interval="1d",
                     auto_adjust=False, progress=False, multi_level_index=False)
    if df is None or df.empty or "Close" not in df:
        return False
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(HSCEI_CSV)
    return True


def load_hscei() -> pd.Series:
    """HSCEI daily closes from data/raw/HSCE.csv, START to LAST_DATE."""
    close = pd.read_csv(HSCEI_CSV, index_col=0, parse_dates=True)["Close"]
    return close[(close.index >= START) & (close.index <= LAST_DATE)]


def load_investing_csv(path: Path) -> pd.DataFrame:
    """Read an investing.com historical-data CSV.

    Their format: newest row first, dates as DD/MM/YYYY, every number stored as text,
    with thousands separators possible ("1,234.56"). We return oldest-first with a
    numeric 'Close' and the file's own 'Change %' (kept only to cross-check our parsing).
    """
    df = pd.read_csv(path, encoding="utf-8-sig", thousands=",")  # utf-8-sig drops the hidden BOM
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df = df.set_index("Date").sort_index()
    df["Close"] = pd.to_numeric(df["Price"], errors="coerce")
    df["ChangePct"] = pd.to_numeric(df["Change %"].str.rstrip("%"), errors="coerce")
    return df[(df.index >= START) & (df.index <= LAST_DATE)]


# ---------------------------------------------------------------- checks
def report(name: str, close: pd.Series, source: str) -> None:
    """Print first and last date, row count and % missing, plus data checks."""
    print(f"\n{name}  [{source}]")
    print(f"  first date : {close.index.min().date()}")
    print(f"  last date  : {close.index.max().date()}")
    print(f"  rows       : {len(close)}")
    print(f"  % missing  : {close.isna().mean() * 100:.2f}% (empty closes in the rows we have)")
    # Data checks: duplicate dates, zero/negative prices, and the biggest daily moves
    print(f"  duplicate dates : {close.index.duplicated().sum()}")
    print(f"  prices <= 0     : {(close <= 0).sum()}")
    r = np.log(close.dropna()).diff().dropna()
    big = r[r.abs() > 0.08]
    print(f"  daily moves > 8%: {len(big)}  (largest: {r.abs().max():.1%} on {r.abs().idxmax().date()})")


# ---------------------------------------------------------------- main
def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    closes = {}

    # 1) HSCEI: download first if asked (python src/fetch_data.py --download)
    if "--download" in sys.argv and not download_hscei():
        print(f"FAILED: {HSCEI_TICKER} returned no data from yfinance.")
    if not HSCEI_CSV.exists():
        print(f"FAILED: {HSCEI_CSV.relative_to(ROOT)} not found. Run: python src/fetch_data.py --download")
    else:
        hscei = load_hscei()
        report("HSCEI", hscei, f"yfinance {HSCEI_TICKER}, {HSCEI_CSV.relative_to(ROOT)}")
        closes["HSCEI"] = hscei.dropna()

    # 2) KOSPI 200 from the investing.com CSV
    if not KS200_CSV.exists():
        print(f"FAILED: {KS200_CSV.relative_to(ROOT)} not found.")
    else:
        ks = load_investing_csv(KS200_CSV)
        report("KOSPI 200", ks["Close"], f"investing.com CSV {KS200_CSV.relative_to(ROOT)}")
        # Cross-check: our computed % change should match the file's own 'Change %' column.
        # A big mismatch would mean we parsed prices or dates wrongly.
        ours = ks["Close"].pct_change() * 100
        gap = (ours - ks["ChangePct"]).abs().iloc[1:]
        print(f"  check vs file's 'Change %': max gap {gap.max():.2f} pts, "
              f"rows off by > 0.05 pts: {(gap > 0.05).sum()}")
        closes["KOSPI 200"] = ks["Close"].dropna()

    if not closes:
        print("No data; nothing to plot.")
        return

    # 3) Plot: divide by the first close so each index starts at 100
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, s in closes.items():
        ax.plot(s.index, s / s.iloc[0] * 100, label=name, linewidth=1)
    ax.axhline(100, color="grey", linewidth=0.5)
    ax.set_title(f"{' vs '.join(closes)}, rebased to 100 ({START[:4]} to latest)")
    ax.set_ylabel("Index level (rebased = 100)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = FIGS / "hscei_kospi200_rebased.png"
    fig.savefig(fig_path, dpi=150)
    print(f"\nSaved figure -> {fig_path.relative_to(ROOT)}")

    # 4) Realised vol: std of daily log returns, scaled by sqrt(252) to a yearly number.
    #    Three windows: full sample, last 3 years (our pricing base case, matching the
    #    note's 3-year life), and last 12 months.
    print(f"\nAnnualised realised volatility (std of daily log returns x sqrt({TRADING_DAYS}))")
    for name, s in closes.items():
        r = np.log(s).diff().dropna()                     # ln(P_t / P_{t-1})
        last = s.index.max()
        r_3y = r[r.index > last - pd.DateOffset(years=3)]   # last 3 calendar years
        r_12m = r[r.index > last - pd.DateOffset(years=1)]  # last 12 calendar months
        vol = lambda x: x.std() * np.sqrt(TRADING_DAYS)
        print(f"  {name:10s} full sample: {vol(r):6.2%} ({len(r)} returns)   "
              f"last 3y: {vol(r_3y):6.2%} ({len(r_3y)} returns)   "
              f"last 12m: {vol(r_12m):6.2%} ({len(r_12m)} returns)")


if __name__ == "__main__":
    main()
