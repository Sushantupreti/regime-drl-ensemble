"""
Fetch equity prices (Yahoo), macro series (FRED), and VIX (Cboe via Yahoo).

Public data only. No paid subscription required.

Usage:
    from code.data.fetch import fetch_all
    prices, macro = fetch_all(universe="djia", start="2010-01-01", end="2025-12-31")
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Iterable

# Universe definitions. These are point-in-time-approximate rosters;
# proper PIT constituent handling requires CRSP. See README for caveats.
DJIA_TICKERS = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "DOW",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WBA", "WMT",
]

# For SPX we rely on a stored constituents file; see scripts/refresh_spx.py.
FRED_SERIES = {
    "term_spread":      "T10Y3M",       # 10Y - 3M Treasury
    "credit_spread":    "BAA10YM",      # BAA corp - 10Y Treasury (monthly, we ffill)
    "industrial_prod":  "INDPRO",       # Industrial production
    "unemployment":     "UNRATE",       # Unemployment
    "real_gdp_growth":  "A191RL1Q225SBEA",
    "fed_funds":        "DFF",
}


def fetch_prices(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted close prices, wide dataframe indexed by date, columns are tickers.

    Forward-fills single-day NAs; drops tickers with >5% missing data over the window.
    """
    import yfinance as yf
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
    close = close.sort_index()
    # drop tickers with too much missing
    missing_frac = close.isna().mean(axis=0)
    keep = missing_frac[missing_frac < 0.05].index.tolist()
    close = close[keep].ffill(limit=1).dropna(how="any")
    return close


def fetch_vix(start: str, end: str) -> pd.Series:
    """Cboe VIX closing level via Yahoo ^VIX."""
    import yfinance as yf
    vix = yf.download("^VIX", start=start, end=end, auto_adjust=True,
                      progress=False)["Close"]
    return vix.squeeze().rename("vix")


def fetch_macro(start: str, end: str) -> pd.DataFrame:
    """FRED macro series via public CSV endpoint (no API key), daily ffill.

    Uses curl via subprocess for reliable HTTPS on systems where urllib is
    misconfigured.
    """
    import subprocess
    from io import StringIO
    frames = {}
    for name, code in FRED_SERIES.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        try:
            r = subprocess.run(
                ["curl", "-s", "--max-time", "60", url],
                capture_output=True, text=True, timeout=70,
            )
            if r.returncode != 0 or not r.stdout:
                print(f"  WARN curl failed for {name} ({code})")
                continue
            s = pd.read_csv(StringIO(r.stdout))
            date_col = "observation_date" if "observation_date" in s.columns else "DATE"
            s[date_col] = pd.to_datetime(s[date_col])
            s = s.set_index(date_col)[code]
            s = pd.to_numeric(s, errors="coerce")
            s = s.loc[start:end].rename(name)
            frames[name] = s
        except Exception as e:
            print(f"  WARN could not fetch {name} ({code}): {e}")
    if not frames:
        return pd.DataFrame()
    macro = pd.concat(frames, axis=1)
    macro = macro.resample("D").ffill().dropna(how="all")
    return macro


def fetch_all(universe: str = "djia", start: str = "2010-01-01",
              end: str = "2025-12-31", cache_dir: str | Path | None = None
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch prices + macro + VIX. Returns (prices, macro_with_vix)."""
    cache_dir = Path(cache_dir) if cache_dir else Path("results/cache/data")
    cache_dir.mkdir(parents=True, exist_ok=True)
    prices_path = cache_dir / f"prices_{universe}_{start}_{end}.parquet"
    macro_path  = cache_dir / f"macro_{start}_{end}.parquet"

    if prices_path.exists():
        prices = pd.read_parquet(prices_path)
    else:
        tickers = DJIA_TICKERS if universe == "djia" else _load_spx_tickers()
        prices = fetch_prices(tickers, start, end)
        prices.to_parquet(prices_path)

    if macro_path.exists():
        macro = pd.read_parquet(macro_path)
    else:
        macro = fetch_macro(start, end)
        vix = fetch_vix(start, end)
        macro = macro.join(vix, how="outer").ffill()
        macro.to_parquet(macro_path)

    # Align to common business-day index
    common = prices.index.intersection(macro.index)
    return prices.loc[common], macro.loc[common]


def _load_spx_tickers() -> list[str]:
    """Load S&P 500 constituent list from disk (maintained by scripts/refresh_spx.py)."""
    path = Path("code/data/spx_constituents.txt")
    if not path.exists():
        raise FileNotFoundError(
            "S&P 500 constituent list not found. "
            "Run `python scripts/refresh_spx.py` first."
        )
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--universe", default="djia", choices=["djia", "spx"])
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2025-12-31")
    args = p.parse_args()
    prices, macro = fetch_all(args.universe, args.start, args.end)
    print(f"prices: {prices.shape}  date range {prices.index.min()} .. {prices.index.max()}")
    print(f"macro:  {macro.shape}  columns: {list(macro.columns)}")
