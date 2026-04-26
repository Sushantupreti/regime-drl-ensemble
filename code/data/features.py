"""
Feature engineering for the trading environment and the regime module.

Two feature sets:
  * `asset_features`: per-asset rolling returns, volatilities, momentum ranks
  * `regime_features`: macro + market-stress features for the HMM
"""
from __future__ import annotations

import numpy as np
import pandas as pd


LOOKBACKS = (5, 21, 63, 252)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().fillna(0.0)


def asset_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Per-asset rolling features concatenated into a wide frame.

    Returns a DataFrame with MultiIndex columns (ticker, feature_name).
    """
    rets = log_returns(prices)
    frames = []
    for lb in LOOKBACKS:
        ret_lb = rets.rolling(lb).sum()
        vol_lb = rets.rolling(lb).std() * np.sqrt(252)
        ret_lb.columns = pd.MultiIndex.from_product([ret_lb.columns, [f"ret_{lb}"]])
        vol_lb.columns = pd.MultiIndex.from_product([vol_lb.columns, [f"vol_{lb}"]])
        frames += [ret_lb, vol_lb]
    # Cross-sectional momentum rank (21d return rank across universe, demeaned)
    mom21 = rets.rolling(21).sum()
    rank = mom21.rank(axis=1, pct=True) - 0.5
    rank.columns = pd.MultiIndex.from_product([rank.columns, ["mom_rank"]])
    frames.append(rank)
    out = pd.concat(frames, axis=1).sort_index(axis=1)
    return out.dropna(how="any")


def regime_features(prices_spy: pd.Series, macro: pd.DataFrame) -> pd.DataFrame:
    """Macro + market-stress features for the HMM.

    Columns:
        vix_level, vix_change, term_spread, credit_spread,
        realized_vol_21, realized_vol_63, financial_turbulence,
        equity_bond_corr_63
    """
    rets_spy = np.log(prices_spy).diff().fillna(0.0)
    feats = pd.DataFrame(index=prices_spy.index)

    feats["vix_level"]  = macro["vix"]
    feats["vix_change"] = macro["vix"].pct_change().fillna(0.0)
    feats["term_spread"]   = macro.get("term_spread", pd.Series(index=feats.index, dtype=float))
    feats["credit_spread"] = macro.get("credit_spread", pd.Series(index=feats.index, dtype=float))

    feats["realized_vol_21"] = rets_spy.rolling(21).std() * np.sqrt(252)
    feats["realized_vol_63"] = rets_spy.rolling(63).std() * np.sqrt(252)

    # Financial turbulence of Kritzman-Li (2010): Mahalanobis distance of recent
    # returns from training-window mean under training-window covariance.
    feats["financial_turbulence"] = _financial_turbulence(rets_spy)

    # Equity/bond correlation uses SPY vs 10Y daily changes if available,
    # otherwise a fallback proxy.
    feats["equity_bond_corr_63"] = rets_spy.rolling(63).corr(
        macro.get("term_spread", pd.Series(index=feats.index, dtype=float)).diff()
    )

    return feats.dropna()


def _financial_turbulence(rets: pd.Series, train_end: str | None = None,
                          window: int = 756) -> pd.Series:
    """Rolling financial turbulence index.

    We compute a rolling Mahalanobis distance of each day's return from the
    trailing-window mean under the trailing-window covariance. For univariate
    SPY returns this reduces to a squared standardized return, which captures
    the same intent on a single-asset input. A multi-asset version is used in
    the S&P 500 experiments; see `multivariate_turbulence` below.
    """
    mu = rets.rolling(window).mean()
    sd = rets.rolling(window).std()
    z = (rets - mu) / sd
    return (z ** 2).rename("financial_turbulence")


def multivariate_turbulence(returns: pd.DataFrame, window: int = 756) -> pd.Series:
    """Kritzman-Li (2010) financial turbulence for a multi-asset return matrix."""
    out = pd.Series(index=returns.index, dtype=float)
    vals = returns.values
    for t in range(window, len(returns)):
        X = vals[t - window:t]
        mu = X.mean(axis=0)
        cov = np.cov(X, rowvar=False) + 1e-8 * np.eye(X.shape[1])
        diff = vals[t] - mu
        try:
            inv = np.linalg.inv(cov)
            out.iloc[t] = float(diff @ inv @ diff)
        except np.linalg.LinAlgError:
            out.iloc[t] = np.nan
    return out.rename("financial_turbulence")
