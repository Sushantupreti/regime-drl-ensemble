"""
Portfolio performance metrics including deflated Sharpe (Bailey-Lopez de Prado 2014).

All inputs are daily (or monthly) simple returns unless otherwise noted.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


TRADING_DAYS = 252


def annualized_return(returns: np.ndarray, freq: int = TRADING_DAYS) -> float:
    return float((1.0 + returns).prod() ** (freq / len(returns)) - 1.0)


def annualized_vol(returns: np.ndarray, freq: int = TRADING_DAYS) -> float:
    return float(returns.std(ddof=1) * np.sqrt(freq))


def sharpe_ratio(returns: np.ndarray, rf: float = 0.0,
                 freq: int = TRADING_DAYS) -> float:
    ex = returns - rf / freq
    vol = ex.std(ddof=1)
    if vol == 0:
        return 0.0
    return float(np.sqrt(freq) * ex.mean() / vol)


def sortino_ratio(returns: np.ndarray, rf: float = 0.0,
                  freq: int = TRADING_DAYS) -> float:
    ex = returns - rf / freq
    downside = ex[ex < 0]
    dd_std = downside.std(ddof=1) if len(downside) > 1 else np.nan
    if not dd_std or np.isnan(dd_std):
        return np.nan
    return float(np.sqrt(freq) * ex.mean() / dd_std)


def max_drawdown(returns: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(wealth)
    dd = wealth / peak - 1.0
    return float(dd.min())


def calmar_ratio(returns: np.ndarray, freq: int = TRADING_DAYS) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return np.nan
    return annualized_return(returns, freq) / mdd


def cvar(returns: np.ndarray, alpha: float = 0.05) -> float:
    """Historical CVaR (expected shortfall). Negative number in loss space."""
    loss = -returns
    q = np.quantile(loss, 1 - alpha)
    tail = loss[loss >= q]
    return -float(tail.mean())  # return as negative magnitude of expected shortfall


def var_(returns: np.ndarray, alpha: float = 0.05) -> float:
    return -float(np.quantile(-returns, 1 - alpha))


def hit_rate(returns: np.ndarray) -> float:
    return float((returns > 0).mean())


def deflated_sharpe(sharpe_observed: float, n_trials: int, T: int,
                     skew: float, kurt: float) -> float:
    """Bailey-Lopez de Prado (2014) deflated Sharpe ratio.

    Returns the probability that the observed Sharpe exceeds the maximum
    expected under the null of zero true Sharpe across `n_trials` candidate
    strategies over `T` observations.
    """
    # Expected maximum of n standard normals
    euler = 0.5772156649
    expected_max = ((1 - euler) * stats.norm.ppf(1 - 1.0 / max(n_trials, 1))
                    + euler * stats.norm.ppf(1 - 1.0 / (n_trials * np.e)))
    sigma_sr = np.sqrt((1 - skew * sharpe_observed
                       + ((kurt - 1) / 4) * sharpe_observed ** 2) / (T - 1))
    z = (sharpe_observed - expected_max * sigma_sr) / sigma_sr
    return float(stats.norm.cdf(z))


def summary(returns: np.ndarray, name: str = "strategy", rf: float = 0.0,
            freq: int = TRADING_DAYS) -> dict:
    r = np.asarray(returns, dtype=float)
    sr = sharpe_ratio(r, rf, freq)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    return {
        "name": name,
        "n": len(r),
        "ann_return": annualized_return(r, freq),
        "ann_vol": annualized_vol(r, freq),
        "sharpe": sr,
        "sortino": sortino_ratio(r, rf, freq),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar_ratio(r, freq),
        "cvar_5": cvar(r, 0.05),
        "var_5": var_(r, 0.05),
        "hit_rate": hit_rate(r),
        "skew": skew,
        "kurt_excess": kurt - 3.0,
    }
