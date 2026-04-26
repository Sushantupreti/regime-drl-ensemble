"""
Statistical tests for strategy comparison.

Implements:
  * Diebold-Mariano (1995) on return differentials.
  * Hansen SPA (2005) test (simplified stationary-bootstrap version).
  * Romano-Wolf (2005) stepwise multiple-testing correction.
  * Stationary bootstrap (Politis-Romano 1994) for generic metrics.

These are reference implementations for the paper's evaluation section. For
production use, consider `arch.bootstrap` (stationary bootstrap) which has
been battle-tested and is numerically faster.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------- Diebold-Mariano ----------------

def diebold_mariano(d: np.ndarray, h: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test on a loss-differential series `d = loss_A - loss_B`.

    Returns (DM-stat, two-sided p-value). `h` is the forecast horizon; for
    single-step predictions use h=1. A Newey-West variance estimator with
    (h-1) lags is used.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    mean = d.mean()
    # Newey-West variance
    def acov(k):
        return np.mean((d[k:] - mean) * (d[:n - k] - mean))
    gamma0 = acov(0)
    v = gamma0
    for k in range(1, h):
        v += 2.0 * acov(k)
    if v <= 0:
        return np.nan, np.nan
    dm = mean / np.sqrt(v / n)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(dm)))
    return float(dm), float(p)


# ---------------- Stationary bootstrap ----------------

def stationary_bootstrap_indices(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """Return indices for one stationary bootstrap sample of length n with mean block length 1/p."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    for t in range(1, n):
        if rng.random() < p:
            idx[t] = rng.integers(0, n)
        else:
            idx[t] = (idx[t - 1] + 1) % n
    return idx


def stationary_bootstrap_ci(values: np.ndarray, statistic, B: int = 10_000,
                             p: float = 1 / 10, ci: float = 0.95,
                             seed: int = 0) -> tuple[float, float]:
    """Bootstrap confidence interval for a statistic of a time series."""
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = np.empty(B)
    for b in range(B):
        idx = stationary_bootstrap_indices(n, p, rng)
        boots[b] = statistic(values[idx])
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, 1 - (1 - ci) / 2))
    return lo, hi


# ---------------- Hansen's SPA (simplified) ----------------

def hansen_spa(loss_benchmark: np.ndarray, losses_alternatives: np.ndarray,
               B: int = 1_000, p: float = 1 / 10, seed: int = 0) -> float:
    """Simplified Hansen (2005) SPA p-value.

    Null: benchmark is not inferior to any alternative.
    `losses_alternatives` shape: (T, K) where K is number of alternatives.
    Implementation uses the "upper" p-value variant which is conservative.
    """
    rng = np.random.default_rng(seed)
    T, K = losses_alternatives.shape
    d = loss_benchmark[:, None] - losses_alternatives  # (T, K); positive means bench worse
    mean_d = d.mean(axis=0)
    var_d = d.var(axis=0, ddof=1)
    std_d = np.sqrt(var_d + 1e-12)
    # Studentized stats
    t = np.sqrt(T) * mean_d / std_d
    t_max = t.max()

    # Bootstrap under studentized null
    t_boot_max = np.empty(B)
    for b in range(B):
        idx = stationary_bootstrap_indices(T, p, rng)
        d_b = d[idx]
        tb = np.sqrt(T) * (d_b.mean(axis=0) - mean_d) / std_d
        t_boot_max[b] = tb.max()
    # p-value: P(t_boot_max >= t_max) under null
    p_val = float((t_boot_max >= t_max).mean())
    return p_val


# ---------------- Romano-Wolf stepwise ----------------

def romano_wolf_stepwise(stats_obs: np.ndarray, stats_boot: np.ndarray,
                          alpha: float = 0.05) -> np.ndarray:
    """Return boolean reject-vector for stepwise multiple testing.

    stats_obs: (K,) observed test statistics
    stats_boot: (B, K) bootstrap distribution of test statistics under null
    """
    K = len(stats_obs)
    rejected = np.zeros(K, dtype=bool)
    active = np.ones(K, dtype=bool)
    while True:
        if not active.any():
            break
        max_active_obs = stats_obs[active].max()
        max_active_boot = stats_boot[:, active].max(axis=1)
        critical = np.quantile(max_active_boot, 1 - alpha)
        newly_rejected = active & (stats_obs > critical)
        if not newly_rejected.any():
            break
        rejected |= newly_rejected
        active &= ~newly_rejected
    return rejected
