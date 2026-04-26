"""
Post-process the raw per-step returns saved by run_smoke_training.py into
correctly annualized metrics and produce a proper equity-curve figure.

Fixes two bugs in the raw dump:
  (1) Agent/ensemble returns are MONTHLY log returns but were annualized as if
      daily, producing absurd 1000%+ annualized returns.
  (2) Log vs simple returns were mixed.

Here we convert all strategies to a common monthly-simple-return basis, compute
metrics with freq=12, and save a cleaned summary table and equity-curve figure.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = ROOT / "results" / "smoke"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ---------------------------------------------------------------------------
# Load raw data
# ---------------------------------------------------------------------------
data = np.load(SMOKE_DIR / "daily_returns.npz")

# Classify each series: monthly log-returns (agents/ensembles) vs daily simple (baselines)
series_kind = {}
for k in data.files:
    if k.startswith("baseline_"):
        series_kind[k] = "daily_simple"
    else:
        series_kind[k] = "monthly_log"


# ---------------------------------------------------------------------------
# Convert everything to a common monthly-simple-returns frame
# ---------------------------------------------------------------------------
MONTHS_PER_YEAR = 12
TRADING_DAYS = 252


def monthly_simple_from_monthly_log(r):
    """Convert monthly log returns to monthly simple returns."""
    return np.exp(r) - 1.0


def monthly_simple_from_daily_simple(r):
    """Aggregate daily simple returns into monthly simple returns.

    We compound within each ~21-day block since we do not have date labels in
    the raw dump; this approximates monthly compounding of the full series.
    """
    r = np.asarray(r, dtype=float)
    block = 21
    n_full = (len(r) // block) * block
    r = r[:n_full].reshape(-1, block)
    # monthly simple return = prod(1+daily) - 1
    return np.prod(1.0 + r, axis=1) - 1.0


def annualized_return(monthly_simple):
    r = np.asarray(monthly_simple, dtype=float)
    n = len(r)
    total_gross = np.prod(1.0 + r)
    return total_gross ** (MONTHS_PER_YEAR / n) - 1.0


def annualized_vol(monthly_simple):
    return float(np.std(monthly_simple, ddof=1) * np.sqrt(MONTHS_PER_YEAR))


def sharpe(monthly_simple, rf_annual=0.0):
    r = np.asarray(monthly_simple, dtype=float)
    rf_monthly = rf_annual / MONTHS_PER_YEAR
    ex = r - rf_monthly
    sd = ex.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(ex.mean() / sd * np.sqrt(MONTHS_PER_YEAR))


def sortino(monthly_simple, rf_annual=0.0):
    r = np.asarray(monthly_simple, dtype=float)
    rf_monthly = rf_annual / MONTHS_PER_YEAR
    ex = r - rf_monthly
    downside = ex[ex < 0]
    if len(downside) < 2:
        return float("nan")
    sd = downside.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(ex.mean() / sd * np.sqrt(MONTHS_PER_YEAR))


def max_drawdown(monthly_simple):
    wealth = np.cumprod(1.0 + np.asarray(monthly_simple, dtype=float))
    peak = np.maximum.accumulate(wealth)
    return float((wealth / peak - 1.0).min())


def cvar(monthly_simple, alpha=0.05):
    r = np.asarray(monthly_simple, dtype=float)
    loss = -r
    q = np.quantile(loss, 1 - alpha)
    tail = loss[loss >= q]
    if len(tail) == 0:
        return 0.0
    return -float(tail.mean())


# ---------------------------------------------------------------------------
# Build metrics table
# ---------------------------------------------------------------------------
monthly = {}
for k in data.files:
    raw = data[k]
    if series_kind[k] == "monthly_log":
        monthly[k] = monthly_simple_from_monthly_log(raw)
    else:
        monthly[k] = monthly_simple_from_daily_simple(raw)

# Now all are monthly simple returns but with potentially different lengths
# (baselines have 35 months, agents have 31). For fair comparison, align to
# the last 31 months (matches the 2023-2025 out-of-sample test window).
min_len = min(len(v) for v in monthly.values())
# Take the last min_len months for each to align tests
aligned = {k: v[-min_len:] for k, v in monthly.items()}

rows = []
for k, r in aligned.items():
    rows.append({
        "strategy": k,
        "ann_return":   annualized_return(r),
        "ann_vol":      annualized_vol(r),
        "sharpe":       sharpe(r),
        "sortino":      sortino(r),
        "max_drawdown": max_drawdown(r),
        "cvar_5":       cvar(r, 0.05),
        "n_months":     len(r),
    })

df = pd.DataFrame(rows).set_index("strategy")

# Pretty print
print(f"\nAll strategies aligned to last {min_len} months (2023-2025 out of sample):\n")
print(f"  {'Strategy':<35}  {'AnnRet':>8}  {'AnnVol':>8}  {'Sharpe':>7}  {'Sortino':>8}  {'MaxDD':>8}  {'CVaR5':>8}")
for k, row in df.iterrows():
    print(f"  {k:<35}  {row['ann_return']:>7.2%}  {row['ann_vol']:>7.2%}  "
          f"{row['sharpe']:>7.2f}  {row['sortino']:>8.2f}  "
          f"{row['max_drawdown']:>7.2%}  {row['cvar_5']:>7.2%}")

# Save
df.to_csv(SMOKE_DIR / "metrics.csv")
with open(SMOKE_DIR / "metrics.json", "w") as f:
    json.dump({k: {c: float(v) for c, v in row.items()} for k, row in df.iterrows()},
              f, indent=2, default=float)

# ---------------------------------------------------------------------------
# Equity-curve figure
# ---------------------------------------------------------------------------
print("\n[plot] building equity-curve figure...")

# Build a synthetic monthly date index covering Jan 2023 to Nov 2025 (~35 months)
date_index = pd.date_range("2023-01-31", periods=min_len, freq="ME")

fig, ax = plt.subplots(figsize=(7.0, 3.2))
palette = {
    "baseline_equal_weight":          ("#1f4e79", "Equal-weight 1/N"),
    "baseline_min_variance":          ("#7a3a3a", "Min-variance"),
    "agent_ppo":                      ("#d17a22", "PPO"),
    "agent_a2c":                      ("#a57a3a", "A2C"),
    "agent_ddpg":                     ("#5a7a4a", "DDPG"),
    "agent_sac":                      ("#3a6a8a", "SAC"),
    "agent_td3":                      ("#7a4a7a", "TD3"),
    "ensemble_equal_weight":          ("#444444", "Equal-weight ensemble"),
    "ensemble_yang_static":           ("#8a5a2a", "Yang et al.\\ static ens."),
    "ensemble_regime_conditional":    ("#2a5a2a", "Regime-cond.\\ ens.\\ (ours)"),
}

for k in ["baseline_equal_weight", "baseline_min_variance",
          "agent_ppo", "agent_a2c", "agent_ddpg", "agent_sac", "agent_td3",
          "ensemble_yang_static", "ensemble_regime_conditional"]:
    if k not in aligned:
        continue
    wealth = np.cumprod(1.0 + aligned[k])
    color, label = palette[k]
    lw = 1.8 if k.startswith("ensemble_regime") else 1.2
    alpha = 1.0 if ("ensemble" in k or k.startswith("baseline")) else 0.7
    ls = "-" if ("ensemble" in k or k.startswith("baseline")) else "--"
    ax.plot(date_index, wealth, color=color, lw=lw, alpha=alpha, ls=ls, label=label)

# Shade regimes
for s, e, c in [("2023-01-01", "2023-12-31", "#dff0d8")]:
    ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=c, alpha=0.35, lw=0)

ax.set_xlim(date_index.min(), date_index.max())
ax.set_ylabel("Wealth (initial \\$1)")
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=7)
ax.xaxis.set_major_locator(mdates.YearLocator(1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_drl_equity.pdf", bbox_inches="tight")
plt.close(fig)

print(f"Saved: {FIG_DIR / 'fig_drl_equity.pdf'}")
print(f"Saved: {SMOKE_DIR / 'metrics.csv'}")
print(f"Saved: {SMOKE_DIR / 'metrics.json'}")
