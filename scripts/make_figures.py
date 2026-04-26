"""
Generate every figure that the paper can show with real data, no DRL training
required. Saves PDFs into paper/figures/ where main.tex picks them up.

Figures produced:
  fig_regime_timeline.pdf   HMM filtered posterior over regimes 2010-2025
  fig_turbulence.pdf        Kritzman financial turbulence index timeline
  fig_walkforward.pdf       Walk-forward train/val/test schematic
  fig_baselines.pdf         Cumulative returns of classical baselines, 2016-2025
  fig_features_panel.pdf    Macro & stress feature panel (VIX, term/credit spread)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code.data.fetch import fetch_all
from code.data.features import regime_features
from code.regime.hmm_regime import HMMRegimeModel


OUT = Path(__file__).resolve().parents[1] / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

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


REGIME_BANDS = [
    ("COVID-19 shock", "2020-02-15", "2020-04-15", "#fde0dc"),
    ("2022 tightening cycle", "2022-01-01", "2022-12-31", "#dde6f5"),
    ("2023-2025 AI rally", "2023-01-01", "2025-12-31", "#dff0d8"),
]


def shade_regimes(ax):
    for label, s, e, color in REGIME_BANDS:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                   color=color, alpha=0.55, lw=0)
    ax.text(pd.Timestamp("2020-03-01"), ax.get_ylim()[1] * 0.92,
            "COVID-19", fontsize=7, ha="left", color="#a14040")
    ax.text(pd.Timestamp("2022-06-01"), ax.get_ylim()[1] * 0.92,
            "2022 bear", fontsize=7, ha="center", color="#3a4a7a")
    ax.text(pd.Timestamp("2024-01-01"), ax.get_ylim()[1] * 0.92,
            "AI rally", fontsize=7, ha="center", color="#3a6a3a")


# ---------------------------------------------------------------------------
# Load data once
# ---------------------------------------------------------------------------
print("[1/5] Loading data...")
prices, macro = fetch_all(universe="djia", start="2010-01-01", end="2025-12-31")
spy_proxy = prices.mean(axis=1)
feats = regime_features(spy_proxy, macro)

# Train HMM on 2010-2019, then infer through 2025
print("[2/5] Fitting HMM regime model...")
train = feats.loc["2010":"2019"].dropna()
hmm = HMMRegimeModel(n_regimes=3, seed=42).fit(train)
post = hmm.filtered_posterior(feats.dropna())


# ---------------------------------------------------------------------------
# Figure 1: HMM regime posterior over time
# ---------------------------------------------------------------------------
print("[3/5] Plotting fig_regime_timeline...")
fig, ax = plt.subplots(figsize=(7.0, 2.3))
ax.stackplot(post.index, post.T.values,
             labels=["Low-risk regime", "Medium regime", "High-risk regime"],
             colors=["#a8d8a8", "#f3e08c", "#e88f8f"], alpha=0.95, lw=0)
ax.set_xlim(post.index.min(), post.index.max())
ax.set_ylim(0, 1)
ax.set_ylabel("Filtered $\\hat{q}_t$")
ax.set_xlabel("")
ax.legend(loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0, 1.18))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(OUT / "fig_regime_timeline.pdf", bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Financial turbulence index
# ---------------------------------------------------------------------------
print("[4/5] Plotting fig_turbulence...")
fig, ax = plt.subplots(figsize=(7.0, 2.0))
turb = feats["financial_turbulence"].dropna()
ax.fill_between(turb.index, 0, turb.values, color="#a23b3b", alpha=0.6, lw=0)
ax.plot(turb.index, turb.values, color="#7a1f1f", lw=0.6)
ax.set_xlim(turb.index.min(), turb.index.max())
ax.set_ylabel("Turbulence (z$^2$)")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(OUT / "fig_turbulence.pdf", bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Walk-forward schematic
# ---------------------------------------------------------------------------
print("[5/5] Plotting fig_walkforward and fig_baselines...")
fig, ax = plt.subplots(figsize=(7.0, 2.4))
n_folds = 10
first_test = 2016
for i in range(n_folds):
    test_year = first_test + i
    train_start = test_year - 6
    val_start = test_year - 1
    val_end = test_year - 1
    test_start = test_year
    y = n_folds - i
    ax.barh(y, val_start - train_start, left=train_start, color="#a3c4e8", lw=0)
    ax.barh(y, 1, left=val_start, color="#f3d27a", lw=0)
    ax.barh(y, 1, left=test_start, color="#e88f8f", lw=0)
    ax.text(train_start - 0.2, y, f"Fold {i+1:02d}", ha="right", va="center", fontsize=7)
ax.set_xlim(2009.5, 2026.5)
ax.set_yticks([])
ax.set_xlabel("Year")
ax.set_xticks(range(2010, 2027))
# Custom legend
from matplotlib.patches import Patch
legend_patches = [
    Patch(color="#a3c4e8", label="Train (5y)"),
    Patch(color="#f3d27a", label="Validation (1y)"),
    Patch(color="#e88f8f", label="Test (1y, out of sample)"),
]
ax.legend(handles=legend_patches, loc="upper left", ncol=3, frameon=False,
          bbox_to_anchor=(0, 1.15))
ax.spines["left"].set_visible(False)
ax.grid(False)
fig.tight_layout()
fig.savefig(OUT / "fig_walkforward.pdf", bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Classical baselines (real backtest, no DRL needed)
# ---------------------------------------------------------------------------
test_start = "2016-01-01"
test_end   = "2025-12-31"
prices_test = prices.loc[test_start:test_end]
returns = prices_test.pct_change().fillna(0.0)
N = returns.shape[1]

# 1. Buy-and-hold equal-weight DJIA proxy
ew_returns = returns.mean(axis=1)
ew_wealth = (1.0 + ew_returns).cumprod()

# 2. Minimum variance with monthly rebalance
def min_var_weights(cov):
    inv = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))
    w = inv @ np.ones(cov.shape[0])
    w = np.maximum(w, 0)  # long only
    if w.sum() == 0:
        w = np.ones(cov.shape[0]) / cov.shape[0]
    return w / w.sum()

month_ends = returns.resample("ME").last().index
mv_wealth = pd.Series(1.0, index=returns.index)
mv_w = np.ones(N) / N
last_rb = returns.index[0]
cov_lookback = 63  # days
for date in returns.index[1:]:
    # Rebalance on month-end if we have enough lookback
    if date in month_ends:
        recent = returns.loc[:date].iloc[-cov_lookback:]
        if len(recent) >= cov_lookback:
            mv_w = min_var_weights(np.cov(recent.values.T))
    daily_r = (mv_w * returns.loc[date].values).sum()
    mv_wealth.loc[date] = mv_wealth.loc[last_rb] * (1.0 + daily_r) if last_rb == date else mv_wealth[returns.index[returns.index.get_loc(date) - 1]] * (1.0 + daily_r)
    last_rb = date

# Cleaner re-do using cumprod after computing daily portfolio returns
mv_w = np.ones(N) / N
mv_daily = []
for date in returns.index:
    if date in month_ends:
        recent = returns.loc[:date].iloc[-cov_lookback:]
        if len(recent) >= cov_lookback:
            mv_w = min_var_weights(np.cov(recent.values.T))
    mv_daily.append((mv_w * returns.loc[date].values).sum())
mv_returns = pd.Series(mv_daily, index=returns.index)
mv_wealth = (1.0 + mv_returns).cumprod()

# 3. Momentum top-K (top 5 by 252d momentum, equal weight)
mom_w = np.ones(N) / N
mom_daily = []
for date in returns.index:
    if date in month_ends:
        recent = returns.loc[:date]
        if len(recent) >= 252:
            mom = recent.iloc[-252:].sum().values
            top_k = np.argsort(mom)[-5:]
            new_w = np.zeros(N)
            new_w[top_k] = 1.0 / 5
            mom_w = new_w
    mom_daily.append((mom_w * returns.loc[date].values).sum())
mom_returns = pd.Series(mom_daily, index=returns.index)
mom_wealth = (1.0 + mom_returns).cumprod()

fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.plot(ew_wealth.index, ew_wealth.values, label="Equal-weight 1/N", color="#1f4e79", lw=1.4)
ax.plot(mv_wealth.index, mv_wealth.values, label="Min-variance (monthly)", color="#7a3a3a", lw=1.4)
ax.plot(mom_wealth.index, mom_wealth.values, label="Momentum top-5", color="#3a7a3a", lw=1.4)
shade_regimes(ax)
ax.set_xlim(ew_wealth.index.min(), ew_wealth.index.max())
ax.set_ylabel("Wealth (initial \\$1)")
ax.legend(loc="upper left", frameon=False)
ax.xaxis.set_major_locator(mdates.YearLocator(1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.autofmt_xdate(rotation=0)
fig.tight_layout()
fig.savefig(OUT / "fig_baselines.pdf", bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Macro feature panel
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.0), sharex=True)
m = macro.loc["2010":"2025"]

axes[0].plot(m.index, m["vix"], color="#7a1f1f", lw=0.8)
axes[0].set_ylabel("VIX")
axes[1].plot(m.index, m["term_spread"], color="#1f4e7a", lw=0.8)
axes[1].axhline(0, color="black", lw=0.3, ls="--")
axes[1].set_ylabel("Term spread (10y - 3m)")
axes[2].plot(m.index, m["credit_spread"], color="#3a3a3a", lw=0.8)
axes[2].set_ylabel("Credit spread (BAA - 10y)")
axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(OUT / "fig_features_panel.pdf", bbox_inches="tight")
plt.close(fig)


print()
print("All figures written to:", OUT)
for f in sorted(OUT.glob("*.pdf")):
    print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Also dump a small table of summary statistics for the paper
# ---------------------------------------------------------------------------
def annualized_stats(r):
    ann_ret = (1 + r).prod() ** (252 / len(r)) - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else float("nan")
    wealth = (1 + r).cumprod()
    peak = wealth.cummax()
    dd = (wealth / peak - 1).min()
    return ann_ret, ann_vol, sharpe, dd

rows = []
for name, r in [("Equal-weight 1/N", ew_returns),
                ("Min-variance",     mv_returns),
                ("Momentum top-5",   mom_returns)]:
    ar, av, sr, dd = annualized_stats(r)
    rows.append((name, ar, av, sr, dd))

print("\nClassical baselines, 2016-2025 out of sample:")
print(f"  {'Strategy':<22} {'AnnRet':>8} {'AnnVol':>8} {'Sharpe':>8} {'MaxDD':>8}")
for name, ar, av, sr, dd in rows:
    print(f"  {name:<22} {ar:>8.2%} {av:>8.2%} {sr:>8.2f} {dd:>8.2%}")
