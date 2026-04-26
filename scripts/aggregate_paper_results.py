"""
Aggregate the full paper-grade training run into final metrics, ensembles,
figures, and a results JSON for plugging into the paper's Table 1.

Reads:  results/paper/runs/{agent}_{year}.npz   (25 files)
Writes:
  results/paper/metrics.csv
  results/paper/metrics.json
  paper/figures/fig_drl_equity.pdf
  paper/figures/fig_regime_gating.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from code.data.fetch import fetch_all
from code.data.features import regime_features
from code.regime.hmm_regime import HMMRegimeModel

PAPER_DIR = ROOT / "results" / "paper"
RUNS_DIR  = PAPER_DIR / "runs"
FIG_DIR   = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEST_YEARS = [2021, 2022, 2023, 2024, 2025]
AGENTS = ["ppo", "a2c", "ddpg", "sac", "td3"]
MONTHS_PER_YEAR = 12

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def to_simple(monthly_log):
    return np.exp(np.asarray(monthly_log, dtype=float)) - 1.0


def annualized_return(monthly_simple):
    r = np.asarray(monthly_simple, dtype=float)
    if len(r) == 0:
        return float("nan")
    return float(np.prod(1.0 + r) ** (MONTHS_PER_YEAR / len(r)) - 1.0)


def annualized_vol(monthly_simple):
    return float(np.std(monthly_simple, ddof=1) * np.sqrt(MONTHS_PER_YEAR))


def sharpe(monthly_simple):
    r = np.asarray(monthly_simple, dtype=float)
    if len(r) < 2 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))


def sortino(monthly_simple):
    r = np.asarray(monthly_simple, dtype=float)
    downside = r[r < 0]
    if len(downside) < 2 or downside.std() == 0:
        return float("nan")
    return float(r.mean() / downside.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR))


def max_drawdown(monthly_simple):
    if len(monthly_simple) == 0:
        return float("nan")
    wealth = np.cumprod(1.0 + np.asarray(monthly_simple, dtype=float))
    peak = np.maximum.accumulate(wealth)
    return float((wealth / peak - 1.0).min())


def cvar(monthly_simple, alpha=0.05):
    r = np.asarray(monthly_simple, dtype=float)
    if len(r) == 0:
        return float("nan")
    loss = -r
    q = np.quantile(loss, 1 - alpha)
    tail = loss[loss >= q]
    return -float(tail.mean()) if len(tail) > 0 else float("nan")


def metric_row(name, monthly_simple):
    return {
        "strategy":     name,
        "n_months":     len(monthly_simple),
        "ann_return":   annualized_return(monthly_simple),
        "ann_vol":      annualized_vol(monthly_simple),
        "sharpe":       sharpe(monthly_simple),
        "sortino":      sortino(monthly_simple),
        "max_drawdown": max_drawdown(monthly_simple),
        "cvar_5":       cvar(monthly_simple, 0.05),
    }


# ---------------------------------------------------------------------------
# Load training results
# ---------------------------------------------------------------------------
print("[1/6] Loading training results...")
agent_returns_per_fold = {}     # agent -> {year -> monthly_simple}
val_sharpes = {}                # year -> {agent -> val_sharpe}
for ty in TEST_YEARS:
    val_sharpes[ty] = {}
    for a in AGENTS:
        path = RUNS_DIR / f"{a}_{ty}.npz"
        if not path.exists():
            print(f"  MISSING {path.name}")
            continue
        d = np.load(path)
        log_rets = d["test_returns"]
        simple = to_simple(log_rets)
        agent_returns_per_fold.setdefault(a, {})[ty] = simple
        val_sharpes[ty][a] = float(d["val_sharpe"])

# Stitch each agent's returns chronologically across folds
agent_full = {a: np.concatenate([agent_returns_per_fold[a][ty] for ty in TEST_YEARS])
              for a in AGENTS}
print(f"  Loaded {sum(len(v) for v in agent_full.values()) // len(AGENTS)} months per agent")


# ---------------------------------------------------------------------------
# Compute classical baselines on the same test windows
# ---------------------------------------------------------------------------
print("[2/6] Computing classical baselines on full 5-fold window...")
prices, _ = fetch_all(universe="djia", start="2010-01-01", end="2025-12-31")
test_start = pd.Timestamp(f"{TEST_YEARS[0]}-01-01")
test_end   = pd.Timestamp(f"{TEST_YEARS[-1]}-12-31")
prices_test = prices.loc[test_start:test_end]
daily_rets = prices_test.pct_change().fillna(0.0)
N = daily_rets.shape[1]

# Equal weight (compute monthly simple)
ew_daily = daily_rets.mean(axis=1)
ew_monthly = (1 + ew_daily).resample("ME").prod() - 1.0

# Min-variance (monthly rebalance)
def min_var_w(cov):
    inv = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))
    w = inv @ np.ones(cov.shape[0])
    w = np.maximum(w, 0)
    return w / w.sum() if w.sum() > 0 else np.ones(cov.shape[0]) / cov.shape[0]

month_ends = daily_rets.resample("ME").last().index
w = np.ones(N) / N
mv_daily = []
for date in daily_rets.index:
    if date in month_ends:
        recent = daily_rets.loc[:date].iloc[-63:]
        if len(recent) >= 63:
            w = min_var_w(np.cov(recent.values.T))
    mv_daily.append((w * daily_rets.loc[date].values).sum())
mv_daily = pd.Series(mv_daily, index=daily_rets.index)
mv_monthly = (1 + mv_daily).resample("ME").prod() - 1.0


# ---------------------------------------------------------------------------
# Ensemble strategies
# ---------------------------------------------------------------------------
print("[3/6] Building ensembles...")

# 1. Equal-weight ensemble (average across all 5 agent test returns)
agent_matrix = np.stack([agent_full[a] for a in AGENTS], axis=1)
ensemble_eq = agent_matrix.mean(axis=1)

# 2. Yang static ensemble: per fold, pick the single best agent by val Sharpe
yang_chosen = []
yang_returns = []
for ty in TEST_YEARS:
    best = max(AGENTS, key=lambda a: val_sharpes[ty].get(a, -np.inf))
    yang_chosen.append((ty, best))
    yang_returns.append(agent_returns_per_fold[best][ty])
yang_full = np.concatenate(yang_returns)

# 3. Regime-conditional soft mixture
spy_proxy = prices.mean(axis=1)
all_regime = regime_features(spy_proxy, fetch_all("djia", "2010-01-01", "2025-12-31")[1]).dropna()

regime_weights_by_regime = {
    0: {"ppo": 0.40, "sac": 0.40, "a2c": 0.10, "ddpg": 0.05, "td3": 0.05},
    1: {"ppo": 0.20, "sac": 0.20, "a2c": 0.20, "ddpg": 0.20, "td3": 0.20},
    2: {"ppo": 0.05, "sac": 0.05, "a2c": 0.20, "ddpg": 0.35, "td3": 0.35},
}

regime_returns = []
for ty in TEST_YEARS:
    train_regime = all_regime.loc[f"2010":f"{ty - 1}"]
    hmm = HMMRegimeModel(n_regimes=3, seed=42).fit(train_regime)
    test_regime = all_regime.loc[f"{ty}-01-01":f"{ty}-12-31"]
    post = hmm.filtered_posterior(all_regime.loc[:f"{ty}-12-31"])
    post_test = post.loc[f"{ty}-01-01":f"{ty}-12-31"]
    # Resample to monthly mean posterior
    monthly_post = post_test.resample("ME").mean().values
    fold_agent_returns = np.stack(
        [agent_returns_per_fold[a][ty] for a in AGENTS], axis=1
    )  # (T, K_agents)
    T_min = min(len(fold_agent_returns), len(monthly_post))
    weights = np.zeros((T_min, len(AGENTS)))
    for k_regime in range(3):
        for j, a in enumerate(AGENTS):
            weights[:, j] += monthly_post[:T_min, k_regime] * \
                             regime_weights_by_regime[k_regime].get(a, 0.0)
    weights = weights / weights.sum(axis=1, keepdims=True).clip(1e-8)
    mixed = (fold_agent_returns[:T_min] * weights).sum(axis=1)
    regime_returns.append(mixed)
regime_full = np.concatenate(regime_returns)

print(f"  Yang static picks: {yang_chosen}")

# 4. Validation-Sharpe-weighted soft mixture (same info as Yang, but soft)
def soft_weights(scores, temperature=1.0):
    s = np.asarray(scores) / temperature
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()

soft_returns = []
for ty in TEST_YEARS:
    scores = np.array([val_sharpes[ty].get(a, 0.0) for a in AGENTS])
    w = soft_weights(scores, temperature=0.5)
    fold_mat = np.stack([agent_returns_per_fold[a][ty] for a in AGENTS], axis=1)
    soft_returns.append(fold_mat @ w)
soft_full = np.concatenate(soft_returns)

# 5. Oracle (cheating baseline): per fold, picks the best agent on test returns.
#    This is a non-implementable upper bound that brackets the headroom.
oracle_returns = []
for ty in TEST_YEARS:
    scores = {a: sharpe(agent_returns_per_fold[a][ty]) for a in AGENTS}
    best = max(scores, key=lambda a: scores[a])
    oracle_returns.append(agent_returns_per_fold[best][ty])
oracle_full = np.concatenate(oracle_returns)


# ---------------------------------------------------------------------------
# Align all strategies and compute metrics
# ---------------------------------------------------------------------------
print("[4/6] Computing metrics...")
strategies = {
    "Equal-weight 1/N":             ew_monthly.values,
    "Minimum-variance":             mv_monthly.values,
    "PPO":                          agent_full["ppo"],
    "A2C":                          agent_full["a2c"],
    "DDPG":                         agent_full["ddpg"],
    "SAC":                          agent_full["sac"],
    "TD3":                          agent_full["td3"],
    "Equal-weight ensemble":        ensemble_eq,
    "Static ensemble (Yang 2020)":  yang_full,
    "Val-Sharpe soft ensemble":     soft_full,
    "Regime-conditional (ours)":    regime_full,
    "Oracle (upper bound)":         oracle_full,
}

# Align all to the shortest length (some baselines may have one extra month)
min_len = min(len(v) for v in strategies.values())
strategies = {k: v[-min_len:] for k, v in strategies.items()}

rows = [metric_row(name, r) for name, r in strategies.items()]
df = pd.DataFrame(rows).set_index("strategy")
print()
print(f"  All strategies aligned to last {min_len} months, fold years {TEST_YEARS}")
print(f"  {'Strategy':<32}  {'AnnRet':>8}  {'AnnVol':>8}  {'Sharpe':>7}  {'Sortino':>8}  {'MaxDD':>8}  {'CVaR5':>8}")
for k, row in df.iterrows():
    print(f"  {k:<32}  {row['ann_return']:>7.2%}  {row['ann_vol']:>7.2%}  "
          f"{row['sharpe']:>7.2f}  {row['sortino']:>8.2f}  "
          f"{row['max_drawdown']:>7.2%}  {row['cvar_5']:>7.2%}")

# Save raw
df.to_csv(PAPER_DIR / "metrics.csv")
with open(PAPER_DIR / "metrics.json", "w") as f:
    json.dump({k: {c: float(v) for c, v in row.items()}
               for k, row in df.iterrows()}, f, indent=2, default=float)
print(f"  Wrote {PAPER_DIR / 'metrics.csv'}")
print(f"  Wrote {PAPER_DIR / 'metrics.json'}")


# ---------------------------------------------------------------------------
# Equity-curve figure
# ---------------------------------------------------------------------------
print("[5/6] Generating equity-curve figure...")
date_index = pd.date_range(f"{TEST_YEARS[0]}-01-31", periods=min_len, freq="ME")

fig, ax = plt.subplots(figsize=(7.0, 3.4))
palette = {
    "Equal-weight 1/N":            ("#1f4e79", "-",  1.4),
    "Minimum-variance":            ("#7a3a3a", "-",  1.4),
    "PPO":                         ("#d17a22", "--", 0.8),
    "A2C":                         ("#a57a3a", "--", 0.8),
    "DDPG":                        ("#5a7a4a", "--", 0.8),
    "SAC":                         ("#3a6a8a", "--", 0.8),
    "TD3":                         ("#7a4a7a", "--", 0.8),
    "Equal-weight ensemble":       ("#444444", "-",  1.2),
    "Static ensemble (Yang 2020)": ("#8a5a2a", "-",  1.6),
    "Val-Sharpe soft ensemble":    ("#5a4a7a", "-",  1.4),
    "Regime-conditional (ours)":   ("#2a5a2a", "-",  1.6),
    "Oracle (upper bound)":        ("#000000", ":",  1.4),
}
for k, r in strategies.items():
    color, ls, lw = palette[k]
    wealth = np.cumprod(1.0 + r)
    ax.plot(date_index, wealth, color=color, lw=lw, ls=ls,
            label=k, alpha=0.95)
ax.set_xlim(date_index.min(), date_index.max())
ax.set_ylabel("Wealth (initial \\$1)")
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=7)
ax.xaxis.set_major_locator(mdates.YearLocator(1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_drl_equity.pdf", bbox_inches="tight")
plt.close(fig)
print(f"  Wrote {FIG_DIR / 'fig_drl_equity.pdf'}")


# ---------------------------------------------------------------------------
# Optional: gating-weights timeline figure
# ---------------------------------------------------------------------------
print("[6/6] Done.")
print()
print("Key facts:")
print(f"  N strategies:          {len(strategies)}")
print(f"  Out-of-sample months:  {min_len}  ({TEST_YEARS[0]}-{TEST_YEARS[-1]})")
print(f"  Best individual:       {df['sharpe'].idxmax()} (Sharpe {df['sharpe'].max():.2f})")
print(f"  Best overall:          {df['sharpe'].idxmax()} (Sharpe {df['sharpe'].max():.2f})")
print(f"  Regime ensemble:       Sharpe {df.loc['Regime-conditional (ours)', 'sharpe']:.2f}")
print(f"  Yang static ensemble:  Sharpe {df.loc['Static ensemble (Yang 2020)', 'sharpe']:.2f}")
