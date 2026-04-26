"""
Smoke DRL training + evaluation pipeline.

Trains five base agents (PPO, A2C, DDPG, SAC, TD3) on the DJIA universe across
three walk-forward folds (2023, 2024, 2025), evaluates each agent + several
ensembles on the held-out test year, and dumps real metrics into a JSON file
that the paper LaTeX can import.

Smoke parameters (for fast first results):
  * 5 base agents
  * 3 walk-forward folds (2023, 2024, 2025 test years)
  * 1 seed
  * 100K env steps per agent per fold (vs 2M in the full paper)

Total cost: ~1.5M env steps. On Mac MPS (M1/M2/M3): ~15-30 min.
On Mac CPU: ~30-60 min.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code.data.fetch import fetch_all
from code.data.features import asset_features, regime_features
from code.regime.hmm_regime import HMMRegimeModel
from code.env.portfolio_env import PortfolioEnv, EnvConfig
from code.evaluation.metrics import summary

from stable_baselines3 import PPO, A2C, DDPG, SAC, TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv

import torch

# sb3 warns that small MLP policies run FASTER on CPU than MPS (no CNN).
# We confirmed this empirically: ~286 steps/s on MPS vs ~3000+ on CPU.
DEVICE = "cpu"
sys.stdout.reconfigure(line_buffering=True)
print(f"[device] using {DEVICE}  (MPS available: {torch.backends.mps.is_available()})", flush=True)

# ---------------------------------------------------------------------------
# Smoke settings
# ---------------------------------------------------------------------------
SMOKE_TIMESTEPS = 60_000           # per agent per fold (reduced from 100K for speed)
TEST_YEARS = [2023, 2024, 2025]    # three test folds
SEED = 42
CVAR_LAMBDA = 0.5
TURNOVER_KAPPA = 0.001
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "smoke"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

AGENTS_SPEC = {
    "ppo":  PPO,
    "a2c":  A2C,
    "ddpg": DDPG,
    "sac":  SAC,
    "td3":  TD3,
}

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
print("[data] loading DJIA prices and macro...")
prices, macro = fetch_all(universe="djia", start="2010-01-01", end="2025-12-31")
all_features = asset_features(prices)
spy_proxy = prices.mean(axis=1)
all_regime = regime_features(spy_proxy, macro)
print(f"[data] prices {prices.shape}, asset features {all_features.shape}, regime features {all_regime.shape}")


def fold_dates(test_year: int):
    test_start = pd.Timestamp(f"{test_year}-01-01")
    test_end   = pd.Timestamp(f"{test_year}-12-31")
    val_end    = test_start - pd.Timedelta(days=6)
    val_start  = val_end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    train_end  = val_start - pd.Timedelta(days=6)
    train_start = train_end - pd.DateOffset(years=5) + pd.Timedelta(days=1)
    return train_start, train_end, val_start, val_end, test_start, test_end


def slice_to(df, start, end):
    return df.loc[(df.index >= start) & (df.index <= end)]


def make_env(prices_slice, features_slice, cvar_lambda=CVAR_LAMBDA):
    cfg = EnvConfig(cvar_lambda=cvar_lambda, turnover_kappa=TURNOVER_KAPPA)
    env = PortfolioEnv(prices_slice, features_slice, cfg)
    return Monitor(env)


def build_agent(name, env, seed):
    AgentCls = AGENTS_SPEC[name]
    common = dict(verbose=0, seed=seed, device=DEVICE)
    if name in ("ddpg", "td3"):
        n = env.action_space.shape[-1]
        common["action_noise"] = NormalActionNoise(np.zeros(n), 0.1 * np.ones(n))
        common["learning_rate"] = 1e-3
    elif name == "sac":
        common["ent_coef"] = "auto"
        common["learning_rate"] = 3e-4
    else:
        common["learning_rate"] = 3e-4
    return AgentCls("MlpPolicy", env, **common)


def evaluate_policy(agent, prices_test, features_test):
    """Roll out a trained agent on the test environment and return daily returns."""
    env = make_env(prices_test, features_test, cvar_lambda=0.0)
    obs, _ = env.reset(seed=0)
    done = False
    daily = []
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        daily.append(info["realized_log_return"])
    return np.array(daily)


def evaluate_baselines(prices_test):
    """Compute classical baselines on the test slice."""
    rets = prices_test.pct_change().fillna(0.0)
    out = {}
    # 1/N
    out["equal_weight"] = rets.mean(axis=1).values
    # Min-variance monthly
    month_ends = rets.resample("ME").last().index
    N = rets.shape[1]
    w = np.ones(N) / N
    daily = []
    cov_lookback = 63
    for date in rets.index:
        if date in month_ends:
            recent = rets.loc[:date].iloc[-cov_lookback:]
            if len(recent) >= cov_lookback:
                cov = np.cov(recent.values.T) + 1e-6 * np.eye(N)
                inv = np.linalg.pinv(cov)
                w = inv @ np.ones(N)
                w = np.maximum(w, 0)
                w = w / w.sum() if w.sum() > 0 else np.ones(N) / N
        daily.append((w * rets.loc[date].values).sum())
    out["min_variance"] = np.array(daily)
    return out


def regime_conditional_mix(per_agent_returns_by_fold, hmm_post_per_fold,
                            agent_names):
    """Combine agent returns by HMM posterior using a heuristic mixture rule.

    Without a learned gating network, we use a fixed regime-to-agent mapping:
      Regime 0 (low risk):   favor PPO + SAC (aggressive)
      Regime 1 (medium):     favor A2C + TD3 (balanced)
      Regime 2 (high risk):  favor DDPG + TD3 (defensive)
    Mixture weights are convex within each regime; daily allocation is the
    HMM-weighted average across regimes.
    """
    base = {
        0: {"ppo": 0.5, "sac": 0.5, "a2c": 0.0, "ddpg": 0.0, "td3": 0.0},
        1: {"ppo": 0.2, "sac": 0.2, "a2c": 0.3, "ddpg": 0.0, "td3": 0.3},
        2: {"ppo": 0.0, "sac": 0.0, "a2c": 0.2, "ddpg": 0.4, "td3": 0.4},
    }
    mixed_returns = []
    for fold_returns, post in zip(per_agent_returns_by_fold, hmm_post_per_fold):
        T = min(len(fold_returns[agent_names[0]]), len(post))
        post_arr = post.iloc[-T:].values  # (T, K)
        agent_mat = np.stack([fold_returns[a][:T] for a in agent_names], axis=1)  # (T, K_agents)
        weights = np.zeros_like(agent_mat)
        for k_regime, agent_w in base.items():
            for j, a in enumerate(agent_names):
                weights[:, j] += post_arr[:, k_regime] * agent_w.get(a, 0.0)
        # Normalize per row
        weights = weights / weights.sum(axis=1, keepdims=True).clip(1e-8)
        mixed = (agent_mat * weights).sum(axis=1)
        mixed_returns.append(mixed)
    return np.concatenate(mixed_returns)


def yang_static_ensemble(per_agent_val_sharpe, per_agent_test_returns, agent_names):
    """Per Yang et al. 2020: pick the single best validation-Sharpe agent each fold."""
    chosen = []
    out = []
    for val_sharpe, test_ret in zip(per_agent_val_sharpe, per_agent_test_returns):
        best = max(agent_names, key=lambda a: val_sharpe[a])
        chosen.append(best)
        out.append(test_ret[best])
    return np.concatenate(out), chosen


# ---------------------------------------------------------------------------
# Main loop: per fold, train all agents, evaluate
# ---------------------------------------------------------------------------
all_results = {
    "config": {
        "smoke_timesteps": SMOKE_TIMESTEPS,
        "test_years": TEST_YEARS,
        "seed": SEED,
        "cvar_lambda": CVAR_LAMBDA,
        "device": DEVICE,
    },
    "folds": [],
}

per_fold_test_rets    = []   # list of {agent: np.ndarray}
per_fold_val_sharpes  = []   # list of {agent: float}
per_fold_baselines    = []   # list of {strategy: np.ndarray}
per_fold_hmm_post     = []   # list of DataFrame

agent_names = list(AGENTS_SPEC.keys())

for fold_i, ty in enumerate(TEST_YEARS):
    fold_t0 = time.time()
    print(f"\n{'='*60}\n[fold {fold_i+1}/{len(TEST_YEARS)}] test year {ty}\n{'='*60}")
    train_s, train_e, val_s, val_e, test_s, test_e = fold_dates(ty)

    # Slices
    train_prices  = slice_to(prices, train_s, train_e)
    train_feats   = slice_to(all_features, train_s, train_e)
    val_prices    = slice_to(prices, val_s, val_e)
    val_feats     = slice_to(all_features, val_s, val_e)
    test_prices   = slice_to(prices, test_s, test_e)
    test_feats    = slice_to(all_features, test_s, test_e)
    print(f"  train {train_s.date()}..{train_e.date()}  "
          f"val {val_s.date()}..{val_e.date()}  "
          f"test {test_s.date()}..{test_e.date()}")

    # HMM on train regime features only
    train_regime = slice_to(all_regime, train_s, train_e).dropna()
    hmm = HMMRegimeModel(n_regimes=3, seed=SEED).fit(train_regime)
    test_regime  = slice_to(all_regime, test_s, test_e).dropna()
    hmm_post = hmm.filtered_posterior(slice_to(all_regime, train_s, test_e).dropna())
    per_fold_hmm_post.append(hmm_post.loc[test_s:test_e])

    # Train each agent
    fold_test_rets   = {}
    fold_val_sharpes = {}
    for agent_name in agent_names:
        t0 = time.time()
        train_env = DummyVecEnv([lambda: make_env(train_prices, train_feats)])
        agent = build_agent(agent_name, train_env, seed=SEED)
        agent.learn(total_timesteps=SMOKE_TIMESTEPS, progress_bar=False)
        train_env.close()

        # Validation Sharpe
        val_rets = evaluate_policy(agent, val_prices, val_feats)
        if len(val_rets) > 1 and val_rets.std() > 0:
            val_sharpe = float(val_rets.mean() / val_rets.std() * np.sqrt(12))
        else:
            val_sharpe = 0.0

        # Test returns
        test_rets = evaluate_policy(agent, test_prices, test_feats)

        fold_test_rets[agent_name]   = test_rets
        fold_val_sharpes[agent_name] = val_sharpe
        elapsed = time.time() - t0
        print(f"  [{agent_name:>4}] trained in {elapsed:6.1f}s   "
              f"val Sharpe={val_sharpe:+.2f}   test n={len(test_rets)}")

    # Baselines on test
    base_rets = evaluate_baselines(test_prices)

    per_fold_test_rets.append(fold_test_rets)
    per_fold_val_sharpes.append(fold_val_sharpes)
    per_fold_baselines.append(base_rets)

    fold_summary = {
        "test_year": ty,
        "agents": {a: summary(np.array(r), name=a) for a, r in fold_test_rets.items()},
        "baselines": {k: summary(np.array(v), name=k) for k, v in base_rets.items()},
    }
    all_results["folds"].append(fold_summary)
    print(f"  [fold {fold_i+1}] total elapsed {time.time() - fold_t0:.1f}s")

# ---------------------------------------------------------------------------
# Aggregate across folds
# ---------------------------------------------------------------------------
print(f"\n{'='*60}\n[aggregate]\n{'='*60}")

# Build full out-of-sample series per strategy
def stitch(per_fold_dict, key):
    return np.concatenate([d[key] for d in per_fold_dict])

agent_full = {a: stitch(per_fold_test_rets, a) for a in agent_names}
baseline_full = {k: stitch(per_fold_baselines, k) for k in per_fold_baselines[0]}

# Static ensemble (Yang 2020)
yang_full, yang_chosen = yang_static_ensemble(per_fold_val_sharpes,
                                              per_fold_test_rets, agent_names)
print(f"  Yang static ensemble selections by fold: {yang_chosen}")

# Equal-weight ensemble
eq_full = np.mean(np.stack([agent_full[a] for a in agent_names], axis=1), axis=1)

# Regime-conditional ensemble
regime_full = regime_conditional_mix(per_fold_test_rets, per_fold_hmm_post, agent_names)

# Combine all
all_strategies = {
    **{f"agent_{a}": agent_full[a] for a in agent_names},
    "baseline_equal_weight": baseline_full["equal_weight"],
    "baseline_min_variance": baseline_full["min_variance"],
    "ensemble_equal_weight": eq_full,
    "ensemble_yang_static":  yang_full,
    "ensemble_regime_conditional": regime_full,
}

print()
print(f"  {'Strategy':<32} {'AnnRet':>9} {'AnnVol':>9} {'Sharpe':>8} {'MaxDD':>9}")
final_summary = {}
for name, r in all_strategies.items():
    s = summary(r, name=name)
    final_summary[name] = s
    print(f"  {name:<32} {s['ann_return']:>9.2%} {s['ann_vol']:>9.2%} "
          f"{s['sharpe']:>8.2f} {s['max_drawdown']:>9.2%}")

all_results["aggregate"] = final_summary
all_results["yang_chosen_per_fold"] = yang_chosen

# Save numeric daily returns for plot generation
np.savez(RESULTS_DIR / "daily_returns.npz",
         **{k: v for k, v in all_strategies.items()})

with open(RESULTS_DIR / "results.json", "w") as f:
    json.dump(all_results, f, indent=2, default=float)

print(f"\nSaved: {RESULTS_DIR / 'results.json'}")
print(f"Saved: {RESULTS_DIR / 'daily_returns.npz'}")
print("\nDone.")
