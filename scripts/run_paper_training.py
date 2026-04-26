"""
Paper-grade DRL training launcher (parallel).

Configuration:
  * 5 base agents (PPO, A2C, DDPG, SAC, TD3)
  * 5 walk-forward folds (test years 2021, 2022, 2023, 2024, 2025)
  * 1 seed
  * 200K env steps per (agent, fold)
  * Up to 4 concurrent workers on a Mac (uses 4 of 8+ cores)

Total jobs:        25
Estimated runtime: ~90-120 min wallclock with 4-way parallelism

Outputs (under results/paper/):
  * one .npz per (agent, fold) with monthly log returns
  * combined daily_returns.npz with all strategies aligned
  * results.json with metadata + per-fold val Sharpes
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TIMESTEPS    = 200_000
TEST_YEARS   = [2021, 2022, 2023, 2024, 2025]
SEED         = 42
CVAR_LAMBDA  = 0.5
TURNOVER_KAP = 0.001
N_WORKERS    = 4  # parallel processes

OUT_DIR = ROOT / "results" / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = OUT_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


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


# ---------------------------------------------------------------------------
# Worker function (runs in subprocess)
# ---------------------------------------------------------------------------
def train_one_agent_fold(args: Tuple[str, int]) -> Dict:
    """Train one agent on one fold, save returns to disk, return summary."""
    agent_name, test_year = args
    pid = os.getpid()
    sys.stdout.reconfigure(line_buffering=True)

    # Heavy imports inside worker
    from code.data.fetch import fetch_all
    from code.data.features import asset_features
    from code.env.portfolio_env import PortfolioEnv, EnvConfig
    from stable_baselines3 import PPO, A2C, DDPG, SAC, TD3
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import DummyVecEnv

    AGENTS = {"ppo": PPO, "a2c": A2C, "ddpg": DDPG, "sac": SAC, "td3": TD3}
    AgentCls = AGENTS[agent_name]

    out_path = RUNS_DIR / f"{agent_name}_{test_year}.npz"
    if out_path.exists():
        # Skip if already trained (resumable)
        d = np.load(out_path)
        return {"agent": agent_name, "test_year": test_year,
                "val_sharpe": float(d["val_sharpe"]),
                "test_returns": d["test_returns"].tolist(),
                "train_seconds": float(d["train_seconds"]),
                "skipped": True}

    t0 = time.time()
    print(f"[pid {pid}] START {agent_name} fold-{test_year}", flush=True)

    # Data
    prices, _ = fetch_all(universe="djia", start="2010-01-01", end="2025-12-31")
    feats = asset_features(prices)
    train_s, train_e, val_s, val_e, test_s, test_e = fold_dates(test_year)
    train_p = slice_to(prices, train_s, train_e); train_f = slice_to(feats, train_s, train_e)
    val_p   = slice_to(prices, val_s, val_e);     val_f   = slice_to(feats, val_s, val_e)
    test_p  = slice_to(prices, test_s, test_e);   test_f  = slice_to(feats, test_s, test_e)

    cfg = EnvConfig(cvar_lambda=CVAR_LAMBDA, turnover_kappa=TURNOVER_KAP)

    def make_env(p, f):
        return Monitor(PortfolioEnv(p, f, cfg))

    venv = DummyVecEnv([lambda: make_env(train_p, train_f)])
    common = dict(verbose=0, seed=SEED, device="cpu", learning_rate=3e-4, gamma=0.99)
    if agent_name in ("ddpg", "td3"):
        n = venv.action_space.shape[-1]
        common["action_noise"] = NormalActionNoise(np.zeros(n), 0.1 * np.ones(n))
        common["learning_rate"] = 1e-3
    if agent_name == "sac":
        common["ent_coef"] = "auto"

    model = AgentCls("MlpPolicy", venv, **common)
    model.learn(total_timesteps=TIMESTEPS, progress_bar=False)
    venv.close()

    # Validation Sharpe
    val_env = make_env(val_p, val_f)
    obs, _ = val_env.reset(seed=0)
    val_returns = []
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = val_env.step(a)
        val_returns.append(info["realized_log_return"])
    val_returns = np.array(val_returns)
    val_simple = np.exp(val_returns) - 1.0
    val_sharpe = float(val_simple.mean() / val_simple.std(ddof=1) * np.sqrt(12)) \
                 if val_simple.std() > 0 else 0.0

    # Test rollout
    test_env = make_env(test_p, test_f)
    obs, _ = test_env.reset(seed=0)
    test_returns = []
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = test_env.step(a)
        test_returns.append(info["realized_log_return"])
    test_returns = np.array(test_returns)

    elapsed = time.time() - t0
    np.savez(out_path,
             test_returns=test_returns,
             val_sharpe=val_sharpe,
             train_seconds=elapsed)

    print(f"[pid {pid}] DONE  {agent_name} fold-{test_year}  "
          f"{elapsed:6.1f}s  val_Sharpe={val_sharpe:+.2f}  test_n={len(test_returns)}",
          flush=True)
    return {"agent": agent_name, "test_year": test_year,
            "val_sharpe": val_sharpe,
            "test_returns": test_returns.tolist(),
            "train_seconds": elapsed,
            "skipped": False}


# ---------------------------------------------------------------------------
# Main: build job list, dispatch in parallel
# ---------------------------------------------------------------------------
def main():
    jobs = [(a, ty) for ty in TEST_YEARS
            for a in ["ppo", "a2c", "ddpg", "sac", "td3"]]
    print(f"[launcher] {len(jobs)} jobs, {N_WORKERS} workers, {TIMESTEPS} steps each", flush=True)

    t_total = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(train_one_agent_fold, j): j for j in jobs}
        completed = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            completed += 1
            print(f"[launcher] {completed}/{len(jobs)} complete  "
                  f"(elapsed {(time.time() - t_total)/60:.1f} min)", flush=True)

    print(f"\n[launcher] ALL DONE in {(time.time() - t_total)/60:.1f} min", flush=True)

    with open(OUT_DIR / "training_metadata.json", "w") as f:
        json.dump({
            "config": {"timesteps": TIMESTEPS, "test_years": TEST_YEARS,
                       "seed": SEED, "n_workers": N_WORKERS,
                       "cvar_lambda": CVAR_LAMBDA},
            "jobs": [{k: v for k, v in r.items() if k != "test_returns"}
                     for r in results],
        }, f, indent=2)
    print(f"[launcher] metadata at {OUT_DIR / 'training_metadata.json'}", flush=True)


if __name__ == "__main__":
    main()
