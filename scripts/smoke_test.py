"""
Lightweight smoke test: verify every module imports and env runs a few steps.

Run as:
    python scripts/smoke_test.py

Does not require network access for imports, but `run_all` requires Yahoo/FRED.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path


def test_imports() -> bool:
    ok = True
    modules = [
        "code.data.fetch",
        "code.data.features",
        "code.regime.hmm_regime",
        "code.env.portfolio_env",
        "code.agents.train_agents",
        "code.ensemble.gating",
        "code.evaluation.metrics",
        "code.evaluation.stats_tests",
        "code.evaluation.walk_forward",
        "code.experiments.run_all",
        "code.utils.seeding",
    ]
    for m in modules:
        try:
            __import__(m)
            print(f"  OK import {m}")
        except Exception as e:
            ok = False
            print(f"  FAIL import {m}: {e}")
            traceback.print_exc()
    return ok


def test_metrics_module() -> bool:
    try:
        import numpy as np
        from code.evaluation.metrics import summary
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0005, 0.012, 500)
        s = summary(returns, name="smoke")
        assert "sharpe" in s and "max_drawdown" in s
        print(f"  OK metrics.summary: Sharpe={s['sharpe']:.2f}")
        return True
    except Exception as e:
        print(f"  FAIL metrics test: {e}")
        traceback.print_exc()
        return False


def test_env_roundtrip() -> bool:
    try:
        import numpy as np
        import pandas as pd
        from code.env.portfolio_env import PortfolioEnv, EnvConfig

        # Fabricate a tiny fake universe and features: 5 assets, 500 days.
        rng = np.random.default_rng(0)
        dates = pd.date_range("2020-01-01", periods=500, freq="B")
        rets = rng.normal(0.0005, 0.01, (500, 5))
        prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0),
                              index=dates,
                              columns=[f"T{i}" for i in range(5)])
        # Fake asset feature matrix: 2 features per asset
        feats = pd.concat([
            prices.pct_change().rolling(21).mean().rename(columns=lambda c: (c, "mean21")),
            prices.pct_change().rolling(21).std().rename(columns=lambda c: (c, "vol21")),
        ], axis=1).dropna()
        feats.columns = pd.MultiIndex.from_tuples(feats.columns)

        env = PortfolioEnv(prices.loc[feats.index], feats, EnvConfig(cvar_lambda=0.5))
        obs, _ = env.reset(seed=0)
        steps = 0
        for _ in range(12):  # ~1 year of monthly steps
            action = rng.normal(0, 1, size=env.action_space.shape)
            obs, r, done, _, info = env.step(action)
            steps += 1
            if done:
                break
        print(f"  OK env ran {steps} rebalance steps; last reward = {r:.4f}")
        return True
    except Exception as e:
        print(f"  FAIL env test: {e}")
        traceback.print_exc()
        return False


def main() -> int:
    print("=== Regime-DRL smoke test ===")
    print("[1] imports")
    ok1 = test_imports()
    print("[2] metrics")
    ok2 = test_metrics_module()
    print("[3] env")
    ok3 = test_env_roundtrip()
    ok = ok1 and ok2 and ok3
    print(f"=== Overall: {'PASS' if ok else 'FAIL'} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
