"""
Gymnasium-compatible portfolio-management environment with monthly rebalancing
and an optional CVaR-augmented reward.

State space:  Box(N * F + N)  where F is the number of per-asset features and
              the trailing N components are the current portfolio weights.
Action space: Box([-inf, inf]^N); the env applies a masked softmax to produce
              simplex-valued weights (long-only, unit gross).

Reward (per rebalance step):
    r_t = log(1 + w_t . R_{t+1}) - lambda * CVaR_alpha[w_t . R_{[t, t+1]}]
                                - kappa * ||w_t - w_{t-1}||_1
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


@dataclass
class EnvConfig:
    lookback_cvar: int = 63      # days of returns used for CVaR estimation
    cvar_alpha: float = 0.05     # 5% tail
    cvar_lambda: float = 0.0     # penalty weight (default off; swept in ablation)
    turnover_kappa: float = 1e-3 # transaction cost proxy per unit L1 turnover
    rebalance_freq: str = "M"    # 'M' for month-end
    initial_capital: float = 1.0


class PortfolioEnv(gym.Env):
    """Monthly-rebalanced long-only portfolio env over a fixed universe."""

    metadata = {"render_modes": []}

    def __init__(self, prices: pd.DataFrame, asset_features: pd.DataFrame,
                 config: EnvConfig | None = None):
        super().__init__()
        self.config = config or EnvConfig()
        self.prices = prices.sort_index()
        self.tickers = list(prices.columns)
        self.N = len(self.tickers)

        # Align asset features to prices index and ensure multi-level columns
        self.asset_features = asset_features.loc[prices.index]
        # Flatten features into ordered 2D array indexed by date
        self._feature_matrix = self.asset_features.values
        self.F = self._feature_matrix.shape[1] // self.N  # features per asset

        # Rebalance schedule
        self.rb_dates = self._compute_rebalance_schedule()
        self.log_returns = np.log(self.prices).diff().fillna(0.0).values  # (T, N)
        self.simple_returns = self.prices.pct_change().fillna(0.0).values

        # Spaces
        obs_dim = self._feature_matrix.shape[1] + self.N  # features + current weights
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-5.0, high=5.0,
                                       shape=(self.N,), dtype=np.float32)

        self._current_step = 0
        self._weights = np.ones(self.N) / self.N
        self._portfolio_log_value = 0.0

    def _compute_rebalance_schedule(self) -> np.ndarray:
        ix = self.prices.index
        if self.config.rebalance_freq == "M":
            series = pd.Series(1, index=ix)
            month_ends = series.resample("ME").last().index  # month-end dates
            # map to integer position in the index
            positions = [ix.searchsorted(d) for d in month_ends if ix.searchsorted(d) < len(ix)]
            return np.array(positions, dtype=int)
        raise ValueError(f"Unsupported rebalance_freq: {self.config.rebalance_freq}")

    # ---- gymnasium API ----

    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self._current_step = 0
        self._weights = np.ones(self.N) / self.N
        self._portfolio_log_value = 0.0
        return self._observation(self.rb_dates[0]), {}

    def step(self, action: np.ndarray):
        t = self.rb_dates[self._current_step]
        next_t = self.rb_dates[self._current_step + 1] if self._current_step + 1 < len(self.rb_dates) else len(self.prices) - 1

        new_w = self._action_to_weights(action)
        old_w = self._weights

        # Realized portfolio log return over [t, next_t]
        path_returns = self.simple_returns[t + 1:next_t + 1]  # (H, N)
        if len(path_returns) == 0:
            realized_log_return = 0.0
            port_path = np.array([0.0])
        else:
            port_path = path_returns @ new_w
            port_wealth_path = np.cumprod(1.0 + port_path)
            realized_log_return = float(np.log(port_wealth_path[-1]))

        # CVaR over the holding period
        cvar_penalty = 0.0
        if self.config.cvar_lambda > 0 and len(port_path) >= max(10, self.config.lookback_cvar // 10):
            loss = -port_path
            alpha = self.config.cvar_alpha
            q = np.quantile(loss, 1.0 - alpha)
            tail = loss[loss >= q]
            cvar = float(tail.mean()) if len(tail) > 0 else 0.0
            cvar_penalty = self.config.cvar_lambda * cvar

        # Transaction cost
        turnover = float(np.abs(new_w - old_w).sum())
        cost = self.config.turnover_kappa * turnover

        reward = realized_log_return - cvar_penalty - cost
        self._portfolio_log_value += realized_log_return  # record pre-cost wealth for reporting
        self._weights = new_w
        self._current_step += 1

        done = self._current_step + 1 >= len(self.rb_dates)
        truncated = False
        info = {
            "realized_log_return": realized_log_return,
            "cvar_penalty": cvar_penalty,
            "turnover": turnover,
            "cost": cost,
            "weights": new_w.copy(),
            "date": self.prices.index[next_t],
        }
        next_obs = self._observation(next_t) if not done else self._observation(t)
        return next_obs, float(reward), bool(done), truncated, info

    def _action_to_weights(self, action: np.ndarray) -> np.ndarray:
        """Masked softmax of action vector into a simplex allocation."""
        a = np.asarray(action, dtype=float).reshape(-1)
        a = a - a.max()  # numerical stability
        e = np.exp(a)
        w = e / (e.sum() + 1e-12)
        return w

    def _observation(self, date_idx: int) -> np.ndarray:
        f = self._feature_matrix[date_idx]
        return np.concatenate([f, self._weights]).astype(np.float32)
