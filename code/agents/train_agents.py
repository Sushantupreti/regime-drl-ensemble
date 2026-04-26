"""
Train the five base DRL agents (PPO, A2C, DDPG, SAC, TD3) on a single fold.

Uses stable-baselines3 for canonical implementations. Each agent is trained
with identical total environment steps and evaluation cadence to enable fair
comparison. Checkpoints are saved per fold in `results/checkpoints/`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import yaml

import numpy as np
import pandas as pd

from stable_baselines3 import PPO, A2C, DDPG, SAC, TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv

from code.env.portfolio_env import PortfolioEnv, EnvConfig


AGENTS = {
    "ppo":  PPO,
    "a2c":  A2C,
    "ddpg": DDPG,
    "sac":  SAC,
    "td3":  TD3,
}


def make_env_factory(prices: pd.DataFrame, features: pd.DataFrame,
                     env_cfg: EnvConfig) -> Callable:
    def _f():
        return Monitor(PortfolioEnv(prices, features, env_cfg))
    return _f


def train_agent(name: str, prices: pd.DataFrame, features: pd.DataFrame,
                env_cfg: EnvConfig, total_timesteps: int = 2_000_000,
                save_dir: str | Path = "results/checkpoints",
                fold_tag: str = "fold0", seed: int = 0) -> Path:
    assert name in AGENTS, f"Unknown agent '{name}'. Choices: {list(AGENTS)}"
    AgentCls = AGENTS[name]
    make_fn = make_env_factory(prices, features, env_cfg)
    vec_env = DummyVecEnv([make_fn])

    common_kwargs = dict(
        learning_rate=3e-4,
        gamma=0.99,
        verbose=0,
        seed=seed,
        tensorboard_log=f"results/tb/{fold_tag}/{name}",
    )
    if name in ("ddpg", "td3"):
        n_actions = vec_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions),
                                         sigma=0.1 * np.ones(n_actions))
        common_kwargs["action_noise"] = action_noise
    if name == "sac":
        common_kwargs["ent_coef"] = "auto"

    model = AgentCls("MlpPolicy", vec_env, **common_kwargs)
    model.learn(total_timesteps=total_timesteps, progress_bar=False)

    save_path = Path(save_dir) / f"{fold_tag}" / f"{name}.zip"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    vec_env.close()
    return save_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--fold", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    # The fold setup is expected to be produced by `code.evaluation.walk_forward`;
    # this entry point is primarily for single-fold debugging.
    raise SystemExit(
        "Single-fold training is orchestrated through "
        "`code.experiments.train_all_folds`; call that instead."
    )
