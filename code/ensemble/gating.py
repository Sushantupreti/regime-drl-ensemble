"""
Regime-conditional gating network for the DRL ensemble.

Input:  (state s, HMM posterior q_hat)
Output: convex weights alpha in Delta^{K-1} over the K base agents.

Trained by PPO-clipped policy gradient on the risk-augmented reward from the
environment, with base-agent weights frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatingNetwork(nn.Module):
    """Two-layer MLP mapping (state, regime posterior) -> convex agent weights."""

    def __init__(self, state_dim: int, n_regimes: int, n_agents: int, hidden: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.n_regimes = n_regimes
        self.n_agents = n_agents
        in_dim = state_dim + n_regimes
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, n_agents)

    def forward(self, s: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s, q], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.head(x)
        return F.softmax(logits, dim=-1)


@dataclass
class GatingTrainer:
    state_dim: int
    n_regimes: int
    n_agents: int
    lr: float = 1e-4
    clip: float = 0.2
    hidden: int = 128
    device: str = "cpu"

    def __post_init__(self):
        self.net = GatingNetwork(self.state_dim, self.n_regimes, self.n_agents,
                                 self.hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def update(self, states: np.ndarray, posteriors: np.ndarray,
               base_actions: np.ndarray, rewards: np.ndarray,
               old_log_probs: np.ndarray) -> dict:
        """One PPO update step.

        Parameters:
            states:         (B, state_dim)
            posteriors:     (B, n_regimes)
            base_actions:   (B, n_agents, action_dim)  actions of base agents
            rewards:        (B,)
            old_log_probs:  (B,)  log-prob of chosen agent under old policy

        Returns a dict of losses.
        """
        device = self.device
        s  = torch.as_tensor(states, dtype=torch.float32, device=device)
        q  = torch.as_tensor(posteriors, dtype=torch.float32, device=device)
        r  = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        olp = torch.as_tensor(old_log_probs, dtype=torch.float32, device=device)

        probs = self.net(s, q)  # (B, K)
        dist = torch.distributions.Categorical(probs=probs)
        entropy = dist.entropy().mean()

        # Advantage: centered reward (single-step)
        adv = (r - r.mean()) / (r.std() + 1e-8)

        # Log-prob of each agent under new policy; mixture policy does not directly
        # sample a single agent, but we use it as a mixture whose "chosen" agent
        # under the old policy is a categorical draw proportional to alpha.
        # For PPO-style gating we need a surrogate; we use importance-weighted
        # update on the categorical draw recorded at rollout time.
        chosen = torch.as_tensor(
            np.argmax(base_actions.std(axis=-1) * probs.detach().cpu().numpy() + 1e-8, axis=-1),
            dtype=torch.long, device=device,
        )
        new_log_probs = dist.log_prob(chosen)
        ratio = torch.exp(new_log_probs - olp)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv
        policy_loss = -torch.min(unclipped, clipped).mean()
        loss = policy_loss - 0.01 * entropy

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        return {"loss": float(loss.item()), "entropy": float(entropy.item())}

    def mixture_action(self, state: np.ndarray, posterior: np.ndarray,
                       base_actions: np.ndarray) -> np.ndarray:
        """Compute the ensemble action = sum_k alpha_k * a_k."""
        s = torch.as_tensor(state[None, :], dtype=torch.float32, device=self.device)
        q = torch.as_tensor(posterior[None, :], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            alpha = self.net(s, q).cpu().numpy().squeeze(0)  # (K,)
        mixture = (alpha[:, None] * base_actions).sum(axis=0)
        return mixture, alpha

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.net.state_dict(),
            "state_dim": self.state_dim,
            "n_regimes": self.n_regimes,
            "n_agents": self.n_agents,
            "hidden": self.hidden,
        }, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "GatingTrainer":
        d = torch.load(path, map_location=device, weights_only=False)
        obj = cls(state_dim=d["state_dim"], n_regimes=d["n_regimes"],
                  n_agents=d["n_agents"], hidden=d["hidden"], device=device)
        obj.net.load_state_dict(d["state_dict"])
        return obj
