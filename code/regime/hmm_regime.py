"""
Gaussian HMM regime detector for macro and market-stress features.

Uses `hmmlearn` for Baum-Welch fitting. Provides filtered (no look-ahead)
posteriors for use as gating input at evaluation time.

Standard usage:
    rm = HMMRegimeModel(n_regimes=3, seed=42)
    rm.fit(train_features)
    posterior = rm.filtered_posterior(test_features)  # no look-ahead
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


@dataclass
class HMMRegimeModel:
    n_regimes: int = 3
    covariance_type: str = "full"
    seed: int = 0
    _model: Optional[GaussianHMM] = None
    _feature_cols: Optional[list[str]] = None
    _fitted: bool = False

    def fit(self, features: pd.DataFrame) -> "HMMRegimeModel":
        self._feature_cols = list(features.columns)
        X = features.values
        self._model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_iter=500,
            tol=1e-4,
            random_state=self.seed,
        )
        self._model.fit(X)
        self._fitted = True
        # Sort regimes by mean volatility state (ascending risk regime)
        self._regime_order = self._sort_regimes_by_risk(X)
        return self

    def _sort_regimes_by_risk(self, X: np.ndarray) -> np.ndarray:
        """Return permutation of regime labels sorted by increasing risk signal.

        Heuristic: use the first feature (VIX level) as a proxy for risk.
        """
        means = np.array([self._model.means_[k, 0] for k in range(self.n_regimes)])
        return np.argsort(means)

    def filtered_posterior(self, features: pd.DataFrame) -> pd.DataFrame:
        """Forward-algorithm filtered posterior P(z_t | x_{1:t}).

        Computed via hmmlearn's `predict_proba` after fit. This is look-ahead
        free because hmmlearn uses the forward (alpha) messages by default.
        Actually, `predict_proba` uses both forward and backward (smoothed)
        posteriors. To get truly filtered posteriors, we implement the forward
        pass manually; see `_forward_pass` below.
        """
        assert self._fitted, "Fit the model before calling filtered_posterior."
        X = features[self._feature_cols].values
        alphas = self._forward_pass(X)  # shape (T, K)
        # Apply regime ordering so regime 0 is always the lowest-risk regime.
        alphas = alphas[:, self._regime_order]
        return pd.DataFrame(
            alphas,
            index=features.index,
            columns=[f"regime_{k}" for k in range(self.n_regimes)],
        )

    def _forward_pass(self, X: np.ndarray) -> np.ndarray:
        """Manual forward algorithm for HMM to get filtered posteriors."""
        model = self._model
        T, _ = X.shape
        K = self.n_regimes
        log_pi = np.log(model.startprob_ + 1e-300)
        log_A  = np.log(model.transmat_ + 1e-300)
        log_B  = model._compute_log_likelihood(X)  # (T, K) emission log-likelihoods
        log_alpha = np.zeros((T, K))
        log_alpha[0] = log_pi + log_B[0]
        for t in range(1, T):
            m = np.max(log_alpha[t - 1, :, None] + log_A, axis=0)
            log_alpha[t] = m + log_B[t] + np.log(
                np.sum(np.exp(log_alpha[t - 1, :, None] + log_A - m), axis=0) + 1e-300
            )
        # Normalize to posterior
        log_norm = np.logaddexp.reduce(log_alpha, axis=1, keepdims=True)
        post = np.exp(log_alpha - log_norm)
        return post

    def select_n_regimes_by_bic(self, features: pd.DataFrame, candidates=(2, 3, 4, 5)) -> int:
        """Fit the model with each K and return the argmin BIC."""
        X = features.values
        bics = {}
        for K in candidates:
            m = GaussianHMM(n_components=K, covariance_type=self.covariance_type,
                            n_iter=200, random_state=self.seed).fit(X)
            n_params = K - 1 + K * (K - 1) + K * X.shape[1] + K * X.shape[1] * (X.shape[1] + 1) // 2
            loglik = m.score(X)
            bic = -2 * loglik + n_params * np.log(len(X))
            bics[K] = bic
        best = min(bics, key=bics.get)
        return best

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self._model,
            "feature_cols": self._feature_cols,
            "regime_order": self._regime_order,
            "n_regimes": self.n_regimes,
            "covariance_type": self.covariance_type,
            "seed": self.seed,
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "HMMRegimeModel":
        d = joblib.load(path)
        obj = cls(n_regimes=d["n_regimes"], covariance_type=d["covariance_type"], seed=d["seed"])
        obj._model = d["model"]
        obj._feature_cols = d["feature_cols"]
        obj._regime_order = d["regime_order"]
        obj._fitted = True
        return obj
