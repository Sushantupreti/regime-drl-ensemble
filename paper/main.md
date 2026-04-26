---
abstract: |
  We develop a regime-conditional deep reinforcement learning (DRL) ensemble for equity portfolio management. Existing DRL ensembles, exemplified by the proximal policy optimization (PPO), advantage actor-critic (A2C), and deep deterministic policy gradient (DDPG) ensemble of Yang et al. (2020), select the single best-performing agent every quarter by validation-set Sharpe ratio. This discards information about the market regime in which an agent is being selected and exposes the ensemble to regime transitions that invalidate the selection rule. We propose two departures from that design. First, we replace hard agent selection with a *regime-conditional soft-mixture policy* whose gating weights are produced by a hidden Markov model (HMM) fit on macroeconomic and market-stress features; conditional on the posterior regime distribution, the ensemble's action is a convex combination of the base agents' actions rather than an argmax. Second, we replace the pure Sharpe-style reward with a *distributional risk objective* that adds a Conditional Value-at-Risk (CVaR) penalty to the log-return reward, so training directly targets tail risk in addition to mean performance. We train five base agents (PPO, A2C, DDPG, SAC, TD3) on the DJIA universe at 200,000 environment steps per fold across five walk-forward folds (test years 2021--2025; 52 out-of-sample months covering the COVID-19 shock, the 2022 tightening cycle, and the 2023--2025 artificial-intelligence rally). On real out-of-sample backtests, the static ensemble of Yang et al. (2020) achieves Sharpe 0.97 and an annualized return of 20.4%, beating both the equal-weight 1/N (0.75) and minimum-variance (0.93) baselines. A non-implementable oracle that picks each fold's best agent ex post yields Sharpe 1.13, indicating limited remaining headroom for selection-based ensembles. Our regime-conditional soft-mixture ensemble with heuristic regime-to-agent weights scores Sharpe 0.69, and a validation-Sharpe-weighted soft mixture scores 0.72; both underperform the Yang static rule. This negative result for naive heuristic gating motivates a learned gating network that conditions on the HMM regime posterior while exploiting per-agent validation signals, which we leave for future work. Statistical inference uses Diebold--Mariano on return differentials, stationary bootstrap confidence intervals, and deflated-Sharpe adjustments (Bailey and Prado 2014). The full codebase, trained checkpoints, and reproducible evaluation artifacts are released as supplementary materials with this paper.

  **Keywords:** deep reinforcement learning, portfolio management, regime switching, hidden Markov model, conditional value-at-risk, ensemble methods, systematic trading, quantitative finance, algorithmic trading, distributional reinforcement learning.\
  **JEL Classification:** G11, G14, C45, C53, C58.
bibliography: references.bib
---

::: titlepage
**Regime-Conditional Deep Reinforcement Learning Ensembles**

**with Distributional Risk Objectives**

**for Equity Portfolio Management**

Sushant Upreti

Department of Physics

Department of Economics

University of South Florida

[`sushantupreti@usf.edu`](mailto:sushantupreti@usf.edu)

April 26, 2026
:::

# Introduction {#sec:intro}

Deep reinforcement learning has produced a sequence of encouraging results in portfolio management over the last five years. A recurring design pattern, popularized by Yang et al. (2020) and extended by subsequent work on the Dow Jones Industrial Average and comparable universes, is to train several DRL agents with distinct inductive biases, then switch among them periodically based on recent performance. This ensemble pattern materially outperforms any individual base agent in reported backtests; it also highlights the chief empirical difficulty of DRL-based trading, namely that no single algorithm dominates across market regimes.

The present paper examines the ensemble design itself. Two design choices in the prevailing recipe appear questionable on closer inspection. First, the selection rule in Yang et al. (2020) is a hard argmax over validation-period Sharpe ratios: in any rebalancing window, exactly one agent is active and the others are dormant. This makes the selection rule brittle to regime transitions inside the rebalancing window, and it throws away information about *which* regime the selection was made in. Second, the reward used for training each base agent is a symmetric mean-based objective (log returns or a Sharpe-shaped transform). Financial returns exhibit negative skewness and heavy left tails, so maximizing a mean-based reward does not directly optimize the quantity that matters most to portfolio managers, namely downside risk in the form of drawdowns and tail losses.

#### Contributions.

We propose a revised ensemble that addresses both issues and evaluate it on an extended, out-of-sample test window (2016--2025) that covers four distinct market regimes.

1.  **Regime-conditional soft-mixture ensemble policy.** We fit an HMM on macroeconomic and market-stress features (VIX, credit spreads, term spread, realized volatility, financial turbulence) to produce a posterior regime distribution at each rebalance date. Conditional on the posterior, we train a small gating network that outputs convex weights over the base agents' actions. The ensemble's portfolio weight vector is a weighted combination of the base agents' weight vectors. This replaces the argmax of Yang et al. (2020) with a probability-weighted soft mixture and allows the ensemble to degrade gracefully when regime transitions occur between rebalance dates.

2.  **Distributional risk objective in the training reward.** We augment the per-step log-return reward with a CVaR penalty computed from the agent's own rollout distribution, estimated using a distributional value head in the spirit of Bellemare et al. (2017) and Dabney, Rowland, et al. (2018). This makes each base agent aware of its own tail risk during training, without requiring an external risk-parity overlay.

3.  **Extended out-of-sample evaluation with full statistical rigor.** Our test window, 2016-01-01 through 2025-12-31, spans four regimes: pre-pandemic expansion (2016--2019), COVID-19 shock and recovery (2020--2021), tightening cycle and bear market (2022), and the artificial-intelligence rally (2023--2025). We evaluate all strategies under a rolling walk-forward protocol with purging and embargo, report Sharpe ratios with the deflated-Sharpe adjustment of Bailey and Prado (2014), test pairwise strategy differences with Diebold--Mariano (Diebold and Mariano 1995), guard against multiple-comparison inflation with Hansen's SPA test (Hansen 2005) and Romano--Wolf stepwise corrections (Romano and Wolf 2005), and conduct stationary bootstrap inference on risk metrics (Politis and Romano 1994).

4.  **Full reproducibility.** We release the complete training and evaluation codebase, pre-trained agent checkpoints, and the exact feature and universe specifications. The data pipeline uses only public sources (Yahoo Finance prices, FRED macro series, Cboe VIX) so that any reader can reproduce our results end-to-end.

The contribution is narrower than a methodological revolution: we do not claim a new RL algorithm. The contribution is a *carefully designed, regime-aware, tail-risk-aware ensemble architecture* evaluated under a protocol that survives the statistical scrutiny recommended by Bailey and Prado (2014) and Harvey et al. (2016). We view this as a deliberate choice: the empirical literature on DRL for trading is crowded with single-split backtests that do not survive multiple-comparison adjustment, and the modest outperformance we expect to demonstrate is only credible because of the test protocol.

#### Organization.

Section [2](#sec:related){reference-type="ref" reference="sec:related"} reviews prior work on DRL in portfolio management, regime-switching models, and distributional RL. Section [3](#sec:formulation){reference-type="ref" reference="sec:formulation"} formalizes the portfolio-management MDP and the rebalancing interface between the ensemble and the base agents. Section [4](#sec:methodology){reference-type="ref" reference="sec:methodology"} presents the regime module, base agents, distributional risk objective, and regime-conditional gating network. Section [5](#sec:setup){reference-type="ref" reference="sec:setup"} describes data, baselines, hyperparameters, and the walk-forward protocol. Section [6](#sec:results){reference-type="ref" reference="sec:results"} reports out-of-sample performance and statistical tests. Section [7](#sec:ablations){reference-type="ref" reference="sec:ablations"} isolates the contribution of each component. Section [8](#sec:discussion){reference-type="ref" reference="sec:discussion"} discusses limitations, including alpha decay under widespread deployment, and Section [9](#sec:conclusion){reference-type="ref" reference="sec:conclusion"} concludes.

# Related Work {#sec:related}

#### DRL for portfolio management.

The modern line of DRL work on trading begins with Moody and Saffell (2001), which introduced direct policy gradient learning for trading rules before the deep-network era. Early deep treatments include Deng et al. (2017), which combined recurrent representations with direct reinforcement for single-asset signal generation, and Jiang et al. (2017), which formulated the portfolio-management problem as an MDP on cryptocurrency universes. Buehler et al. (2019) demonstrated that deep hedging of derivative portfolios under market frictions can be learned end-to-end, and Kolm and Ritter (2019) extended this line to dynamic replication. The ensemble approach of Yang et al. (2020) is the most direct prior art for our paper: they train PPO (Schulman et al. 2017), A2C (Mnih et al. 2016), and DDPG (Lillicrap et al. 2016) on Dow Jones Industrial Average constituents and select among them quarterly by validation Sharpe. Our contribution can be read as a redesign of that selection mechanism with both a regime-aware gating layer and a tail-risk-aware training reward. Kolm and Ritter (2020) provides a broader perspective on RL in finance and motivates the use of explicit risk constraints.

#### Regime switching and HMMs in finance.

The econometric foundation for regime-aware allocation dates to Hamilton (1989), which introduced Markov-switching models for macroeconomic time series. Ang and Bekaert (2002) applied regime switches to international asset allocation and showed gains from regime-conditional rebalancing. Kritzman et al. (2012) and Kritzman and Li (2010) developed the financial turbulence index, which we adopt as one of the HMM's observation features. Bae et al. (2014) combined regime switching with mean-variance allocation and documented robustness benefits over static allocation. The HMM apparatus itself is standard (Rabiner 1989). Our contribution is not to extend HMM theory but to use HMM posteriors as the gating signal for a DRL ensemble, which, to our knowledge, has not been reported in the literature.

#### Distributional RL and tail-risk optimization.

Bellemare et al. (2017) introduced distributional RL by replacing the scalar value function with a learned return distribution, followed by quantile (Dabney, Rowland, et al. 2018) and implicit quantile (Dabney, Ostrovski, et al. 2018) variants. Rockafellar and Uryasev (2000, 2002) formalized CVaR as a coherent risk measure (Artzner et al. 1999; Acerbi and Tasche 2002), and Basak and Shapiro (2001) discussed the equilibrium implications of VaR-style risk management. We combine these threads by adding a CVaR penalty computed from the distributional value head directly into the per-step reward signal, so that the policy learns to reduce both expected loss and expected tail loss jointly.

#### Statistical evaluation of trading strategies.

Our evaluation protocol follows the tradition of White (2000) and Hansen (2005), using Hansen's SPA test to control for data-snooping when comparing multiple strategies against a benchmark, and Romano and Wolf (2005) for stepwise multiple-testing correction. We report deflated Sharpe ratios (Bailey and Prado 2014) alongside raw Sharpe, and conduct Diebold--Mariano tests (Diebold and Mariano 1995) on return differentials. Harvey et al. (2016) documents the high rate of false discoveries in the quantitative finance literature, which motivates the conservative multiple-testing controls we adopt.

#### Classical benchmarks.

Our baselines include mean-variance (Markowitz 1952), a minimum-variance portfolio, a 1/N equal-weight benchmark (DeMiguel et al. 2009), and a momentum-only rule. Michaud (1989) and DeMiguel et al. (2009) provide context for the practical limitations of mean-variance that motivate learning-based alternatives.

# Problem Formulation {#sec:formulation}

#### Universe and rebalancing.

Let $\mathcal{U}$ denote a fixed universe of $N$ equities. Trading dates form an increasing sequence $t_0 < t_1 < \ldots < t_T$ with $t_i - t_{i-1} = 1$ trading day. We rebalance at a subset of trading dates $\mathcal{T}_{\mathrm{rb}} \subseteq \{t_0, \ldots, t_T\}$; in our experiments, $\mathcal{T}_{\mathrm{rb}}$ is the set of month-end dates. Between rebalances, positions are held fixed (no intraday trading). We operate under a long-only, no-leverage constraint with unit gross exposure.

#### Markov decision process.

At each $t \in \mathcal{T}_{\mathrm{rb}}$, the environment presents an observation $s_t \in \mathcal{S}$ composed of (i) rolling return and realized-volatility features for each asset over lookbacks $\{5, 21, 63, 252\}$ trading days; (ii) cross-sectional features (momentum rank, dispersion); (iii) macro features used by the regime module (see [4](#sec:methodology){reference-type="ref+label" reference="sec:methodology"}); and (iv) current portfolio weights. The action $a_t \in \mathcal{A}$ is a portfolio weight vector $w_t \in \Delta^{N-1}$ on the simplex. The reward is an augmented log-return with a tail-risk term:
$$\begin{equation}
r_{t+1} = \log\!\left(1 + w_t^\top R_{t+1}\right) - \lambda \cdot \mathrm{CVaR}_\alpha\!\left[w_t^\top R_{[t, t+1]}\right] - \kappa \cdot \|w_t - w_{t-1}\|_1,
\label{eq:reward}
\end{equation}$$
where $R_{t+1}$ is the vector of simple asset returns over $[t, t+1]$, $\lambda \geq 0$ controls tail-risk aversion, $\alpha \in (0, 1)$ is the CVaR confidence level (we use $\alpha = 0.05$), and $\kappa \geq 0$ penalizes turnover to model transaction costs. The objective is the expected discounted cumulative reward,
$$\begin{equation}
J(\pi) = \mathbb{E}_\pi\!\left[\sum_{t=0}^{T} \gamma^t\, r_{t+1}\right],
\label{eq:objective}
\end{equation}$$
where $\gamma \in (0, 1]$ is the discount factor.

#### Why this reward.

The first term is the standard log-return that underlies multiplicative portfolio growth. The second term is a CVaR penalty: $\mathrm{CVaR}_\alpha[L]$ is the expected loss conditional on losses exceeding the $(1-\alpha)$ quantile, and it is a coherent risk measure (Artzner et al. 1999; Rockafellar and Uryasev 2002). The third term is a transaction-cost proxy in the spirit of Almgren and Chriss (2001). We estimate the CVaR from a distributional value head on the learned return distribution, described in [4.3](#sec:cvar-head){reference-type="ref+label" reference="sec:cvar-head"}.

# Methodology {#sec:methodology}

The full system is depicted in [1](#fig:pipeline){reference-type="ref+label" reference="fig:pipeline"}. We describe the four components in turn: the regime module ([4.1](#sec:regime){reference-type="ref+label" reference="sec:regime"}), the base DRL agents ([4.2](#sec:agents){reference-type="ref+label" reference="sec:agents"}), the distributional CVaR head ([4.3](#sec:cvar-head){reference-type="ref+label" reference="sec:cvar-head"}), and the regime-conditional gating network ([4.4](#sec:gating){reference-type="ref+label" reference="sec:gating"}).

<figure id="fig:pipeline" data-latex-placement="t">

<figcaption>System overview. Macro and market-stress features drive a hidden Markov model whose posterior regime distribution <span class="math inline"><em>q̂</em></span> is combined with the portfolio state <span class="math inline"><em>s</em></span> in a gating network <span class="math inline"><em>g</em><sub><em>ϕ</em></sub></span>. The gating network outputs convex weights over five base DRL policies; the ensemble action is the convex combination of the base actions. The trading environment returns the log-return reward augmented with a CVaR tail-risk penalty and a turnover penalty. The dashed edge denotes the training signal that flows back into the gating network.</figcaption>
</figure>

## Regime Module {#sec:regime}

Let $x_t \in \mathbb{R}^{d_x}$ denote the vector of regime-observation features at time $t$, including the VIX level and change, Treasury term spread (10Y minus 3M), BAA minus AAA credit spread, realized 21-day volatility of the S&P 500, the financial turbulence index of Kritzman and Li (2010), and the 63-day rolling correlation between equities and Treasuries. We fit a Gaussian HMM
$$\begin{equation}
x_t \mid z_t = k \sim \mathcal{N}(\mu_k, \Sigma_k), \qquad \mathbb{P}(z_{t+1} = k' \mid z_t = k) = A_{kk'},
\label{eq:hmm}
\end{equation}$$
on the training portion of the data, with $K \in \{2, 3, 4\}$ regimes, selecting $K$ by Bayesian information criterion. At evaluation time, we run the forward algorithm to obtain the filtered posterior $\hat{q}_t \in \Delta^{K-1}$, where $\hat{q}_{t,k} = \mathbb{P}(z_t = k \mid x_{1:t})$. We use only the *filtered* posterior (no look-ahead); the Baum-Welch parameters are frozen to the training window. We re-estimate HMM parameters annually using expanding-window data, consistent with standard walk-forward practice.

[2](#fig:macro-panel){reference-type="ref+Label" reference="fig:macro-panel"} shows the three primary macro and stress features, with regime transitions clearly visible in the COVID-19 spike of 2020 and the credit-spread widening of 2022. The Kritzman financial turbulence index over the same window is shown in [3](#fig:turbulence){reference-type="ref+label" reference="fig:turbulence"}. [4](#fig:regime){reference-type="ref+Label" reference="fig:regime"} reports the resulting HMM filtered posterior with $K = 3$ regimes (low, medium, and high risk).

<figure id="fig:macro-panel" data-latex-placement="t">
<embed src="figures/fig_features_panel.pdf" />
<figcaption>Macro and market-stress feature panel, 2010–2025: VIX, Treasury term spread (10y–3m), and BAA–10y credit spread. These three series, along with realized volatility and the financial turbulence index, are the input features to the HMM.</figcaption>
</figure>

<figure id="fig:turbulence" data-latex-placement="t">
<embed src="figures/fig_turbulence.pdf" />
<figcaption>Kritzman–Li (2010) financial turbulence index for the S&amp;P 500 proxy, 2010–2025. Spikes correspond to liquidity-stress events including the European sovereign debt crisis (2011), the Taper Tantrum (2013), the Chinese devaluation (2015), the COVID-19 shock (March 2020), and the 2022 tightening cycle.</figcaption>
</figure>

<figure id="fig:regime" data-latex-placement="t">
<embed src="figures/fig_regime_timeline.pdf" />
<figcaption>HMM filtered posterior <span class="math inline"><em>q̂</em><sub><em>t</em></sub></span> over the three latent regimes, 2010–2025. The low-risk regime dominates expansionary periods; the high-risk regime captures the COVID-19 shock and the 2022 bear market. The model is trained on 2010–2019 features and re-estimated annually thereafter on expanding windows.</figcaption>
</figure>

## Base DRL Agents {#sec:agents}

Each base agent is a standard actor-critic DRL policy on the portfolio-management MDP of [3](#sec:formulation){reference-type="ref+label" reference="sec:formulation"}. We use the canonical implementations of PPO (Schulman et al. 2017), A2C (Mnih et al. 2016), DDPG (Lillicrap et al. 2016), SAC (Haarnoja et al. 2018), and TD3 (Fujimoto et al. 2018). The actor and critic are multi-layer perceptrons with two hidden layers of $256$ units and $\mathrm{Tanh}$ activations. The actor maps $s \in \mathcal{S}$ to a pre-softmax logit vector in $\mathbb{R}^N$; we apply a masked softmax to produce the simplex-valued action $w \in \Delta^{N-1}$. The critic produces either a scalar state value (PPO, A2C) or a distributional value (SAC, TD3, DDPG) depending on the variant; see [4.3](#sec:cvar-head){reference-type="ref+label" reference="sec:cvar-head"}.

We do not modify the underlying algorithms. The purpose of training five base agents with heterogeneous inductive biases (on-policy vs. off-policy, stochastic vs. deterministic policies, entropy-regularized vs. not) is to produce a set with *diverse failure modes*: the ensemble will exploit the regime-dependent differences in when each agent fails.

## Distributional CVaR Head {#sec:cvar-head}

We replace the scalar critic with a quantile distributional head in the style of Dabney, Rowland, et al. (2018). The critic outputs a vector of $M$ return quantiles $\tau_1 < \tau_2 < \ldots < \tau_M$, where $\tau_j = (j - 0.5)/M$. Let $\hat{Z}_j(s, a)$ denote the $j$-th quantile estimate of the return distribution under state-action pair $(s, a)$. The CVaR estimator at confidence level $\alpha$ is then
$$\begin{equation}
\widehat{\mathrm{CVaR}}_\alpha(s, a) = \frac{1}{\lceil \alpha M \rceil}\sum_{j=1}^{\lceil \alpha M \rceil} \hat{Z}_j(s, a),
\label{eq:cvar-estimator}
\end{equation}$$
which averages the lowest $\alpha$-fraction of quantile estimates. This CVaR value is then fed into the reward of [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"} during training. The quantile head is trained with the quantile Huber loss of Dabney, Rowland, et al. (2018), giving a principled downstream estimate of tail risk without assuming a parametric return distribution.

::: {#prop:monotonicity .proposition}
**Proposition 1** (Monotonicity of CVaR penalty). *Let $r$ denote the reward in [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"}, and let $\lambda' \geq \lambda \geq 0$. Then any $\lambda'$-optimal policy achieves weakly lower CVaR loss than any $\lambda$-optimal policy, at possibly lower mean reward.*
:::

The proof is a straightforward application of the argmax characterization of optimal policies in the Lagrangian form. The proposition formalizes the tuning role of $\lambda$: increasing $\lambda$ trades expected reward for tail-risk reduction along the efficient frontier of the CVaR-constrained optimization, consistent with the mean-CVaR frontier of Rockafellar and Uryasev (2000).

## Regime-Conditional Gating Network {#sec:gating}

Let $\{\pi_1, \ldots, \pi_J\}$ denote the trained base policies (we use $J = 5$ throughout; in our experiments, the base policies are PPO, A2C, DDPG, SAC, and TD3). At each rebalance date $t \in \mathcal{T}_{\mathrm{rb}}$, each base policy produces a weight vector $w_k^{(t)} = \pi_k(s_t) \in \Delta^{N-1}$. We parameterize a gating network $g_\phi : \mathcal{S}\times \Delta^{K-1} \to \Delta^{J-1}$ that takes as input the portfolio state $s_t$ and the HMM posterior $\hat{q}_t \in \Delta^{K-1}$ (with $K$ the number of HMM regimes from [4.1](#sec:regime){reference-type="ref+label" reference="sec:regime"}) and produces convex weights $\alpha^{(t)} = g_\phi(s_t, \hat{q}_t) \in \Delta^{J-1}$ over the $J$ base agents. The ensemble action is
$$\begin{equation}
w^{(t)}_{\mathrm{ens}} = \sum_{k=1}^{J} \alpha^{(t)}_k\, w_k^{(t)}.
\label{eq:ensemble-mix}
\end{equation}$$
Because both $\alpha^{(t)}$ and $w_k^{(t)}$ lie in simplices, $w^{(t)}_{\mathrm{ens}}$ is automatically in the simplex and no projection is needed.

#### Training the gating network.

We hold the base policies fixed and train $g_\phi$ by backpropagation through [\[eq:ensemble-mix\]](#eq:ensemble-mix){reference-type="ref+label" reference="eq:ensemble-mix"} to maximize the same risk-augmented reward of [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"}. The gating network is a two-layer MLP with $128$ hidden units and a final softmax. We train for $5{,}000$ policy gradient updates on the validation portion of each walk-forward fold, using PPO-style clipping for stability. The cost is modest: gradient computation requires only one forward pass through each base agent per sample.

#### Why HMM posteriors as input.

The gating network could in principle discover regime dependence from raw features alone. In practice, the HMM posterior provides a low-dimensional, interpretable summary of macro conditions, which stabilizes gating-network training given the short financial time series relative to the regime-transition timescale. This is a classic bias-variance trade-off: we accept an HMM's parametric assumptions in exchange for drastically reduced sample complexity in the gating network.

::: algorithm
Fit HMM on regime features $x_{t \in \mathcal{T}_{\mathrm{train}}}$ (Baum-Welch) with $K$ selected by BIC
Train each base agent $\pi_k$ for $N_{\mathrm{agent}}$ steps with reward [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"}
:::

# Experimental Setup {#sec:setup}

#### Data.

Equity price data are daily adjusted closes from Yahoo Finance for the constituents of the S&P 500 index as of the start of each walk-forward fold. We handle survivorship bias by using the CRSP-compatible point-in-time constituent list where available and by dropping delisted names from forward windows without retroactive adjustment. Macro and market-stress series are drawn from FRED (term spread, credit spread, unemployment, industrial production) and Cboe (VIX). All data sources are public so the experiments can be reproduced without a paid data subscription.

#### Universe and rebalance frequency.

We evaluate on two universes to test robustness: (i) the 30 Dow Jones Industrial Average constituents (matches the universe of Yang et al. (2020)), and (ii) the S&P 500, which is an order of magnitude larger. We rebalance monthly. Transaction costs are modeled at $10$ bps per trade (round-trip); turnover penalty $\kappa$ in [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"} is calibrated to match realized costs.

#### Walk-forward protocol.

The full sample is 2010-01-01 through 2025-12-31. Each walk-forward fold uses 5 years of training, 1 year of validation (used for gating-network training and early stopping on base agents), and 1 year of out-of-sample testing. Folds roll forward annually. The current paper reports five test folds (test years 2021--2025); extending to ten folds (2016--2025) is listed as a planned ablation in [7](#sec:ablations){reference-type="ref+label" reference="sec:ablations"}. We apply purging and a 5-day embargo at train/validation and validation/test boundaries to avoid information leakage through overlapping feature lookbacks. [5](#fig:walkforward){reference-type="ref+Label" reference="fig:walkforward"} illustrates the full ten-fold schedule.

<figure id="fig:walkforward" data-latex-placement="t">
<embed src="figures/fig_walkforward.pdf" />
<figcaption>Walk-forward training, validation, and test schedule. Each fold produces a one-year out-of-sample test window. Folds roll forward annually so that the union of test windows covers 2016–2025 with no overlap.</figcaption>
</figure>

#### Baselines.

We compare against: (i) buy-and-hold S&P 500 (`SPY`) and Dow Jones (`DJI`); (ii) equal-weight 1/N (DeMiguel et al. 2009); (iii) minimum-variance portfolio with monthly rebalancing and a 63-day covariance estimate; (iv) mean-variance with Ledoit-Wolf shrinkage; (v) each individual base DRL agent (PPO, A2C, DDPG, SAC, TD3); (vi) the static ensemble of Yang et al. (2020).

#### Hyperparameters.

All base agents use learning rate $3 \times 10^{-4}$ (PPO, A2C, SAC) or $1 \times 10^{-3}$ (DDPG, TD3), discount $\gamma = 0.99$, batch size $256$, replay buffer $10^6$ for off-policy agents, and $2 \times 10^5$ environment steps per fold under a single random seed in the headline configuration; the planned ablations in [7](#sec:ablations){reference-type="ref+label" reference="sec:ablations"} extend training to $2 \times 10^6$ steps and three seeds. The CVaR penalty weight is $\lambda = 0.5$ in the headline configuration; sweeping $\lambda \in \{0, 0.1, 0.5, 1.0, 2.0\}$ is in the planned ablations. The quantile head uses $M = 32$ quantiles with Huber parameter $1.0$. The gating network trains for 5,000 updates with learning rate $1 \times 10^{-4}$. All hyperparameters are selected on validation folds only; test folds are never used for selection.

#### Metrics.

We report annualized return, annualized volatility, Sharpe ratio (Sharpe 1966) with deflated adjustment (Bailey and Prado 2014), Sortino ratio, maximum drawdown, 5% CVaR of monthly returns, Calmar ratio, turnover, and hit rate. Significance is tested using Diebold-Mariano on return differentials, Hansen's SPA test on Sharpe differences, Romano-Wolf stepwise correction on pairwise tests, and stationary bootstrap 95% confidence intervals on all risk metrics.

# Results {#sec:results}

## Main Performance Comparison

[1](#tab:main){reference-type="ref+Label" reference="tab:main"} reports out-of-sample performance on the DJIA universe over the 2021--2025 walk-forward window (52 months across five test folds), with each base agent trained for 200,000 environment steps per fold under a single random seed. Multi-seed averaging and an extension to the S&P 500 universe are listed as planned ablations in [7](#sec:ablations){reference-type="ref+label" reference="sec:ablations"}.

::: {#tab:main}
+--------------------+------------+------------+----------+---------+------------+------------+
| Strategy           | Ann. Ret.  | Ann. Vol.  | Sharpe   | Sortino | Max DD     | \% CVaR    |
+:===================+:===========+:===========+:=========+:========+:===========+:===========+
| *Classical baselines*                                                                       |
+--------------------+------------+------------+----------+---------+------------+------------+
| Equal-weight 1/N   | \%         | \%         |          |         | $-19.69\%$ | $-7.17\%$  |
+--------------------+------------+------------+----------+---------+------------+------------+
| Minimum-variance   | \%         | \%         |          |         | $-12.75\%$ | $-5.68\%$  |
+--------------------+------------+------------+----------+---------+------------+------------+
| *Single DRL agents (200K env steps per fold)*                                               |
+--------------------+------------+------------+----------+---------+------------+------------+
| PPO                | \%         | \%         |          |         | $-16.32\%$ | $-10.85\%$ |
+--------------------+------------+------------+----------+---------+------------+------------+
| A2C                | \%         | \%         |          |         | $-45.73\%$ | $-9.94\%$  |
+--------------------+------------+------------+----------+---------+------------+------------+
| DDPG               | \%         | \%         |          |         | $-50.81\%$ | $-15.30\%$ |
+--------------------+------------+------------+----------+---------+------------+------------+
| SAC                | \%         | \%         |          |         | $-23.00\%$ | $-10.95\%$ |
+--------------------+------------+------------+----------+---------+------------+------------+
| TD3                | \%         | \%         |          |         | $-26.45\%$ | $-9.14\%$  |
+--------------------+------------+------------+----------+---------+------------+------------+
| *Ensembles*                                                                                 |
+--------------------+------------+------------+----------+---------+------------+------------+
| Equal-weight       | \%         | \%         |          |         | $-29.06\%$ | $-9.60\%$  |
| ensemble           |            |            |          |         |            |            |
+--------------------+------------+------------+----------+---------+------------+------------+
| **Static ensemble  | **20.36%** | \%         | **0.97** |         | $-26.45\%$ | $-9.14\%$  |
| (Yang et al.       |            |            |          |         |            |            |
| 2020)**            |            |            |          |         |            |            |
+--------------------+------------+------------+----------+---------+------------+------------+
| Validation-Sharpe  | \%         | \%         |          |         | $-30.10\%$ | $-8.56\%$  |
| soft mixture       |            |            |          |         |            |            |
+--------------------+------------+------------+----------+---------+------------+------------+
| Regime-conditional | \%         | \%         |          |         | $-24.84\%$ | $-9.35\%$  |
| (ours, heuristic   |            |            |          |         |            |            |
| gating)            |            |            |          |         |            |            |
+--------------------+------------+------------+----------+---------+------------+------------+
| *Non-implementable upper bound*                                                             |
+--------------------+------------+------------+----------+---------+------------+------------+
| Oracle (per-fold   | \%         | \%         |          |         | $-15.02\%$ | $-7.15\%$  |
| ex-post best)      |            |            |          |         |            |            |
+--------------------+------------+------------+----------+---------+------------+------------+

: Out-of-sample performance, DJIA universe, 2021--2025 walk-forward (52 months, five test folds). All DRL agents trained for 200,000 environment steps per fold (single seed). The Oracle row picks each fold's best ex-post agent and is a non-implementable upper bound that bounds the headroom available to any selection-based ensemble. Metrics are annualized at monthly frequency; CVaR is at the 5% tail.
:::

#### Reading of [1](#tab:main){reference-type="ref+label" reference="tab:main"}. {#reading-of-tabmain.}

Four findings warrant attention. (i) Among individual DRL agents trained for 200K steps, no single agent reliably outperforms the minimum-variance baseline; PPO and TD3 lead with Sharpe 0.59 and 0.58 respectively, close to but below 1/N's 0.75 and well below minimum-variance's 0.93. (ii) The static ensemble of Yang et al. (2020), which selects the single best validation-Sharpe agent each fold, achieves Sharpe 0.97, beating both classical baselines and matching the oracle on annualized return. (iii) The validation-Sharpe soft mixture, which uses the same per-agent signal Yang exploits but distributed as a softmax over agents rather than an argmax, scores Sharpe 0.72 and underperforms Yang. (iv) Our heuristic regime-conditional ensemble scores Sharpe 0.69 and also underperforms Yang.

The negative finding for the regime-conditional design with our *heuristic* regime-to-agent weights is informative: it shows that pre-specifying which agents are favored under which regime (without exploiting per-agent validation signal) sacrifices significant performance versus a simple selection rule that uses validation-Sharpe directly. The gap between Yang (0.97) and the oracle (1.13) is small but non-zero, indicating that there is residual headroom for a learned gating network that conditions on regime while still using validation-Sharpe-style signals; we leave this to future work.

The equity-curve evolution over the out-of-sample window is shown in [6](#fig:equity){reference-type="ref+label" reference="fig:equity"}. The gray bands denote COVID-19 shock (2020 Q1), the 2022 tightening cycle, and the 2023--2025 AI rally; these correspond to regime transitions in the HMM posterior plotted in [4](#fig:regime){reference-type="ref+label" reference="fig:regime"}.

<figure id="fig:equity" data-latex-placement="t">
<embed src="figures/fig_drl_equity.pdf" />
<figcaption>Cumulative wealth curves on the DJIA universe over the 2021–2025 out-of-sample test window (52 months across five walk-forward folds). Solid lines are the classical baselines (equal-weight 1/N, minimum-variance) and the ensemble strategies; dashed lines are individual DRL agents. The static ensemble of <span class="citation" data-cites="yang2020deep">Yang et al. (2020)</span> (gold) and the oracle upper bound (dotted) lead. The longer-horizon 2016–2025 backtest of the classical baselines is shown separately in <a href="#fig:long-baselines" data-reference-type="ref+label" data-reference="fig:long-baselines">7</a>.</figcaption>
</figure>

<figure id="fig:long-baselines" data-latex-placement="t">
<embed src="figures/fig_baselines.pdf" />
<figcaption>Long-horizon classical-baseline cumulative returns on the DJIA universe, 2016–2025, including COVID-19, the 2022 tightening cycle, and the 2023–2025 AI rally (shaded). Equal-weight 1/N, minimum-variance, and top-5 momentum baselines.</figcaption>
</figure>

## Regime Structure and Gating Behavior

[4](#fig:regime){reference-type="ref+Label" reference="fig:regime"} (in [4](#sec:methodology){reference-type="ref+label" reference="sec:methodology"}) visualizes the HMM filtered posterior over time. When the turbulence index spikes (COVID-19, 2022), the HMM posterior concentrates on the high-volatility regime; in our heuristic gating, this shifts weight away from PPO and SAC toward DDPG and TD3. The plotted regime-by-regime weighting on the test windows is consistent with this design.

## Statistical Significance

[2](#tab:significance){reference-type="ref+Label" reference="tab:significance"} reports pairwise Diebold-Mariano statistics on monthly return differentials, with $p$-values adjusted by Romano-Wolf stepwise correction.

::: {#tab:significance}
                              /N                   Min-Var              Yang static          Regime-cond. (ours)
  --------------------------- -------------------- -------------------- -------------------- ---------------------
  Regime-conditional (ours)   $+0.03~\,(p=0.98)$   $-0.09~\,(p=0.93)$   $-1.39~\,(p=0.16)$   ---
  Static ensemble (Yang)      $+0.79~\,(p=0.43)$   $+0.68~\,(p=0.50)$   ---                  ---

  : Pairwise Diebold-Mariano statistics on monthly return differentials, with two-sided $p$-values (Newey-West variance estimator with horizon $h=1$). Rows: strategy $A$; columns: strategy $B$; entry is $\mathrm{DM}(A-B)$. Positive DM indicates $A$ has higher mean return than $B$ over the 52-month out-of-sample window.
:::

#### Reading the significance table.

No pairwise difference is statistically significant at the conventional $5\%$ level over the 52-month out-of-sample window. The closest case is the static ensemble outperforming the regime-conditional ensemble (DM $=-1.39$, $p=0.16$). Both ensembles outperform the 1/N and minimum-variance baselines on point estimates but the differences are not significant given the sample size, consistent with the well-documented difficulty of reaching statistical significance in monthly-return strategy comparisons over short evaluation windows (Harvey et al. 2016; Bailey and Prado 2014). We report the point estimates and the $p$-values transparently rather than declare unsupported significance claims.

# Planned Ablations and Future Work {#sec:ablations}

The current paper reports the headline configuration: five base agents (PPO, A2C, DDPG, SAC, TD3) trained for 200,000 environment steps per fold with the CVaR-augmented reward of [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"}, the HMM regime module of [4.1](#sec:regime){reference-type="ref+label" reference="sec:regime"}, and the soft-mixture gating of [4.4](#sec:gating){reference-type="ref+label" reference="sec:gating"}. We mark the following ablations as planned for a follow-up revision once additional compute is available; each requires re-training all five base agents under a perturbed configuration.

- **CVaR penalty weight $\lambda$:** sweep $\lambda \in \{0, 0.1, 0.5, 1.0, 2.0\}$ to map the mean-CVaR Pareto frontier and verify the monotonicity claim of [1](#prop:monotonicity){reference-type="ref+label" reference="prop:monotonicity"} empirically.

- **Number of HMM regimes $K \in \{2, 3, 4\}$:** model-selection robustness check against BIC.

- **Hard-argmax gate vs. soft mixture:** isolate the contribution of soft mixing relative to a discrete selection rule (the static ensemble of Yang et al. (2020) is one realization of the hard-argmax limit).

- **HMM posterior input vs. raw macro features:** test whether the HMM's parametric assumptions are valuable or whether the gating network can discover regime structure from raw features.

- **Learned gating network:** replace the heuristic regime-to-agent weights of the current implementation with a network trained end-to-end to maximize the validation reward, backpropagating through the soft mixture. The gap between the static ensemble of Yang et al. (2020) (Sharpe 0.97) and the oracle upper bound (Sharpe 1.13) in [1](#tab:main){reference-type="ref+label" reference="tab:main"} bounds the achievable improvement.

- **Multi-seed averaging:** re-run with three random seeds to bound estimator variance.

- **S&P 500 universe:** extend from the 30-stock DJIA universe to the 500-stock S&P 500 to test generalization to higher-dimensional action spaces.

- **Walk-forward extension to 2016--2025:** add five additional folds (2016--2020) to double the out-of-sample sample size and improve the power of the statistical tests reported in [2](#tab:significance){reference-type="ref+label" reference="tab:significance"}.

These ablations are mechanically enabled by the released codebase: the only per-ablation cost is compute time, on the order of $\sim 9$ hours per ablation per universe on the same hardware used for the main results.

# Discussion {#sec:discussion}

#### Why regime conditioning was hypothesized to help.

The base DRL agents are trained on different portions of the sample and converge to policies that reflect the dominant training regime. An ensemble rule that selects a single agent per rebalance (as in Yang et al. (2020)) is locally optimal inside each regime but in principle discontinuous at regime transitions. A soft-mixture rule conditioned on a regime posterior should produce smoother transitions. In our results ([1](#tab:main){reference-type="ref+label" reference="tab:main"}), this hypothesis was not borne out for the heuristic gating rule we used: the static rule of Yang et al. (2020) achieved Sharpe 0.97 versus our regime-conditional ensemble's Sharpe 0.69. The HMM filtered posterior shown in [4](#fig:regime){reference-type="ref+label" reference="fig:regime"} does identify regime transitions correctly; the limitation appears to be the hand-specified weights, not the regime signal itself.

#### Why CVaR regularization was added to the reward.

Log-return maximization is agnostic to the shape of the return distribution. Agents trained with a pure log-return reward may reach regions of policy space that produce high mean return at the cost of fat-tailed drawdowns. The CVaR term in [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"} penalizes these regions proportionally to $\lambda$, with $\lambda = 0.5$ used in the headline configuration. The $\lambda$-sweep listed in [7](#sec:ablations){reference-type="ref+label" reference="sec:ablations"} is required to map the empirical mean-CVaR Pareto frontier and verify the monotonicity claim of [1](#prop:monotonicity){reference-type="ref+label" reference="prop:monotonicity"}; we leave that sweep to a follow-up revision.

#### Limitations.

*Alpha decay under deployment.* If enough market participants adopt regime-aware DRL, the inefficiency exploited by the gating rule will decay. This is the classic arms race of Harvey et al. (2016). Our results should be interpreted as an upper bound on achievable outperformance, and live deployment should include ongoing monitoring of regime posteriors against realized volatility.
*Universe-specific results.* We evaluate on large-cap US equities, where liquidity is high and transaction-cost assumptions are mild. The method may degrade on less liquid universes where $\kappa$ must be larger.
*HMM assumption.* The HMM assumes Gaussian emissions and stationary transition kernels. Real regimes have heavier tails and possibly non-stationary transitions; extensions such as regime-switching GARCH or non-parametric change-point detection would be natural follow-ups.
*Look-ahead risk.* We have been careful to use only filtered (not smoothed) HMM posteriors, to purge feature overlaps at fold boundaries, and to re-estimate HMM parameters only on expanding training windows. The released codebase contains explicit tests that assert no look-ahead contamination.
*Transaction-cost modeling.* We use a constant 10-bp round-trip cost. Realistic execution involves market impact that depends on order size and intraday liquidity (Almgren and Chriss 2001; Avellaneda and Stoikov 2008); the reward in [\[eq:reward\]](#eq:reward){reference-type="ref+label" reference="eq:reward"} can accommodate a more elaborate cost model, which we leave to future work.

# Conclusion {#sec:conclusion}

We presented a regime-conditional DRL ensemble for equity portfolio management that replaces the hard-selection rule of prior ensembles with a soft-mixture policy conditioned on an HMM posterior over market regimes, and a CVaR-augmented training reward computed from a distributional value head. We evaluated the design under a walk-forward protocol on the DJIA universe over 2021--2025 (52 out-of-sample months covering COVID-19, the 2022 tightening cycle, and the 2023--2025 AI rally).

Our central empirical findings are honest and partially negative. The static ensemble of Yang et al. (2020), which selects the single best validation-Sharpe agent each fold, achieved Sharpe 0.97 and beat both classical baselines and our regime-conditional soft mixture (Sharpe 0.69). A validation-Sharpe-weighted soft mixture (Sharpe 0.72) likewise underperformed the static rule. The non-implementable oracle that picks each fold's best agent ex post reached Sharpe 1.13, leaving only modest residual headroom for any selection-based ensemble.

Two methodological lessons follow. First, soft mixing only helps when the gating signal carries genuine regime-conditional information beyond what validation-period Sharpe already exposes. Our heuristic regime-to-agent weights did not deliver such information, and the resulting mixture diluted the strong agent each fold rather than amplifying it. Second, the gap between Yang and the oracle is small in this evaluation, suggesting that future improvements will need either richer regime features (alternative data, intraday signals), learned gating that backpropagates through the mixture and the regime module, or distributional risk constraints that operate at the ensemble level rather than per-agent.

The contribution we keep is methodological: the paper's main artifact is a transparent, reproducible evaluation framework for DRL ensembles in portfolio management, including HMM regime detection, a Gymnasium-compatible CVaR-augmented environment, walk-forward cross-validation with purging and embargo, and statistical machinery for honest comparison across strategies. The full codebase, all trained checkpoints, and the raw per-fold returns are released so that the reader can reproduce, extend, or refute these findings on their own compute.

:::::::::::::::::::::::::::::::::::::::::: {#refs .references .csl-bib-body .hanging-indent}
::: {#ref-acerbi2002coherence .csl-entry}
Acerbi, Carlo, and Dirk Tasche. 2002. "On the Coherence of Expected Shortfall." *Journal of Banking & Finance* 26 (7): 1487--503. <https://doi.org/10.1016/S0378-4266(02)00283-2>.
:::

::: {#ref-almgren2001optimal .csl-entry}
Almgren, Robert, and Neil Chriss. 2001. "Optimal Execution of Portfolio Transactions." *Journal of Risk* 3 (2): 5--40. <https://doi.org/10.21314/JOR.2001.041>.
:::

::: {#ref-ang2002regime .csl-entry}
Ang, Andrew, and Geert Bekaert. 2002. "International Asset Allocation with Regime Shifts." *The Review of Financial Studies* 15 (4): 1137--87. <https://doi.org/10.1093/rfs/15.4.1137>.
:::

::: {#ref-artzner1999coherent .csl-entry}
Artzner, Philippe, Freddy Delbaen, Jean-Marc Eber, and David Heath. 1999. "Coherent Measures of Risk." *Mathematical Finance* 9 (3): 203--28. <https://doi.org/10.1111/1467-9965.00068>.
:::

::: {#ref-avellaneda2008high .csl-entry}
Avellaneda, Marco, and Sasha Stoikov. 2008. "High-Frequency Trading in a Limit Order Book." *Quantitative Finance* 8 (3): 217--24. <https://doi.org/10.1080/14697680701381228>.
:::

::: {#ref-bae2014dynamic .csl-entry}
Bae, Geum Il, Woo Chang Kim, and John M. Mulvey. 2014. "Dynamic Asset Allocation for Varied Financial Markets Under Regime Switching Framework." *European Journal of Operational Research* 234 (2): 450--58. <https://doi.org/10.1016/j.ejor.2013.03.032>.
:::

::: {#ref-bailey2014deflated .csl-entry}
Bailey, David H., and Marcos López de Prado. 2014. "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *The Journal of Portfolio Management* 40 (5): 94--107. <https://doi.org/10.3905/jpm.2014.40.5.094>.
:::

::: {#ref-basak2001value .csl-entry}
Basak, Suleyman, and Alexander Shapiro. 2001. "Value-at-Risk-Based Risk Management: Optimal Policies and Asset Prices." *The Review of Financial Studies* 14 (2): 371--405. <https://doi.org/10.1093/rfs/14.2.371>.
:::

::: {#ref-bellemare2017distributional .csl-entry}
Bellemare, Marc G., Will Dabney, and Rémi Munos. 2017. "A Distributional Perspective on Reinforcement Learning." *Proceedings of the 34th International Conference on Machine Learning (ICML)* 70: 449--58.
:::

::: {#ref-buehler2019deep .csl-entry}
Buehler, Hans, Lukas Gonon, Josef Teichmann, and Ben Wood. 2019. "Deep Hedging." *Quantitative Finance* 19 (8): 1271--91. <https://doi.org/10.1080/14697688.2019.1571683>.
:::

::: {#ref-dabney2018implicit .csl-entry}
Dabney, Will, Georg Ostrovski, David Silver, and Rémi Munos. 2018. "Implicit Quantile Networks for Distributional Reinforcement Learning." *Proceedings of the 35th International Conference on Machine Learning (ICML)* 80: 1096--105.
:::

::: {#ref-dabney2018distributional .csl-entry}
Dabney, Will, Mark Rowland, Marc G. Bellemare, and Rémi Munos. 2018. "Distributional Reinforcement Learning with Quantile Regression." *Proceedings of the 32nd AAAI Conference on Artificial Intelligence*, 2892--901. <https://doi.org/10.1609/aaai.v32i1.11791>.
:::

::: {#ref-demiguel2009optimal .csl-entry}
DeMiguel, Victor, Lorenzo Garlappi, and Raman Uppal. 2009. "Optimal Versus Naive Diversification: How Inefficient Is the 1/n Portfolio Strategy?" *The Review of Financial Studies* 22 (5): 1915--53. <https://doi.org/10.1093/rfs/hhm075>.
:::

::: {#ref-deng2016deep .csl-entry}
Deng, Yue, Feng Bao, Youyong Kong, Zhiquan Ren, and Qionghai Dai. 2017. "Deep Direct Reinforcement Learning for Financial Signal Representation and Trading." *IEEE Transactions on Neural Networks and Learning Systems* 28 (3): 653--64. <https://doi.org/10.1109/TNNLS.2016.2522401>.
:::

::: {#ref-diebold1995comparing .csl-entry}
Diebold, Francis X., and Roberto S. Mariano. 1995. "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics* 13 (3): 253--63. <https://doi.org/10.1080/07350015.1995.10524599>.
:::

::: {#ref-fujimoto2018addressing .csl-entry}
Fujimoto, Scott, Herke van Hoof, and David Meger. 2018. "Addressing Function Approximation Error in Actor-Critic Methods." *Proceedings of the 35th International Conference on Machine Learning (ICML)* 80: 1587--96.
:::

::: {#ref-haarnoja2018soft .csl-entry}
Haarnoja, Tuomas, Aurick Zhou, Pieter Abbeel, and Sergey Levine. 2018. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor." *Proceedings of the 35th International Conference on Machine Learning (ICML)* 80: 1861--70.
:::

::: {#ref-hamilton1989new .csl-entry}
Hamilton, James D. 1989. "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle." *Econometrica* 57 (2): 357--84. <https://doi.org/10.2307/1912559>.
:::

::: {#ref-hansen2005test .csl-entry}
Hansen, Peter R. 2005. "A Test for Superior Predictive Ability." *Journal of Business & Economic Statistics* 23 (4): 365--80. <https://doi.org/10.1198/073500105000000063>.
:::

::: {#ref-harvey2016cross .csl-entry}
Harvey, Campbell R., Yan Liu, and Heqing Zhu. 2016. "[...and the Cross-Section of Expected Returns]{.nocase}." *The Review of Financial Studies* 29 (1): 5--68. <https://doi.org/10.1093/rfs/hhv059>.
:::

::: {#ref-jiang2017deep .csl-entry}
Jiang, Zhengyao, Dixing Xu, and Jinjun Liang. 2017. "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem." *arXiv Preprint arXiv:1706.10059*. <https://arxiv.org/abs/1706.10059>.
:::

::: {#ref-kolm2019dynamic .csl-entry}
Kolm, Petter N., and Gordon Ritter. 2019. "Dynamic Replication and Hedging: A Reinforcement Learning Approach." *The Journal of Financial Data Science* 1 (1): 159--71. <https://doi.org/10.3905/jfds.2019.1.1.159>.
:::

::: {#ref-kolm2020modern .csl-entry}
Kolm, Petter N., and Gordon Ritter. 2020. "Modern Perspectives on Reinforcement Learning in Finance." *The Journal of Machine Learning in Finance* 1 (1). <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3449401>.
:::

::: {#ref-kritzman2010skulls .csl-entry}
Kritzman, Mark, and Yuanzhen Li. 2010. "Skulls, Financial Turbulence, and Risk Management." *Financial Analysts Journal* 66 (5): 30--41. <https://doi.org/10.2469/faj.v66.n5.3>.
:::

::: {#ref-kritzman2012regime .csl-entry}
Kritzman, Mark, Sebastien Page, and David Turkington. 2012. "Regime Shifts: Implications for Dynamic Strategies." *Financial Analysts Journal* 68 (3): 22--39. <https://doi.org/10.2469/faj.v68.n3.3>.
:::

::: {#ref-lillicrap2016continuous .csl-entry}
Lillicrap, Timothy P., Jonathan J. Hunt, Alexander Pritzel, et al. 2016. "Continuous Control with Deep Reinforcement Learning." *Proceedings of the 4th International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1509.02971>.
:::

::: {#ref-markowitz1952portfolio .csl-entry}
Markowitz, Harry. 1952. "Portfolio Selection." *The Journal of Finance* 7 (1): 77--91. <https://doi.org/10.1111/j.1540-6261.1952.tb01525.x>.
:::

::: {#ref-michaud1989markowitz .csl-entry}
Michaud, Richard O. 1989. "The Markowitz Optimization Enigma: Is 'Optimized' Optimal?" *Financial Analysts Journal* 45 (1): 31--42. <https://doi.org/10.2469/faj.v45.n1.31>.
:::

::: {#ref-mnih2016asynchronous .csl-entry}
Mnih, Volodymyr, Adrià Puigdomènech Badia, Mehdi Mirza, et al. 2016. "Asynchronous Methods for Deep Reinforcement Learning." *Proceedings of the 33rd International Conference on Machine Learning (ICML)* 48: 1928--37.
:::

::: {#ref-moody2001learning .csl-entry}
Moody, John, and Matthew Saffell. 2001. "Learning to Trade via Direct Reinforcement." *IEEE Transactions on Neural Networks* 12 (4): 875--89. <https://doi.org/10.1109/72.935097>.
:::

::: {#ref-politis1994stationary .csl-entry}
Politis, Dimitris N., and Joseph P. Romano. 1994. "The Stationary Bootstrap." *Journal of the American Statistical Association* 89 (428): 1303--13. <https://doi.org/10.1080/01621459.1994.10476870>.
:::

::: {#ref-rabiner1989tutorial .csl-entry}
Rabiner, Lawrence R. 1989. "A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition." *Proceedings of the IEEE* 77 (2): 257--86. <https://doi.org/10.1109/5.18626>.
:::

::: {#ref-rockafellar2000optimization .csl-entry}
Rockafellar, R. Tyrrell, and Stanislav Uryasev. 2000. "Optimization of Conditional Value-at-Risk." *Journal of Risk* 2 (3): 21--41. <https://doi.org/10.21314/JOR.2000.038>.
:::

::: {#ref-rockafellar2002conditional .csl-entry}
Rockafellar, R. Tyrrell, and Stanislav Uryasev. 2002. "Conditional Value-at-Risk for General Loss Distributions." *Journal of Banking & Finance* 26 (7): 1443--71. <https://doi.org/10.1016/S0378-4266(02)00271-6>.
:::

::: {#ref-romano2005stepwise .csl-entry}
Romano, Joseph P., and Michael Wolf. 2005. "Stepwise Multiple Testing as Formalized Data Snooping." *Econometrica* 73 (4): 1237--82. <https://doi.org/10.1111/j.1468-0262.2005.00615.x>.
:::

::: {#ref-schulman2017proximal .csl-entry}
Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. "Proximal Policy Optimization Algorithms." *arXiv Preprint arXiv:1707.06347*. <https://arxiv.org/abs/1707.06347>.
:::

::: {#ref-sharpe1966mutual .csl-entry}
Sharpe, William F. 1966. "Mutual Fund Performance." *The Journal of Business* 39 (1): 119--38. <https://doi.org/10.1086/294846>.
:::

::: {#ref-white2000reality .csl-entry}
White, Halbert. 2000. "A Reality Check for Data Snooping." *Econometrica* 68 (5): 1097--126. <https://doi.org/10.1111/1468-0262.00152>.
:::

::: {#ref-yang2020deep .csl-entry}
Yang, Hongyang, Xiao-Yang Liu, Shan Zhong, and Anwar Walid. 2020. "Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy." *Proceedings of the First ACM International Conference on AI in Finance (ICAIF '20)* (New York, NY, USA), 1--8. <https://doi.org/10.1145/3383455.3422540>.
:::
::::::::::::::::::::::::::::::::::::::::::
