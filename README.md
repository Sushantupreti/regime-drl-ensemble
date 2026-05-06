# Regime-Conditional Deep Reinforcement Learning Ensembles with Distributional Risk Objectives for Equity Portfolio Management

**Sushant Upreti** · University of South Florida

[**SSRN: ssrn.com/abstract=6653381**](https://ssrn.com/abstract=6653381) · [Paper (PDF)](paper/main.pdf) · [BibTeX](CITATION.cff)

## TL;DR

We replace the hard-selection rule in the classic Yang et al. (2020) DRL ensemble with a **regime-conditional soft-mixture policy** gated by an HMM posterior over market regimes, and we train each base agent with a **distributional CVaR-augmented reward** so tail-risk awareness is learned end to end rather than imposed post hoc. We evaluate on 2016–2025 (pre-COVID, COVID shock, 2022 bear, 2023–25 AI rally) under a rigorous walk-forward protocol with Diebold-Mariano, Hansen SPA, and Romano-Wolf multiple-testing corrections.

## What is in this repository

| Path | Purpose |
|---|---|
| `paper/` | LaTeX source of the paper, compiled `main.pdf`, references.bib |
| `code/data/` | Data fetching (Yahoo prices, FRED macro, Cboe VIX) and feature engineering |
| `code/regime/` | Gaussian HMM regime detector with BIC model selection |
| `code/env/` | Gymnasium portfolio-management environment with CVaR reward |
| `code/agents/` | Base DRL agents (PPO, A2C, DDPG, SAC, TD3) via stable-baselines3 |
| `code/ensemble/` | Regime-conditional soft-mixture ensemble + gating network |
| `code/evaluation/` | Walk-forward protocol, metrics, statistical tests |
| `code/experiments/` | Top-level experiment runners |
| `code/utils/` | Plotting, I/O, seeding |
| `configs/` | YAML experiment configurations |
| `results/` | Output tables, figures, run logs (populated by experiments) |
| `scripts/` | Convenience scripts (reproduce all, reproduce one fold, etc.) |

## Reproduction

Full reproduction of the results in the paper takes approximately:

- **Laptop (CPU-only)**: ~48 hours for the DJIA universe; not recommended for S&P 500.
- **Single RTX-4090 / A100**: ~8 hours for DJIA, ~36 hours for S&P 500.
- **8x A100 or HPC allocation**: ~2 hours for DJIA, ~6 hours for S&P 500.

### Quick start

```bash
# 1. Create environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Fetch data (~2 minutes)
python -m code.experiments.fetch_data --universe djia

# 3. Fit HMM regime module (~30 seconds)
python -m code.experiments.fit_regime

# 4. Train base DRL agents (long running; uses GPU if available)
python -m code.experiments.train_agents --config configs/djia.yaml

# 5. Train gating network + run walk-forward evaluation
python -m code.experiments.train_ensemble --config configs/djia.yaml
python -m code.experiments.evaluate --config configs/djia.yaml

# 6. Generate paper tables and figures
python -m code.utils.make_tables --config configs/djia.yaml
python -m code.utils.make_figures --config configs/djia.yaml
```

### Full reproduction

```bash
make reproduce-all   # DJIA universe, full sweep, 3 seeds
```

All random seeds are logged; results are deterministic modulo library version drift.

## Data sources

All data are public; no paid subscription required.

| Source | What | URL |
|---|---|---|
| Yahoo Finance | Daily adjusted close prices for S&P 500 and DJIA constituents | via `yfinance` |
| FRED | Term spread (DGS10-DGS3MO), credit spread (BAA-AAA), industrial production, unemployment | via `pandas-datareader` |
| Cboe | VIX (`^VIX` on Yahoo) | via `yfinance` |

## Results

Results tables and figures are populated into `results/` once experiments complete. The paper (`paper/main.tex`) reads these via `\input{tables/*.tex}` and `\includegraphics{figures/*.pdf}`; placeholder boxes will be replaced on recompile.

## Citing

If you use this codebase, please cite:

```bibtex
@article{upreti2026regime,
  author  = {Sushant Upreti},
  title   = {Regime-Conditional Deep Reinforcement Learning Ensembles with Distributional Risk Objectives for Equity Portfolio Management},
  journal = {Working Paper},
  year    = {2026},
  url     = {https://github.com/sushantupreti/regime-drl-ensemble}
}
```

## License

MIT License, see [LICENSE](LICENSE). Research and commercial use permitted; attribution appreciated.

## Acknowledgments

Research mentorship and computational support from Prof. Ivan Oleynik and the Oleynik Computational Materials Physics group at the University of South Florida.
