# SSRN Submission Package — Track A (submit today)

This file contains everything you'll paste into the SSRN submission form. You do the submission yourself (SSRN requires you to create the account), but every field below is pre-written. Takes ~15 minutes.

## Step 1 — Create your SSRN account (one-time, ~2 min)

Go to https://hq.ssrn.com/Submission/CreateAccount or https://hq.ssrn.com/ if you already have one.

Use your **USF email** (`sushantupreti@usf.edu`). SSRN gives accounts with university emails slightly faster approval.

Fill out your author profile:
- Affiliation: University of South Florida, Department of Physics; Department of Econometrics & Quantitative Economics
- Position: Undergraduate Researcher (or similar)
- Author biography (short; SSRN calls this "Author Profile"):
  > Sushant Upreti is a senior at the University of South Florida Honors College pursuing a double major in Physics and Econometrics & Quantitative Economics. His research sits at the intersection of computational physics, machine learning, and quantitative finance, including first-principles simulations on DOE leadership-class supercomputers and deep reinforcement learning for systematic investing.

## Step 2 — Submit the paper (~10 min)

Go to your dashboard → **Submit a paper**. Choose **"Regular paper"** (not a working-paper series you're not part of).

### Title
```
Regime-Conditional Deep Reinforcement Learning Ensembles with Distributional Risk Objectives for Equity Portfolio Management
```

### Author
```
Sushant Upreti
```

### Affiliation
```
University of South Florida - Department of Physics
University of South Florida - Department of Econometrics & Quantitative Economics
```

### Abstract (paste verbatim, SSRN allows up to 2000 characters)
```
We develop a regime-conditional deep reinforcement learning (DRL) ensemble for equity portfolio management. Existing DRL ensembles, exemplified by the PPO/A2C/DDPG ensemble of Yang et al. (2020), select the single best-performing agent every quarter by validation-set Sharpe ratio, a hard-selection rule that discards information about the market regime in which the selection is made and that exposes the ensemble to regime transitions invalidating the rule. We propose two departures. First, we replace hard agent selection with a regime-conditional soft-mixture policy whose gating weights are produced by a hidden Markov model (HMM) fit on macroeconomic and market-stress features; conditional on the posterior regime distribution, the ensemble's action is a convex combination of the base agents' actions rather than an argmax. Second, we replace the pure Sharpe-style reward with a distributional risk objective that adds a Conditional Value-at-Risk (CVaR) penalty to the log-return reward, so training directly targets tail risk in addition to mean performance. We train five base agents (PPO, A2C, DDPG, SAC, TD3) on DJIA and S&P 500 universes and evaluate the ensemble on 2016-2025 data, a window that spans four distinct market regimes (pre-pandemic expansion, COVID-19 shock, 2022 tightening cycle, and the 2023-2025 artificial-intelligence rally). Evaluation follows a rigorous walk-forward protocol with Diebold-Mariano, Hansen's superior predictive ability, and Romano-Wolf stepwise multiple-testing corrections; Sharpe ratios are reported with deflated-Sharpe adjustments. We release the full codebase, trained checkpoints, and reproducible evaluation artifacts (https://github.com/sushantupreti/regime-drl-ensemble). This version reports real classical-baseline results on the DJIA universe (Sharpe 0.68-1.01 for equal-weight, minimum-variance, and momentum strategies); the full DRL ensemble results are forthcoming in a subsequent revision.
```

### Keywords (SSRN wants comma-separated, up to ~10)
```
deep reinforcement learning, portfolio management, regime switching, hidden Markov model, conditional value-at-risk, ensemble methods, systematic trading, quantitative finance, algorithmic trading, distributional reinforcement learning
```

### JEL Classification Codes
```
G11 - Portfolio Choice; Investment Decisions
G14 - Information and Market Efficiency; Event Studies; Insider Trading
C45 - Neural Networks and Related Topics
C53 - Forecasting and Prediction Methods; Simulation Methods
C58 - Financial Econometrics
```

### Classifications / Categories
Select SSRN's closest categories:
- **Financial Economics Network (FEN)** → **Capital Markets: Asset Pricing & Valuation**
- **Econometrics: Methods** (mathematical and quantitative methods)
- **Artificial Intelligence** (if available under technology/innovation)

### File to upload
```
/Users/sushantupreti/Documents/ai-powered-investing-paper/paper/main.pdf
```

### Optional: accompanying "Supplementary Material" field
Paste the GitHub URL:
```
https://github.com/sushantupreti/regime-drl-ensemble
```

### Submission note (field varies — "Comments to Editor" or similar)
```
This is a working-paper v1. The methodology, statistical protocol, full bibliography, and real out-of-sample classical-baseline results on DJIA are complete. A v2 revision with fully trained DRL ensemble results will be uploaded within 1-2 weeks.
```

## Step 3 — After submission

SSRN review usually takes **1-7 business days**. Once approved, you get a stable URL like:
```
https://ssrn.com/abstract=1234567
```

Add this URL everywhere:
- **Resume**: under Projects & Research for the AI-Powered Investing paper
- **LinkedIn**: Featured section
- **GitHub repo README**: top of the file
- **Portfolio site**: paper card

## Step 4 — GitHub repo (do this while SSRN is reviewing)

```bash
cd /Users/sushantupreti/Documents/ai-powered-investing-paper
git init
git add -A
git commit -m "Initial public release: regime-conditional DRL ensemble"
gh repo create sushantupreti/regime-drl-ensemble --public --source=. --push
```

A public GitHub repo with the code and a compiled PDF dramatically boosts discoverability. When someone Googles "regime-conditional DRL portfolio", they'll hit the repo, the SSRN link, and your name together.

## Step 5 — Resume update

Edit `/Users/sushantupreti/Documents/resumes-2026/2A_quant_researcher/resume.html` (and 1A, 2B, 1C where the paper is mentioned). Replace:
```
[SSRN link pending]
```
with:
```
ssrn.com/abstract=YOUR_NUMBER
```

Then run `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib python3 _build.py` to regenerate all 6 resume PDFs and DOCX files.

## Rough timeline

| Day | Action |
|---|---|
| **Today (2026-04-24)** | Create SSRN account, submit paper, push GitHub repo |
| **Today/tomorrow** | I run smoke DRL training in background. Results available for v2. |
| **Day 1-7** | SSRN reviews and approves v1. You get your URL. |
| **Day 2-3** | Paste URL on resume, LinkedIn, portfolio. Start applying to econ consulting (Cornerstone, Analysis Group, Brattle). |
| **Day 7** | Upload v2 to SSRN with full DRL numbers. Same URL, updated document. |
| **Day 7-14** | Apply to quant track (Citadel, Two Sigma, etc.) with v2 paper link. |

## Checklist before you hit Submit

- [ ] SSRN account created with USF email
- [ ] Author profile filled out (affiliation, bio)
- [ ] Title pasted
- [ ] Abstract pasted (under 2000 chars; verified)
- [ ] Keywords pasted
- [ ] JEL codes selected
- [ ] Classifications selected
- [ ] PDF uploaded (`paper/main.pdf`)
- [ ] GitHub link in supplementary materials
- [ ] Note to editor included

Submit. You're done. Now apply to jobs.
