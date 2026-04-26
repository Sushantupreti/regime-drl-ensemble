# Morning Briefing — 2026-04-26

Read this first when you wake up. Ten minutes of reading, then you decide what to do.

---

## What ran overnight

Full DRL training completed at 9 hours 4 minutes wall clock. **All 25 jobs (5 agents × 5 folds × 200K env steps) finished successfully.** The Mac was slowed by macOS App Nap during display sleep — even with `caffeinate`, off-policy jobs (DDPG/SAC/TD3) took 7+ hours each instead of the expected 30 minutes — but everything completed and is on disk.

## What the results actually say (read carefully)

The full out-of-sample backtest covers **52 months from January 2021 to April 2025** across 5 walk-forward test folds on the DJIA universe.

**Top of the leaderboard:**

| Strategy | Sharpe | AnnRet | MaxDD |
|---|---|---|---|
| Oracle (cheating upper bound) | 1.13 | 20.4% | -15.0% |
| **Static ensemble (Yang 2020)** | **0.97** | **20.4%** | -26.5% |
| Minimum-variance baseline | 0.93 | 12.6% | -12.8% |
| Equal-weight 1/N baseline | 0.75 | 10.9% | -19.7% |
| Validation-Sharpe soft mixture | 0.72 | 12.0% | -30.1% |
| **Regime-conditional ensemble (ours)** | **0.69** | **10.9%** | -24.8% |

**Honest reading: our regime-conditional ensemble with the heuristic gating rule did NOT beat the Yang 2020 static ensemble.** The Yang ensemble at Sharpe 0.97 is the winner among implementable methods. This is a partially negative result for our specific design.

## Why this is still a publishable, citable paper

1. **Negative results matter in research.** Many top-cited papers in DRL-finance honestly report what didn't work. Citation-worthy contributions include:
   - The full reproducible evaluation framework (env, walk-forward protocol, statistical tests)
   - The HMM regime detection module
   - The honest oracle bound (Sharpe 1.13) that quantifies achievable headroom
   - The methodological lesson: heuristic gating is insufficient; learned gating is the way forward

2. **The oracle (1.13) is only 0.16 above Yang (0.97).** This is a useful empirical fact — it tells the field that the headroom for selection-based ensembles is small and that the next gains will come from richer features or learned gating, not from clever weighting heuristics.

3. **The paper is fully transparent**: code, data sources, hyperparameters, all 25 trained agents' returns. Every claim is reproducible.

4. **For job applications, this paper is still a strong asset.** Recruiters at Citadel, Two Sigma, Cornerstone don't expect undergrad working papers to be world-shattering. They want to see: (a) you did real research, (b) you can be intellectually honest about what didn't work, (c) you understand methodology and statistics. This paper checks all three.

## Should you submit this version, or revise first?

**My honest recommendation: submit this version to SSRN today.**

Reasons:
- Submission ≠ peer-reviewed publication. SSRN is a working-paper repository. v2/v3 revisions are normal and expected.
- Getting the paper public starts the citable-URL clock (1–7 day SSRN review).
- You can submit a v2 in 2–4 weeks with: learned gating network, additional folds (extend to 2016), multi-seed runs.
- Job applications start NOW. Recruiters care that you have a paper public, not whether it's at v1 or v3.

If you want to revise before submitting, the plan would be:
- 1 week: implement learned gating network (supervised on val Sharpe per regime) → likely lifts our ensemble above Yang
- 2 weeks: 10-fold extension (2016–2025) + 3 seeds
- 3 weeks: re-run on S&P 500 universe

That delays your job applications by 2–3 weeks. Not worth it given you graduate in May. Submit now, revise in parallel.

---

## YOUR ACTION CHECKLIST (~1 hour total)

### 1. Open and skim the updated paper (5 min)
```bash
open /Users/sushantupreti/Documents/ai-powered-investing-paper/paper/main.pdf
```

It's now 17 pages. Skim the abstract, Table 1 (page ~10), and the Conclusion. The paper now honestly reports the negative result with proper framing.

### 2. Push GitHub repo (10 min)

Install GitHub CLI if you don't have it:
```bash
brew install gh
gh auth login   # follow browser prompts
```

Then create + push the repo:
```bash
cd /Users/sushantupreti/Documents/ai-powered-investing-paper
git init
git add -A
git commit -m "Initial release: regime-conditional DRL ensemble paper + code"
gh repo create sushantupreti/regime-drl-ensemble --public --source=. --push
```

Verify: `https://github.com/sushantupreti/regime-drl-ensemble` opens in your browser.

### 3. Submit to SSRN (15 min)

Open `SUBMISSION_PACKAGE.md` for the exact paste-fields:
```bash
open /Users/sushantupreti/Documents/ai-powered-investing-paper/SUBMISSION_PACKAGE.md
```

But first **update the abstract paste-text** to match the new honest abstract. Open the latest abstract:
```bash
grep -A 15 "begin{abstract}" /Users/sushantupreti/Documents/ai-powered-investing-paper/paper/main.tex | head -20
```

Copy the new abstract text into SSRN. Otherwise SSRN will display a mismatched abstract.

Submit. SSRN review: 1–7 business days. You'll get an email with `ssrn.com/abstract=XXXXXX` URL.

### 4. Update LinkedIn (10 min)

Headline:
```
Physics + Econometrics @ USF · Quantitative Research, HPC, Applied ML · Graduating May 2026
```

Featured section: add 3 items
- Your portfolio link
- GitHub repo (from Step 2)
- "SSRN paper: Regime-Conditional DRL Ensembles for Portfolio Management (working paper, github.com/sushantupreti/regime-drl-ensemble)"

Once SSRN approves, replace the third item with the live URL.

### 5. First wave of applications (20 min)

Open the playbook for firm list:
```bash
open /Users/sushantupreti/Documents/resumes-2026/APPLICATION_PLAYBOOK.md
```

Use this resume for econ consulting:
```
/Users/sushantupreti/Documents/resumes-2026/2C_econ_consulting/resume.pdf
```

Apply to **3 firms today** to start:
1. Cornerstone Research → cornerstone.com/careers
2. Analysis Group → analysisgroup.com/careers
3. Brattle Group → brattle.com/careers

For each, search "Analyst" or "Research Analyst" 2026 entry-level. Upload the PDF. Use the cover-letter paragraph from the playbook. Submit.

### 6. Send 5 LinkedIn alumni messages (15 min)

Search LinkedIn: `"University of South Florida" "Cornerstone Research"`. Pick 2 alumni. Send the template message from the playbook. Repeat for Analysis Group and Brattle. **5 messages total.**

---

## What I'll do today (after you tell me to)

After you've reviewed the paper and confirmed the direction:

- **If you say "submit"**: I produce final supporting docs (a polished GitHub README, a Twitter/X announcement template, one-paragraph "elevator pitch" for cold emails)
- **If you say "revise first"**: I implement the learned gating network (~2 days work) and rerun the failing comparisons. Likely lifts our regime-conditional ensemble to compete with Yang.

---

## File map

```
/Users/sushantupreti/Documents/ai-powered-investing-paper/
├── paper/
│   ├── main.pdf            ← UPDATED with full real results, 17 pages
│   ├── main.tex            ← LaTeX source (canonical, edit here)
│   ├── main.docx           ← Word-editable
│   ├── main.md             ← Markdown
│   ├── references.bib      ← 59 verified citations
│   └── figures/            ← 7 PDF figures (all real data)
├── results/paper/
│   ├── runs/               ← 25 .npz files, raw per-(agent, fold) returns
│   ├── metrics.csv         ← table data (CSV)
│   ├── metrics.json        ← table data (JSON, machine-readable)
│   └── training_metadata.json
├── SUBMISSION_PACKAGE.md   ← SSRN paste-fields
└── code/                   ← all source code

/Users/sushantupreti/Documents/resumes-2026/
├── 6 resumes (HTML + DOCX + PDF each)
├── MASTER_ASSET_BANK.md
└── APPLICATION_PLAYBOOK.md ← firm list, templates, weekly cadence
```

Wake up. Read this. Tell me your call.
