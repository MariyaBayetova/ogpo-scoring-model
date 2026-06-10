# Insurance Loss Ratio Scoring Model (OGPO)

ML scoring model for fair insurance pricing — developed for **KBTU Risk Management Case Competition 2026** (Freedom Insurance). Team **Girls Generation** — 🥈 **2nd place** out of 59 teams.

## Problem

OGPO (mandatory motor third-party liability insurance) is chronically unprofitable: historical tariffs are averaged and don't reflect individual driver risk. Careful drivers overpay, risky drivers underpay.

**Goal:** reduce the portfolio Loss Ratio from **121.58%** to a healthy **70%** through fair, individualized pricing.

## Approach: Frequency-Severity

Two independent models, because the probability of an accident and the size of the payout depend on different factors:

```
expected_loss = P(claim) × E[severity | claim]
premium_new   = expected_loss × scale / 0.70
```

| Component | Task | Target |
|-----------|------|--------|
| Frequency | P(accident) | is_claim (0/1) |
| Severity | expected payout | log1p(claim_amount) |

Two algorithms compared: **LightGBM** and **XGBoost**.

## Key Methodology

- **OOF-safe aggregates** — policy-level features (avg KBM, max risk) recomputed inside each CV fold to prevent data leakage through shared `contract_number`
- **StratifiedGroupKFold** — all rows of one policy stay in the same fold
- **Regional severity correction** — multiplicative factor per region (17 regions, n≥10 claims)
- **Three-level holdout recalibration** — scale → scale_h → group-wise scale, ensuring LR ≈ 70% on unseen data

## Results

| Metric | LightGBM | XGBoost |
|--------|----------|---------|
| CV AUC (val) | 0.6150 | 0.6269 |
| GINI | 0.2300 | 0.2538 |
| R² severity | 0.2752 | 0.3303 |
| Noise robustness | 0.9928 | 0.9806 |
| **LR on holdout** | **70.02%** | **70.00%** |

- **26%** of careful drivers receive an average **−28%** discount
- **74%** of risky drivers receive a fair premium increase
- ×3 increase cap respected for all 184,783 policies

## Tech Stack

`Python` · `LightGBM` · `XGBoost` · `pandas` · `scikit-learn` · `scipy`

## Structure

```
notebooks/   — full pipelines (LightGBM, XGBoost)
results/     — final predictions per policy
```

> Note: datasets are not included — they are proprietary to Freedom Insurance.

## 👥 Team: Girls Generation
**Maqsut Narikbayev University (MNU)**

---

* **Mariya Bayetova** — *Team Lead*
* **Dayana Akhmedina**
* **Merey Qazbek**
* **Nazerke Mukhtarova**
* **Aida Nurmakhanova**