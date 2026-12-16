# Holdout evaluation (single shot, TDD §7.5)

> **run_id** `holdout-663dbec93aeb` · **data_hash** `11f1992eeb68dff0` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (60 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

Model: M0[Δs] · model hash `ef9b001484934fdc` · attempt 1 · 2026-12-16T02:25:05+00:00

Scored games: 14; excluded: 2020-SF-1, 2020-SF-2, 2020-F-1 (teams without index scores (2020 is unscored in the dataset)).

| | log loss | Brier | accuracy |
|---|---|---|---|
| model | 0.5880 | 0.2099 | 0.643 |
| B1 | 0.6766 | 0.2418 | 0.500 |
| B0 | 0.6931 | 0.2500 | 0.500 |

- Model log loss 90% CI (games resampled within season): [0.3667, 0.8293]
- Δ vs B1: -0.0886 [-0.2749, +0.1222] · Δ vs B0: -0.1052 [-0.3273, +0.1334]
- B2 market: coverage 0/14
- **S1b** (no worse than B1, point estimate): **PASS**
- Dev nested-LOSO reference for the same spec: log loss 0.5212

Per season:

| season | n | log loss | Brier |
|---|---|---|---|
| 2015 | 3 | 0.3572 | 0.1030 |
| 2025 | 11 | 0.6509 | 0.2391 |

Calibration (favourite-oriented):

| bin (P fav) | n | mean pred | observed | 90% consistency band | within |
|---|---|---|---|---|---|
| [0.5, 0.6) | 4 | 0.577 | 0.500 | [0.250, 1.000] | yes |
| [0.6, 0.7) | 3 | 0.649 | 0.333 | [0.333, 1.000] | yes |
| [0.7, 0.8) | 1 | 0.742 | 1.000 | [0.000, 1.000] | yes |
| [0.8, 0.9) | 2 | 0.879 | 0.500 | [0.500, 1.000] | yes |
| [0.9, 1.0) | 4 | 0.938 | 1.000 | [0.750, 1.000] | yes |

With ~14 scoreable games this is a check for gross overfitting/miscalibration, not a precise estimate.
