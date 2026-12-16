# Experiment `exp003-m0-gamma0-2x`: M0[Δs]

> **run_id** `exp003-m0-gamma0-2x` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H1: Test doubled home-field prior mean (gamma0=2x = 0.50 logit) vs Phase A default (1x).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5148 |
| Brier | 0.1715 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0064 [-0.0114, -0.0001] |
| vs B1 seed | -0.2261 [-0.3623, -0.0250] |
| vs B0 coin flip | -0.1784 [-0.2850, -0.0099] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5113 is optimistic): `{"lambda": 1.0, "half_life": 4.0, "norm": "global", "margin_cap": null, "gamma0": "2x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
