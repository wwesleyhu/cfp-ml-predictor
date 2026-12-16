# Experiment `exp010-m0-norm-global`: M0[Δs]

> **run_id** `exp010-m0-norm-global` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H4: Fix norm=global (removes raw from inner search; Phase A inner folds always picked global).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5212 |
| Brier | 0.1737 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0000 [+0.0000, +0.0000] |
| vs B1 seed | -0.2197 [-0.3522, -0.0220] |
| vs B0 coin flip | -0.1719 [-0.2760, -0.0069] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5178 is optimistic): `{"lambda": 1.0, "half_life": 8.0, "norm": "global", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 44. 
