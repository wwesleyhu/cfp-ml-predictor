# Experiment `exp011-m0-norm-raw`: M0[Δs]

> **run_id** `exp011-m0-norm-raw` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H4: Fix norm=raw to test unscaled composite differences vs global z-scoring.

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5202 |
| Brier | 0.1730 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0011 [-0.0063, +0.0065] |
| vs B1 seed | -0.2207 [-0.3581, -0.0165] |
| vs B0 coin flip | -0.1730 [-0.2816, -0.0014] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5183 is optimistic): `{"lambda": 31.622776601683793, "half_life": 8.0, "norm": "raw", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 44. 
