# Experiment `exp028-m0-gamma0-2x-fixed`: M0[Δs]

> **run_id** `exp028-m0-gamma0-2x-fixed` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** Refinement around exp003 (beats A=True): fix exp003 final plain-LOSO hyperparameters (grid_size=1).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5113 |
| Brier | 0.1704 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0099 [-0.0169, -0.0032] |
| vs B1 seed | -0.2296 [-0.3624, -0.0345] |
| vs B0 coin flip | -0.1819 [-0.2852, -0.0206] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5113 is optimistic): `{"lambda": 1.0, "half_life": 4.0, "norm": "global", "margin_cap": null, "gamma0": "2x", "lambda_gamma": 8.0}`

Grid size: 1. 
