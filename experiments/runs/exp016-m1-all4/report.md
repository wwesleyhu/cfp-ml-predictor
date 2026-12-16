# Experiment `exp016-m1-all4`: M1[off_idx,def_idx,coach_cfp,coach_titles]

> **run_id** `exp016-m1-all4` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H5: Test all four registered components together in M1.

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5592 |
| Brier | 0.1901 |
| accuracy (not used for decisions) | 0.743 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0380 [+0.0108, +0.0793] |
| vs B1 seed | -0.1817 [-0.3204, +0.0198] |
| vs B0 coin flip | -0.1339 [-0.2444, +0.0343] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5329 is optimistic): `{"lambda": 1.0, "half_life": 4.0, "norm": "global", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
