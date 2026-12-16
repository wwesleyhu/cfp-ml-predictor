# Experiment `exp022-m0-gamma0-2x-rest-bye`: M0[Δs] +rest_bye

> **run_id** `exp022-m0-gamma0-2x-rest-bye` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H7: Test rest_bye=true on best M0 so far (exp003-m0-gamma0-2x).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5168 |
| Brier | 0.1719 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0045 [-0.0109, +0.0049] |
| vs B1 seed | -0.2242 [-0.3611, -0.0214] |
| vs B0 coin flip | -0.1764 [-0.2838, -0.0068] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5097 is optimistic): `{"lambda": 1.0, "half_life": 4.0, "norm": "global", "margin_cap": null, "gamma0": "2x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
