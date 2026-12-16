# Experiment `exp023-m0-rest-bye`: M0[Δs] +rest_bye

> **run_id** `exp023-m0-rest-bye` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H7: Test rest_bye=true on Phase A default M0 to isolate rest/bye effect vs baseline.

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5233 |
| Brier | 0.1741 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0021 [-0.0011, +0.0061] |
| vs B1 seed | -0.2176 [-0.3514, -0.0177] |
| vs B0 coin flip | -0.1698 [-0.2747, -0.0032] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5155 is optimistic): `{"lambda": 0.001, "half_life": "inf", "norm": "global", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
