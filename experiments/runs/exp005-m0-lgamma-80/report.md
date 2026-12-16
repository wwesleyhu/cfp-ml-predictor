# Experiment `exp005-m0-lgamma-80`: M0[Δs]

> **run_id** `exp005-m0-lgamma-80` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H2: Test 10x stronger home-field prior strength (lambda_gamma=80.0) vs Phase A default (8.0).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5214 |
| Brier | 0.1737 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0002 [-0.0001, +0.0005] |
| vs B1 seed | -0.2195 [-0.3521, -0.0217] |
| vs B0 coin flip | -0.1717 [-0.2762, -0.0065] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5179 is optimistic): `{"lambda": 1.0, "half_life": 8.0, "norm": "global", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 80.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
