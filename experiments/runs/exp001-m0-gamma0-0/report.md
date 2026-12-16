# Experiment `exp001-m0-gamma0-0`: M0[Δs]

> **run_id** `exp001-m0-gamma0-0` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H1: Test zero home-field prior mean (gamma0=0) vs Phase A default (1x = 0.25 logit).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5291 |
| Brier | 0.1766 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0079 [+0.0003, +0.0139] |
| vs B1 seed | -0.2118 [-0.3403, -0.0181] |
| vs B0 coin flip | -0.1640 [-0.2660, -0.0031] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5255 is optimistic): `{"lambda": 1.0, "half_life": 8.0, "norm": "global", "margin_cap": null, "gamma0": "0x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
