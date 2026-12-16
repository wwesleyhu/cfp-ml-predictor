# Experiment `exp027-m0-gamma0-2x-lgamma-80`: M0[Δs]

> **run_id** `exp027-m0-gamma0-2x-lgamma-80` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** Refinement around exp003 (beats A=True): tighten prior strength lambda_gamma=80 around gamma0=2x.

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5149 |
| Brier | 0.1716 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0063 [-0.0113, -0.0001] |
| vs B1 seed | -0.2260 [-0.3623, -0.0246] |
| vs B0 coin flip | -0.1782 [-0.2851, -0.0095] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5114 is optimistic): `{"lambda": 1.0, "half_life": 4.0, "norm": "global", "margin_cap": null, "gamma0": "2x", "lambda_gamma": 80.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
