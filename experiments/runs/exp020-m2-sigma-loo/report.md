# Experiment `exp020-m2-sigma-loo`: M2[Δs] +sigma_loo

> **run_id** `exp020-m2-sigma-loo` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H6: Test M2[composite] with sigma_loo=true to avoid in-sample shrinkage of residual sigma.

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5212 |
| Brier | 0.1744 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0001 [-0.0178, +0.0265] |
| vs B1 seed | -0.2198 [-0.3695, +0.0029] |
| vs B0 coin flip | -0.1720 [-0.2926, +0.0183] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.4974 is optimistic): `{"lambda": 0.001, "half_life": 2.0, "norm": "raw", "margin_cap": 35.0, "gamma0": "1x", "lambda_gamma": 0.08}`

Grid size: 264. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
