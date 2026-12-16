# Experiment `exp021-m2-off-def`: M2[off_idx,def_idx]

> **run_id** `exp021-m2-off-def` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H6: Test M2 with separate offense and defense components [off_idx, def_idx].

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5567 |
| Brier | 0.1860 |
| accuracy (not used for decisions) | 0.743 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0355 [+0.0136, +0.0655] |
| vs B1 seed | -0.1842 [-0.3320, +0.0379] |
| vs B0 coin flip | -0.1364 [-0.2577, +0.0529] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5046 is optimistic): `{"lambda": 0.001, "half_life": 2.0, "norm": "raw", "margin_cap": 35.0, "gamma0": "1x", "lambda_gamma": 0.08}`

Grid size: 264. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
