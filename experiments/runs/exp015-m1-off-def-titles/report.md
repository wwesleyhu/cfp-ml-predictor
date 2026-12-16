# Experiment `exp015-m1-off-def-titles`: M1[off_idx,def_idx,coach_titles]

> **run_id** `exp015-m1-off-def-titles` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H5: Test whether coach_titles adds signal beyond [off_idx, def_idx].

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5396 |
| Brier | 0.1804 |
| accuracy (not used for decisions) | 0.743 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0183 [+0.0078, +0.0281] |
| vs B1 seed | -0.2013 [-0.3330, -0.0025] |
| vs B0 coin flip | -0.1536 [-0.2570, +0.0087] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5350 is optimistic): `{"lambda": 100.0, "half_life": 2.0, "norm": "raw", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
