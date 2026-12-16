# Experiment `exp014-m1-off-def-cfp`: M1[off_idx,def_idx,coach_cfp]

> **run_id** `exp014-m1-off-def-cfp` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H5: Test whether coach_cfp (previous CFP appearances) adds signal beyond [off_idx, def_idx].

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5408 |
| Brier | 0.1806 |
| accuracy (not used for decisions) | 0.743 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0196 [+0.0093, +0.0291] |
| vs B1 seed | -0.2001 [-0.3323, -0.0010] |
| vs B0 coin flip | -0.1523 [-0.2561, +0.0113] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5365 is optimistic): `{"lambda": 100.0, "half_life": 2.0, "norm": "raw", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
