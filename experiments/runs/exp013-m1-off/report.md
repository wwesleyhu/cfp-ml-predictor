# Experiment `exp013-m1-off`: M1[off_idx]

> **run_id** `exp013-m1-off` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H5: Test M1 with offense index alone (single-feature dev AUC 0.651 vs composite 0.840).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.6894 |
| Brier | 0.2481 |
| accuracy (not used for decisions) | 0.514 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.1682 [+0.0222, +0.2604] |
| vs B1 seed | -0.0515 [-0.1075, +0.0171] |
| vs B0 coin flip | -0.0037 [-0.0220, +0.0241] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.6804 is optimistic): `{"lambda": 100.0, "half_life": 8.0, "norm": "global", "margin_cap": null, "gamma0": "1x", "lambda_gamma": 8.0}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
