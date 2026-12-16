# Experiment `exp019-m2-cap-35`: M2[Δs]

> **run_id** `exp019-m2-cap-35` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** H6: Test M2[composite] with fixed margin_cap=35 points (Phase A M2 plain-LOSO choice).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5241 |
| Brier | 0.1751 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | +0.0028 [-0.0241, +0.0419] |
| vs B1 seed | -0.2168 [-0.3757, +0.0179] |
| vs B0 coin flip | -0.1691 [-0.2984, +0.0328] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5009 is optimistic): `{"lambda": 0.001, "half_life": 4.0, "norm": "raw", "margin_cap": 35.0, "gamma0": "1x", "lambda_gamma": 0.08}`

Grid size: 88. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
