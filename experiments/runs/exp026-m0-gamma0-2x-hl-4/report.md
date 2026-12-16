# Experiment `exp026-m0-gamma0-2x-hl-4`: M0[Δs]

> **run_id** `exp026-m0-gamma0-2x-hl-4` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** Refinement around exp003 (beats A=True): fix half_life=4 (exp003 modal and plain-LOSO choice).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5146 |
| Brier | 0.1714 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0067 [-0.0098, -0.0021] |
| vs B1 seed | -0.2263 [-0.3612, -0.0258] |
| vs B0 coin flip | -0.1786 [-0.2848, -0.0112] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5113 is optimistic): `{"lambda": 1.0, "half_life": 4.0, "norm": "global", "margin_cap": null, "gamma0": "2x", "lambda_gamma": 8.0}`

Grid size: 22. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
