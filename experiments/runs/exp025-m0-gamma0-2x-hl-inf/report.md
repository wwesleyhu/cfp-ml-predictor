# Experiment `exp025-m0-gamma0-2x-hl-inf`: M0[Δs]

> **run_id** `exp025-m0-gamma0-2x-hl-inf` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

**Notes:** Refinement around exp003 (beats A=True): combine gamma0=2x (best H1) with half_life=.inf (best H3).

| metric (dev nested LOSO) | value |
|---|---|
| log loss | 0.5125 |
| Brier | 0.1704 |
| accuracy (not used for decisions) | 0.771 |

| delta log loss (negative = this run better), 90% season-block CI | |
|---|---|
| vs Phase A baseline | -0.0087 [-0.0157, +0.0006] |
| vs B1 seed | -0.2284 [-0.3662, -0.0260] |
| vs B0 coin flip | -0.1806 [-0.2885, -0.0108] |

Final hyperparameters (plain LOSO on all dev seasons; selection loss 0.5125 is optimistic): `{"lambda": 0.31622776601683794, "half_life": "inf", "norm": "global", "margin_cap": null, "gamma0": "2x", "lambda_gamma": 8.0}`

Grid size: 22. norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)
