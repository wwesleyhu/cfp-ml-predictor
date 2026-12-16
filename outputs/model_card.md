# Model card: CFB Playoff win-probability model

> **run_id** `report-00eab5ad7565` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

## Status by phase (TDD §13)

- **Phase A** (pipeline + initial model): done: chosen **M0[Δs]**
- **Phase B** (experiments): see ledger below
- **Phase C** (freeze → fit dev → holdout once): model_dev.json present; holdout scored 1×
- **Phase D** (fit all → predict): model.json present; predictions written

## Model

- Spec: M0[Δs]; latent gap μ = βᵀΔx + γ·h, no intercept (logit link)
- Frozen hyperparameters: `λ=1, H=8, norm=global, γ₀=1x, λ_γ=8`
- Dev nested-LOSO: log loss 0.5212, Brier 0.1737, accuracy 0.771
- vs B1 (seed): -0.2197 [-0.3522, -0.0220]; vs B0: -0.1719 [-0.2760, -0.0069]
- S1 PASS · S2 PASS · S3 not evaluable: no closing moneylines in data/raw/market_lines.csv (TDD O3 open)

![reliability](reliability.png)

## Dev-scope fit (model_dev.json)

- seasons [2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024], T=2024, n=35
- coefficients {'ds': 1.0156}, γ=0.2959

## Production fit (model.json)

- seasons [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025], T=2025, n=49
- coefficients {'ds': 0.9249}, γ=0.2160

## Holdout

- attempt 1 (2026-12-16T02:25:05+00:00): log loss 0.5880 vs B1 0.6766; S1b PASS

## Phase B experiment ledger

Trials used: 28/60 (phase_a_baseline and refusals excluded)

| trial | run_id | status | label | log loss | Δ vs Phase A [90% CI] | beats A | complexity |
|---|---|---|---|---|---|---|---|
|  | phase_a_baseline | ok | M0[Δs] | 0.5212 |  | None | [0, 1, 0, 0] |
| 1 | exp001-m0-gamma0-0 | ok | M0[Δs] | 0.5291 | +0.0079 [+0.0003, +0.0139] | False | [0, 1, 0, 0] |
| 2 | exp002-m0-gamma0-05x | ok | M0[Δs] | 0.5250 | +0.0037 [+0.0001, +0.0066] | False | [0, 1, 0, 0] |
| 3 | exp003-m0-gamma0-2x | ok | M0[Δs] | 0.5148 | -0.0064 [-0.0114, -0.0001] | True | [0, 1, 0, 0] |
| 4 | exp004-m0-lgamma-08 | ok | M0[Δs] | 0.5214 | +0.0002 [-0.0021, +0.0027] | False | [0, 1, 0, 0] |
| 5 | exp005-m0-lgamma-80 | ok | M0[Δs] | 0.5214 | +0.0002 [-0.0001, +0.0005] | False | [0, 1, 0, 0] |
| 6 | exp006-m0-hl-2 | ok | M0[Δs] | 0.5301 | +0.0089 [+0.0038, +0.0166] | False | [0, 1, 0, 0] |
| 7 | exp007-m0-hl-4 | ok | M0[Δs] | 0.5212 | +0.0000 [-0.0042, +0.0027] | False | [0, 1, 0, 0] |
| 8 | exp008-m0-hl-8 | ok | M0[Δs] | 0.5261 | +0.0049 [-0.0032, +0.0107] | False | [0, 1, 0, 0] |
| 9 | exp009-m0-hl-inf | ok | M0[Δs] | 0.5185 | -0.0027 [-0.0051, +0.0009] | False | [0, 1, 0, 0] |
| 10 | exp010-m0-norm-global | ok | M0[Δs] | 0.5212 | +0.0000 [+0.0000, +0.0000] | False | [0, 1, 0, 0] |
| 11 | exp011-m0-norm-raw | ok | M0[Δs] | 0.5202 | -0.0011 [-0.0063, +0.0065] | False | [0, 1, 0, 0] |
| 12 | exp012-m1-def | ok | M1[def_idx] | 0.5867 | +0.0654 [-0.0225, +0.1295] | False | [1, 1, 0, 0] |
| 13 | exp013-m1-off | ok | M1[off_idx] | 0.6894 | +0.1682 [+0.0222, +0.2604] | False | [1, 1, 0, 0] |
| 14 | exp014-m1-off-def-cfp | ok | M1[off_idx,def_idx,coach_cfp] | 0.5408 | +0.0196 [+0.0093, +0.0291] | False | [1, 3, 0, 0] |
| 15 | exp015-m1-off-def-titles | ok | M1[off_idx,def_idx,coach_titles] | 0.5396 | +0.0183 [+0.0078, +0.0281] | False | [1, 3, 0, 0] |
| 16 | exp016-m1-all4 | ok | M1[off_idx,def_idx,coach_cfp,coach_titles] | 0.5592 | +0.0380 [+0.0108, +0.0793] | False | [1, 4, 0, 0] |
| 17 | exp017-m2-cap-21 | ok | M2[Δs] | 0.5399 | +0.0186 [-0.0034, +0.0534] | False | [2, 1, 0, 0] |
| 18 | exp018-m2-cap-28 | ok | M2[Δs] | 0.5388 | +0.0176 [-0.0019, +0.0465] | False | [2, 1, 0, 0] |
| 19 | exp019-m2-cap-35 | ok | M2[Δs] | 0.5241 | +0.0028 [-0.0241, +0.0419] | False | [2, 1, 0, 0] |
| 20 | exp020-m2-sigma-loo | ok | M2[Δs] +sigma_loo | 0.5212 | -0.0001 [-0.0178, +0.0265] | False | [2, 1, 0, 1] |
| 21 | exp021-m2-off-def | ok | M2[off_idx,def_idx] | 0.5567 | +0.0355 [+0.0136, +0.0655] | False | [2, 2, 0, 0] |
| 22 | exp022-m0-gamma0-2x-rest-bye | ok | M0[Δs] +rest_bye | 0.5168 | -0.0045 [-0.0109, +0.0049] | False | [0, 2, 1, 0] |
| 23 | exp023-m0-rest-bye | ok | M0[Δs] +rest_bye | 0.5233 | +0.0021 [-0.0011, +0.0061] | False | [0, 2, 1, 0] |
| 24 | exp024-m2-sigma-loo-rest-bye | ok | M2[Δs] +rest_bye +sigma_loo | 0.5084 | -0.0128 [-0.0225, +0.0010] | False | [2, 2, 1, 1] |
| 25 | exp025-m0-gamma0-2x-hl-inf | ok | M0[Δs] | 0.5125 | -0.0087 [-0.0157, +0.0006] | False | [0, 1, 0, 0] |
| 26 | exp026-m0-gamma0-2x-hl-4 | ok | M0[Δs] | 0.5146 | -0.0067 [-0.0098, -0.0021] | True | [0, 1, 0, 0] |
| 27 | exp027-m0-gamma0-2x-lgamma-80 | ok | M0[Δs] | 0.5149 | -0.0063 [-0.0113, -0.0001] | True | [0, 1, 0, 0] |
| 28 | exp028-m0-gamma0-2x-fixed | ok | M0[Δs] | 0.5113 | -0.0099 [-0.0169, -0.0032] | True | [0, 1, 0, 0] |

## Known limitations

- Leakage: 2014–2025 index values are end-of-season SP+ (include the playoff games). Historical metrics are inflated until re-scored from end-of-regular-season SP+.
- n ≈ 35 dev games; every delta has a wide season-block CI.
- γ (home field) is identified from 4 dev games (8 with 2025); it is mostly its prior.
- 2020 is unscored, so the 2020 holdout games cannot be evaluated.
- No closing moneylines yet: B2 / S3 not evaluable (TDD O3).
- QF onward treated as neutral (A3), including No. 1 Georgia's Peach Bowl in Atlanta in 2026.
- Bracket probability bands are season-block bootstrap 5th–95th percentiles over ~11 seasons; in the TDD §11 recovery simulation that interval covered the true β only ~81–83% of the time at nominal 90%. Coefficient intervals use the few-cluster correction t(G−1)·√(G/(G−1)) (0.88–0.93 coverage; D22).

