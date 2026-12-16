# Model card: CFB Playoff win-probability model

> **run_id** `report-45b081c5fcaf` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

## Status by phase (TDD §13)

- **Phase A** (pipeline + initial model): done: chosen **M0[Δs]**
- **Phase B** (experiments): see ledger below
- **Phase C** (freeze → fit dev → holdout once): model_dev.json not fit yet; holdout NOT scored
- **Phase D** (fit all → predict): not run

## Model

- Spec: M0[Δs]; latent gap μ = βᵀΔx + γ·h, no intercept (logit link)
- Frozen hyperparameters: `λ=1, H=8, norm=global, γ₀=1x, λ_γ=8`
- Dev nested-LOSO: log loss 0.5212, Brier 0.1737, accuracy 0.771
- vs B1 (seed): -0.2197 [-0.3522, -0.0220]; vs B0: -0.1719 [-0.2760, -0.0069]
- S1 PASS · S2 PASS · S3 not evaluable: no closing moneylines in data/raw/market_lines.csv (TDD O3 open)

![reliability](reliability.png)

## Holdout

- not scored yet (Phase C, Wesley).

## Phase B experiment ledger

Trials used: 0/60 (phase_a_baseline and refusals excluded)

| trial | run_id | status | label | log loss | Δ vs Phase A [90% CI] | beats A | complexity |
|---|---|---|---|---|---|---|---|
|  | phase_a_baseline | ok | M0[Δs] | 0.5212 |  | None | [0, 1, 0, 0] |

## Known limitations

- Leakage: 2014–2025 index values are end-of-season SP+ (include the playoff games). Historical metrics are inflated until re-scored from end-of-regular-season SP+.
- n ≈ 35 dev games; every delta has a wide season-block CI.
- γ (home field) is identified from 4 dev games (8 with 2025); it is mostly its prior.
- 2020 is unscored, so the 2020 holdout games cannot be evaluated.
- No closing moneylines yet: B2 / S3 not evaluable (TDD O3).
- QF onward treated as neutral (A3), including No. 1 Georgia's Peach Bowl in Atlanta in 2026.
- Bracket probability bands are season-block bootstrap 5th–95th percentiles over ~11 seasons; in the TDD §11 recovery simulation that interval covered the true β only ~81–83% of the time at nominal 90%. Coefficient intervals use the few-cluster correction t(G−1)·√(G/(G−1)) (0.88–0.93 coverage; D22).

