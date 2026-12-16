# Phase B summary

## Recommendation
**Keep Phase A** (`phase_a_baseline`: `M0[Δs]`, `paths.frozen_spec` unchanged at `experiments/runs/phase_a_baseline/spec.json`).

Applying TDD §15.4 mechanically produces a borderline technical trigger that does not survive statistical scrutiny:
- **Lowest raw log loss (`exp024-m2-sigma-loo-rest-bye`, `0.5084`, complexity `[2, 2, 1, 1]`):** Fails **both** §15.4 checks. Its `Δ vs Phase A` CI includes 0 (`-0.0128 [-0.0225, +0.0010]`, `beats A = False`), and `./cfbm compare` shows it is **indistinguishable** from every simpler `[0, 1, 0, 0]` candidate (`phase_a_baseline`: `-0.0128 [-0.0226, +0.0014]`; `exp003-m0-gamma0-2x`: `-0.0063 [-0.0143, +0.0043]`; `exp026-m0-gamma0-2x-hl-4`: `-0.0061 [-0.0136, +0.0051]`; `exp025-m0-gamma0-2x-hl-inf`: `-0.0041 [-0.0128, +0.0057]`; `exp028-m0-gamma0-2x-fixed`: `-0.0028 [-0.0128, +0.0128]`), as well as simpler `M0 + rest_bye` (`exp022`: `-0.0083 [-0.0182, +0.0035]`) and simpler `M2` (`exp019-m2-cap-35`: `-0.0156 [-0.0423, +0.0023]`).
- **The four `beats A = True` runs (all minimum complexity `[0, 1, 0, 0]`, so no simpler run exists):** `exp003-m0-gamma0-2x` (`0.5148`, `-0.0064 [-0.0114, -0.0001]`), `exp026-m0-gamma0-2x-hl-4` (`0.5146`, `-0.0067 [-0.0098, -0.0021]`), `exp027-m0-gamma0-2x-lgamma-80` (`0.5149`, `-0.0063 [-0.0113, -0.0001]`), and `exp028-m0-gamma0-2x-fixed` (`0.5113`, `-0.0099 [-0.0169, -0.0032]`). By `./cfbm compare`, `exp028` vs `exp003` (`-0.0035 [-0.0125, +0.0017]`), `exp028` vs `exp026` (`-0.0033 [-0.0098, +0.0000]`), `exp026` vs `exp003` (`-0.0002 [-0.0040, +0.0022]`), and `exp027` vs `exp003` (`+0.0001 [-0.0001, +0.0003]`) are all **indistinguishable**. Crucially, `exp028` (`grid_size = 1`) and `exp026` (`half_life = 4`) fixed hyperparameters post-hoc from `exp003`'s plain-LOSO selection (`exp028`'s `0.5113` literally equals `exp003`'s optimistic `selection_log_loss_optimistic = 0.5113`), leaving `exp003-m0-gamma0-2x` (`grid_size = 88`, `-0.0064 [-0.0114, -0.0001]`, `hi = -0.000104`) as the only clean pre-registered nested-LOSO candidate that mechanically clears `beats A = True`.
- **Why Phase A should still be kept:** `exp003-m0-gamma0-2x` is the exact `gamma0 = 2x` run already evaluated in Phase A (`outputs/cv_report.md`: `0.5148` vs `0.5212`), which `HANDOFF.md` §4 explicitly flagged as *"Only 4 dev games have a home team, so treat this as noise-level until proven otherwise."* Its 90% CI clears 0 by just `0.000104` without multiplicity adjustment across 28 trials or small-cluster (`G = 9`) correction (`D22`), sits on the upper boundary of `{0, 0.5x, 1x, 2x}`, and doubles the domain-grounded 2.5–3 pt CFB home-field prior (`D8`) to ~5+ pts solely because 4 strong home favorites in 2024 went 4–0. If Wesley wants the strict mechanical §15.4 ledger winner instead, that candidate is `exp003-m0-gamma0-2x`.

## Best config
**Recommended (kept): `phase_a_baseline`** (`M0[Δs]`, final hparams `lambda=1.0, half_life=8.0, norm=global, gamma0=1x, lambda_gamma=8.0`, `experiments/configs/phase_a_baseline.yaml` / `experiments/runs/phase_a_baseline/spec.json`):
- dev nested-LOSO log loss: `0.5212` (Brier `0.1737`, accuracy `0.771`; note `cfbm` computes 90% season-block bootstrap CIs on paired deltas rather than absolute log loss)
- Δ vs Phase A: `0.0000` (baseline)
- Δ vs B1: `-0.2197 [-0.3522, -0.0220]` (90% season-block CI)
- Δ vs B0: `-0.1719 [-0.2760, -0.0069]`

**Best clean Phase B candidate passing §15.4 mechanically: `exp003-m0-gamma0-2x`** (`M0[Δs]`, final hparams `lambda=1.0, half_life=4.0, norm=global, gamma0=2x, lambda_gamma=8.0`, `experiments/configs/m0-gamma0-2x.yaml` / `experiments/runs/exp003-m0-gamma0-2x/spec.json`):
- dev nested-LOSO log loss: `0.5148` (Brier `0.1715`, accuracy `0.771`; full `grid_size = 88`)
- Δ vs Phase A: `-0.0064 [-0.0114, -0.0001]` (90% season-block CI; exact `hi = -0.000104`)
- Δ vs B1: `-0.2261 [-0.3623, -0.0250]`
- Δ vs B0: `-0.1784 [-0.2850, -0.0099]`

*(Other notable runs for completeness, not selected: `exp028-m0-gamma0-2x-fixed` got `0.5113`, Brier `0.1704`, Δ vs Phase A `-0.0099 [-0.0169, -0.0032]`, Δ vs B1 `-0.2296 [-0.3624, -0.0345]`, but is an un-nested `grid_size=1` evaluation of `exp003`'s plain-LOSO winner; `exp024-m2-sigma-loo-rest-bye` got `0.5084`, Brier `0.1701`, Δ vs Phase A `-0.0128 [-0.0225, +0.0010]`, Δ vs B1 `-0.2325 [-0.3744, -0.0222]`, failing both §15.4 rules.)*

## Trials
28 of 60 used (`28 ok / 0 failed / 0 rejected`; `phase_a_baseline` excluded).

```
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
```

### Hypothesis summary
- **H1 (`gamma0` ∈ `{0, 0.5x, 2x}`, trials 1–3):** Log loss varied monotonically (`0.5291` at `0`, `0.5250` at `0.5x`, `0.5148` at `2x` vs `0.5212` at `1x`), with `gamma0=2x` (`exp003`) clearing 0 by `0.000104` (`-0.0064 [-0.0114, -0.0001]`) on the 4 home games in 2024.
- **H2 (`lambda_gamma` ∈ `{0.8, 80}`, trials 4–5):** Both `0.8` (`0.5214`) and `80` (`0.5214`) were virtually identical to Phase A (`+0.0002`); structurally, LOSO cannot evaluate a fitted `gamma` because all 4 home games are in 2024 (leaving 0 home games in training when 2024 is held out, and `h=0` test games otherwise).
- **H3 (`half_life` ∈ `{2, 4, 8, .inf}`, trials 6–9):** `half_life=2` hurt significantly (`0.5301`, `+0.0089 [+0.0038, +0.0166]`), `4` matched Phase A (`0.5212`), `8` was slightly worse (`0.5261`), and `.inf` (no decay) gave the lowest H3 loss (`0.5185`, `-0.0027 [-0.0051, +0.0009]`, `beats A = False`).
- **H4 (`norm` ∈ `{global, raw}`, trials 10–11):** `norm=global` was bit-identical to Phase A (`0.5212`, `+0.0000`) because Phase A always selected `global`; `norm=raw` gave `0.5202` (`-0.0011 [-0.0063, +0.0065]`) by rescaling effective ridge `lambda` (`31.62` vs `1.0`).
- **H5 (`M1` component subsets, trials 12–16):** Every `M1` subset underperformed `M0[Δs]`, with single components weak (`[def_idx]` `0.5867`, `[off_idx]` `0.6894`) and adding `coach_cfp` / `coach_titles` hurting (`0.5408`, `0.5396`, `0.5592`, all `+0.018` to `+0.038` worse than Phase A).
- **H6 (`M2` margin model, trials 17–21):** Fixed caps `21` (`0.5399`), `28` (`0.5388`), `35` (`0.5241`), and `[off_idx, def_idx]` (`0.5567`) all lost to Phase A, while `sigma_loo: true` (`exp020`) eliminated M2's in-sample `sigma` shrinkage (`0.5357` in Phase A CV → `0.5212`, `-0.0001 [-0.0178, +0.0265]`) to tie M0 at higher complexity.
- **H7 (`rest_bye: true`, trials 22–24) & refinements around `exp003` (trials 25–28):** Adding `rest_bye` hurt `M0` (`exp022`: `0.5168` vs `0.5148`; `exp023`: `0.5233` vs `0.5212`) and lowered `M2 + sigma_loo` to `0.5084` (`exp024`, `beats A = False`, indistinguishable from simpler models); refinements around `exp003` yielded `0.5125` with `half_life=.inf` (`exp025`, `beats A = False`), `0.5146` with `half_life=4` (`exp026`, `beats A = True`), `0.5149` with `lambda_gamma=80` (`exp027`, `beats A = True`), and `0.5113` when fixing `exp003`'s plain-LOSO winners (`exp028`, un-nested `grid_size=1`).

## Fragility and caveats
- **End-of-season SP+ leakage (`D3`, most important):** All 2014–2024 dev SP+ ratings (`44` rows) are end-of-season finals that already include playoff outcomes, so `audit` runs under the active `as_of_date_after_first_game` override. All absolute log-loss and Brier figures are optimistic, fitted slopes `beta` are likely too steep, and 2026 predictions (built from pre-bowl Dec 6 ratings) may be overconfident.
- **Home-field results built on 4 games in one season (`2024`):** Only 4 of 35 dev games have `h != 0`, all from `2024-R1`, where all 4 home teams were strong SP+ favorites (`+7.5` to `+13.0` composite) and went 4–0. `gamma0=2x` (`exp003`) sits at the grid boundary (`0.50` logit ≈ ~5 pts vs 2.5–3 pt football consensus in `D8`), barely clears 0 (`hi = -0.000104`), and owes its `excludes_zero` status partly to tiny indirect `beta` shifts on 2014–2023 upset games when 2024 is in the training fold.
- **Small `n` (`35` games, `9` season clusters) and multiple testing:** With 28 trials and `G = 9` seasons (where `D22` showed plain 90% pairs-cluster intervals under-cover), unadjusted 90% CIs produce false positives easily; a `0.006` log-loss difference is inside noise.
- **`rest_bye` collinearity and 2024 QF upsets (`D16`):** `rb` is non-zero in only 4 dev games (`2024-QF`), where all 4 bye teams lost and all 4 had lower end-of-season `composite` scores than their QF opponents (`team_scores.csv`). In `exp024`, fitting `rb` on those 4 margins flipped plain-LOSO to `margin_cap=21, half_life=2`, making predictions sharper across 2016–2023 without achieving statistical separation from `M0`.
- **Post-hoc `grid_size = 1` optimism (`exp028`) and grid boundary hits (`M1`/`M2`):** `exp028` (`0.5113`) fixed `exp003`'s plain-LOSO winners (`lambda=1, half_life=4, norm=global`), turning `nested_loso` into plain LOSO (`selection_log_loss_optimistic = 0.5113`). Meanwhile `M1` pinned `lambda=100` under `raw` and `M2` pinned `lambda=0.001` under `raw` (`experiments/proposals.md`).

## Proposals
See [proposals.md](file:///Users/wesley/Desktop/CFB%20ML%20Model/cfb-playoff-model/experiments/proposals.md) for five out-of-scope improvements (not run):
- **P1:** Pre-playoff SP+ re-scoring + extra non-playoff teams to enable `norm=season` (`D3`, `D23`).
- **P2:** Scale-aware `lambda` / `lambda_gamma` bounds and separate index vs context regularization for `raw` / `M2`.
- **P3:** Censored Tobit margin likelihood for `M2` (`docs/tdd.md` §6.3).
- **P4:** Finer `gamma0` priors and post-R1 venue adjustments after more 12-team seasons accumulate (`D8`, `D19`).
- **P5:** Harness warning/guard against post-hoc `grid_size == 1` configs bypassing nested LOSO protection.
