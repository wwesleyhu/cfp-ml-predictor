# Proposals (Phase B → Wesley)

Write ideas here that are **outside** `experiments/search_space.yaml`: new features, model
families, loss changes, or apparent bugs in locked files (AGENTS.md rules 3 and 9). Proposals are
never run. Wesley decides whether to add one. An addition counts as a search-space change, is
re-locked with `scripts/relock_search_space.py`, and is logged in
`experiments/search_space_changes.md`.

Use one section per proposal:

```
## P<n>. <short title>
- What: the change, precisely (which file or search-space key, and the values)
- Why: the evidence from ledger runs (cite run_ids), or the reasoning
- Risk: what could go wrong (leakage, overfitting to 35 games, budget)
- Cost: trials needed if approved
```

---

## P1. Pre-playoff SP+ re-scoring and eligible `norm: season` (`D3`, `D23`)
- What: Re-score historical 2014–2025 `off_idx`, `def_idx`, `composite`, and `as_of_date` in `data/raw/team_scores.csv` (and holdout) from pre-bowl / championship-week SP+ snapshots (`docs/leakage_protocol.md`), add non-playoff top teams (`in_playoff=False`) so each season meets `normalization.season_min_pool: 12`, and disable `config.yaml → audit.overrides.as_of_date_after_first_game`.
- Why: All 44 dev team rows currently fail hard check 1 (`as_of_date_after_first_game` active), inflating absolute metrics, and every Phase B run (`phase_a_baseline` through `exp028`) dropped `norm: season` (`grid_notes`) due to `< 12` scored teams per season.
- Risk: Extra non-playoff teams must also use strictly pre-bowl ratings to avoid reintroducing D3 leakage; re-scoring changes dev data hash and invalidates direct numeric comparisons to prior Phase A/B runs unless re-evaluated.
- Cost: 2–3 trials after data rebuild (`M0` with `norm=season`, `M0` full grid, `M2 + sigma_loo`).

## P2. Scale-aware regularization bounds for `raw` features and `M2` (`search_space.yaml`)
- What: In `experiments/search_space.yaml`, allow link-specific `lambda` and `lambda_gamma` ranges (e.g., `M2` `lambda_gamma` down to `1e-3`, `M1`/`M2` `lambda` above `1e2` or standardized ridge penalties before `raw` scaling, and separate regularization for index vs coaching count features in `M1`).
- Why: Under `norm: raw`, `M1` runs (`exp014-m1-off-def-cfp`, `exp015-m1-off-def-titles`, and Phase A `M1[off_idx,def_idx]`) pinned the upper boundary `lambda = 100.0` while compressing `coach_cfp`/`coach_titles` counts relative to SP+ differences (SD ~ 7–14). Conversely, `M2` runs (`exp017`–`exp021`, `exp024`) pinned the lower boundary `lambda = 0.001` under `raw` because `MarginModel` scales penalties by `2 * sigma^2`, and `M2`'s default `lambda_gamma = 0.08` sits near the lower search bound `1e-2`.
- Risk: Expanding the `lambda` / `lambda_gamma` grid increases inner-CV selection variance and multiple-testing overfitting on 35 dev games.
- Cost: 4–6 trials if approved (`M1` standardized-ridge variants and `M2` wider `lambda` / `lambda_gamma` sweep).

## P3. Censored (Tobit) Gaussian likelihood for `M2` capped margins (`docs/tdd.md` §6.3)
- What: Add a censored Tobit option (`likelihood: tobit` or `M2_tobit`) to `src/cfbm/models.py` and `experiments/search_space.yaml → models` so games clipped at `±margin_cap` contribute tail Gaussian probability rather than point residuals at `±C`.
- Why: In H6 (`exp017`–`exp020`) and H7 (`exp024`), `M2` log loss shifted sharply with `margin_cap` (`0.5399` at 21, `0.5388` at 28, `0.5241` at 35) and `sigma_loo` (`0.5357` in Phase A CV vs `0.5212` in `exp020`), and `exp024` (`0.5084`) flipped plain-LOSO to `cap = 21`, where blowouts (`2014-SF-2`, `2019-SF-1`, `2022-F-1`, `2024-R1-2`) pile up at the clip boundary and distort residual `sigma`.
- Risk: Requires non-closed-form optimization and careful small-sample variance estimation on 35 games; adds model-family multiplicity.
- Cost: 3–4 trials (`M2_tobit` at `margin_cap` ∈ `{21, 28, 35}` / searched).

## P4. Continuous/finer `gamma0` values and post-R1 venue adjustments (`D8`, `D19`)
- What: Refine `experiments/search_space.yaml → hparams.gamma0` (e.g., `[0.5x, 1x, 1.25x, 1.5x, 2x]`) and optionally model close-to-campus bowl tilts (`D19`), once more 12-team seasons are available.
- Why: `gamma0 = 2x` (`exp003-m0-gamma0-2x`, `0.5148`) sits at the upper boundary of `{0, 0.5x, 1x, 2x}` and implies ~5+ points of home-field advantage vs the 2.5–3 pt football consensus (`D8`), driven by 4 dev home games in 2024 (`2024-R1`). Meanwhile `lambda_gamma` (`exp004`, `exp005`) cannot be evaluated by dev LOSO because holding out 2024 leaves zero home games in training.
- Risk: Finer `gamma0` tuning on 4 dev home games would severely overfit 2024 R1. Should only be revisited after future seasons add more home-field samples.
- Cost: 2–3 trials (deferred until additional 12-team seasons enter dev).

## P5. Flag post-hoc `grid_size == 1` configs in `src/cfbm/experiment.py`
- What: Emit a prominent warning in `experiments/runs/<run_id>/report.md` and `cfbm ledger` when `grid_size == 1` (all tunable hyperparameters fixed to scalars), noting that outer-LOSO loss then coincides with plain-LOSO rather than nested-LOSO selection.
- Why: In `exp028-m0-gamma0-2x-fixed`, fixing `lambda=1.0`, `half_life=4`, and `norm=global` to `exp003-m0-gamma0-2x`'s plain-LOSO winners (`grid_size = 1`) reproduced `exp003`'s optimistic selection criterion (`0.5113`) while reporting `Δ vs Phase A = -0.0099 [-0.0169, -0.0032]`.
- Risk: None to modeling; prevents future experimenters from mistaking a `grid_size = 1` post-hoc replay for a properly nested CV improvement.
- Cost: 0 trials (harness diagnostic only).
