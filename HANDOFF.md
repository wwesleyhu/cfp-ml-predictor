# HANDOFF: Phase A → Phase B (Google Antigravity)

**From:** Claude Code (Phase A, 2026-12-15) · **To:** the Antigravity experiment agent (Phase B),
then Wesley (Phases C and D) · **Kickoff deadline:** the first CFP game is **Thursday
2026-12-18** (Indiana at BYU).

> **Read `AGENTS.md` first.** It holds the rules; this file holds the context. If they ever
> disagree, AGENTS.md wins.

---

## 1. Where things stand

| Phase | Owner | Status |
|---|---|---|
| A: pipeline + initial model (milestones 1–4) | Claude Code | **done**, git tag `phase-a` |
| B: hyperparameter experiments (milestone 5) | **you** | ready to start; 0/60 trials used |
| C: freeze spec → `fit --scope dev` → `holdout` (once) | Wesley | not started; holdout **unscored** |
| D: `fit --scope all` → `predict` | Wesley | not started; must finish before 2026-12-18 kickoff |

- The test suite is green (`.venv/bin/python -m pytest -q`: 118 passed). Keep it green.
- `./cfbm experiment` on the Phase A config reproduces `./cfbm cv` exactly: log loss
  0.521226872412 in both, with identical CIs.

**Time box.** Each experiment takes about 2–10 seconds, so compute is not the constraint; Wesley's
review time is. Aim to have `experiments/summary.md` written by the **end of 2026-12-16**. TDD §13
allows Phase B to be cut: if it is not signed off in time, the Phase A model goes straight to
Phase C. That is a fine outcome.

---

## 2. Setup and smoke test (2 minutes)

```bash
cd cfb-playoff-model                       # the repo root; never read outside it (AGENTS.md rule 7)
ls .venv/bin/python || scripts/setup_env.sh   # the venv normally exists already; the script needs `uv`
./cfbm ledger                              # expect: "Trials used: 0/60" and one phase_a_baseline row
.venv/bin/python -m pytest -q              # expect: all pass (~50 s; the recovery tests are the slow part)
```

- Always use `./cfbm`, not a bare `cfbm`. The launcher re-execs under `.venv/bin/python` and puts
  `src/` on the path.
- On macOS with Python 3.13, the editable install's `.pth` file is skipped when it carries the
  `hidden` flag, which uv sets (D24). If `ModuleNotFoundError: cfbm` appears anyway, run
  `scripts/setup_env.sh`.

---

## 3. What the model is (short version; details in `docs/tdd.md` §5–7)

- **One row per CFP game, as a pair (team_1 = better seed, team_2).** Features are within-season
  differences team_1 − team_2. Latent gap μ = βᵀΔx + γ·h, with **no intercept**, so
  P(A beats B) + P(B beats A) = 1 exactly. h = 1 if team_1 is at home (first round only).
- **M0:** logistic on Δcomposite. **M1:** logistic on a chosen subset of components. **M2:**
  Gaussian model of the capped point margin, with P = Φ(μ/σ).
- **Regularization:** ridge λ on β. γ gets a Gaussian prior centred on γ₀ (0.25 logit / 2.5
  points) with strength λ_γ. Time-decay weights use half-life H in seasons.
- **Evaluation:** nested leave-one-season-out over the 9 dev seasons (35 games). The outer loss is
  the selection metric. CIs come from a season-block bootstrap.

## 4. Phase A result (the bar you are measured against)

From `outputs/cv_report.md` (run `cv-023b93126f1b`, data hash `54a5f56c09a03b34`):

| model | outer-LOSO log loss | Brier | Δ vs B1 seed [90% CI] |
|---|---|---|---|
| **M0 [Δcomposite]** (chosen) | **0.5212** | 0.1737 | −0.2197 [−0.3522, −0.0220] |
| M1 [off_idx, def_idx] | 0.5406 | 0.1806 | −0.2003 [−0.3326, −0.0011] |
| M2 [Δcomposite] | 0.5357 | 0.1789 | −0.2052 [−0.3551, +0.0179] |
| B0 coin flip | 0.6931 | 0.2500 | |
| B1 seed | 0.7409 | 0.2718 | |

- Frozen Phase A hyperparameters: λ = 1, H = 8, norm = global, γ₀ = 1×, λ_γ = 8. The inner folds
  mostly chose λ = 1, H = 4, global.
- **Success criteria:**
  - S1 PASS (the model beats seeds).
  - S2 PASS: 5/5 reliability bins inside the consistency bands; calibration slope 1.03
    [0.49, 1.79].
  - S3 not evaluable (no market lines).
- **γ₀ sensitivity (nested LOSO):** 0× 0.5291 · 1× 0.5212 · 2× 0.5148. Only 4 dev games have a
  home team, so treat this as noise-level until proven otherwise.
- The baseline run lives in `experiments/runs/phase_a_baseline/`. Every experiment is compared
  against its out-of-fold predictions.

## 5. Data caveats you must keep in mind

1. **Leakage (most important).** Every 2014–2025 rating is an *end-of-season* SP+ that already
   includes the playoff games. The audit flags this, and the visible override `config.yaml →
   audit.overrides` accepts it (D3). All absolute numbers are **optimistic**. Comparisons
   between configs are more trustworthy, but not immune.
2. **n = 35 dev games, 9 seasons.** A difference of 0.01 in log loss is far inside the noise. CIs
   are wide, and the season-block bootstrap with ~9 clusters is itself a little optimistic (D22).
3. **Home field:** 4 dev games, all from 2024. γ is mostly its prior.
4. **`norm: season` is ineligible.** Fewer than 12 scored teams per season, so the harness drops
   it and notes why (D23). Use `global` or `raw`.
5. **rest_bye** is non-zero in only 4 dev games (2024 quarterfinals) (D16).
6. **No market lines**, so B2 and S3 cannot be evaluated (O3).
7. `coach_cfp` and `coach_titles` are weak on their own: single-feature AUC 0.60 and 0.51
   (composite 0.84, def 0.78, off 0.65).

---

## 6. Your task (Phase B)

### Workflow for every trial
1. Write down the hypothesis *before* running. Put it in the config's `notes:`.
2. Save the config to `experiments/configs/<run_name>.yaml`. The format is in AGENTS.md.
3. Run `./cfbm experiment --config experiments/configs/<run_name>.yaml --check`. This is free;
   fix the config until it is `valid`.
4. Run `./cfbm experiment --config experiments/configs/<run_name>.yaml`. This uses one trial.
5. Read `experiments/runs/<run_id>/report.md` and `./cfbm ledger`.

### A suggested plan (pre-register it; you don't have to use the whole budget)
Spending fewer trials is better: each extra trial makes the best score more of a lucky draw.
About 20–30 trials is plenty.

| # | hypothesis | configs | trials |
|---|---|---|---|
| H1 | The home-field prior mean matters | M0 with `gamma0` ∈ {0, 0.5x, 2x} (everything else default) | 3 |
| H2 | The prior strength matters | M0 with `lambda_gamma` ∈ {0.8, 80} | 2 |
| H3 | Recency weighting matters | M0 with `half_life` fixed at each of {2, 4, 8, .inf} | 4 |
| H4 | Global vs raw scaling | M0 with `norm` fixed at each of {global, raw} | 2 |
| H5 | Components add signal beyond the composite | M1 with [def_idx], [off_idx], [off_idx, def_idx, coach_cfp], [off_idx, def_idx, coach_titles], [off_idx, def_idx, coach_cfp, coach_titles] | 5 |
| H6 | The margin model helps | M2 with `margin_cap` fixed at each of {21, 28, 35}; M2 + `sigma_loo: true`; M2 with components [off_idx, def_idx] | 5 |
| H7 | Rest/bye helps | the best M0 and the best M2 so far with `rest_bye: true` | 2 |

After that, spend at most about 10 refinement trials, and only around a config whose `beats A` is
True.

### Deciding (TDD §15.4)
Apply the rule exactly as AGENTS.md states it. Use `./cfbm compare <run_a> <run_b>`, which is
read-only and costs no trial, for every "is the simpler one within the CI?" question. With this
n, the most likely correct outcome is **keep the Phase A model**.

### Deliverable: `experiments/summary.md`
Use this template:

```markdown
# Phase B summary

## Recommendation
Keep Phase A | Replace with <run_id>, with a one-paragraph reason that cites the §15.4 checks
(ledger `beats A`, plus the `cfbm compare` outputs against every simpler candidate).

## Best config
<run_id>: <label>, final hyperparameters, config file path.
- dev log loss X.XXXX (Brier Y.YYYY)
- Δ vs Phase A: +/-0.XXXX [lo, hi] (90% season-block CI)
- Δ vs B1: −0.XXXX [lo, hi]

## Trials
N of 60 used (ok / failed / rejected). Paste `./cfbm ledger`. For each hypothesis H1–H7, one
line: what was tried and what happened.

## Fragility and caveats
For example: results that hinge on one season, hyperparameters at the edge of the grid, CIs that
barely exclude 0, home-field results built on 4 games, the D3 leakage caveat.

## Proposals
Pointers to experiments/proposals.md entries, if any.
```

Ideas outside the search space go in `experiments/proposals.md` and are **not run**.

---

## 7. Locked: do not touch

- **Search space and data:** `experiments/search_space.yaml` and `.lock` (sha256 `3456bfd7…`,
  pinned in tests); `data/**`.
- **Code, config and docs:** `src/**`, `tests/**`, `config.yaml`, `docs/**`, `scripts/**`,
  `AGENTS.md`, this file, `README.md`.
- **Outputs and harness files:** `outputs/**`; `experiments/runs/**` and
  `experiments/ledger.jsonl` (harness-written only).
- **Outside the repo:** anything in the parent folder. It holds the source dataset, which shows
  holdout outcomes.

At the end, `git status --short` (new files) and `git diff phase-a --stat` (changed files) must
show changes **only under `experiments/`** (TDD §15.5).

---

## 8. For Wesley: Phases C and D (the agent must not run any of this)

### Review Phase B (TDD §15.5)
```bash
git status --short               # new files: only experiments/ may appear
git diff phase-a --stat          # changed files: only experiments/ may change
cat experiments/summary.md
./cfbm ledger
```
- **If you accept a Phase B run:** set `paths.frozen_spec` in `config.yaml` to
  `experiments/runs/<run_id>/spec.json`, then commit.
- **Otherwise:** leave it. It already points at `experiments/runs/phase_a_baseline/spec.json`.

### Phase C: score the holdout exactly once
```bash
./cfbm audit                     # all 12 seasons; expect PASS_WITH_OVERRIDES (the D3 override)
./cfbm fit --scope dev           # -> outputs/model_dev.json
./cfbm holdout                   # ONE SHOT -> outputs/holdout_report.md, outputs/holdout_ledger.jsonl
```
- Only 14 holdout games are scoreable (2020 is unscored, D4). Expect a wide CI.
- If the holdout log loss is worse than B1, the model ships anyway with a warning (TDD §7.5).
  **Do not re-tune.** A second `holdout` run needs `--i-know-this-burns-the-holdout` and is
  reported forever.

### Phase D: 2026 predictions (before Thursday 2026-12-18)
```bash
./cfbm fit --scope all           # refits the SAME frozen spec on all 11 seasons with games -> outputs/model.json
./cfbm predict --mc-check        # -> outputs/game_probs.csv, team_advancement.csv, prediction_report.md, ...
./cfbm report                    # -> outputs/model_card.md (now including the holdout result)
git add -A && git commit -m "Phase C/D: holdout scored, 2026 predictions"
```
- On synthetic data with production settings (B = 1000 bootstrap replicates, N = 100k Monte
  Carlo), the whole C+D sequence took about 6 seconds.
- Check before you run:
  - `data/raw/brackets/2026.yaml` (verified 2026-12-15, D6);
  - the 2026 ratings in `data/raw/team_scores.csv` (SP+ as of 2026-12-06).
- Read the outputs with these caveats:
  - The 2026 probabilities are probably **overconfident**, because the training ratings were
    end-of-season (D3).
  - The 5–95% bands are probably narrower than nominal (D22).
  - Georgia's Peach Bowl in Atlanta is treated as neutral (D19).
  - `gamma_sensitivity.csv` shows how much the first-round home edge matters.

---

## 9. Map of the repo

| path | what |
|---|---|
| `AGENTS.md` | rules (read first) |
| `docs/tdd.md` | the design doc (TDD Draft v2) |
| `docs/decisions.md` | every Phase A judgment call, with sources (D1–D24) |
| `docs/data_dictionary.md` | file formats and the index definition |
| `docs/leakage_protocol.md` | the audit, the known leak, and how to remove it |
| `outputs/cv_report.md`, `outputs/model_card.md`, `outputs/audit_report.md` | Phase A reports |
| `experiments/search_space.yaml` | the pre-registered search space (locked) |
| `experiments/runs/phase_a_baseline/` | the baseline run |
| `experiments/configs/` | your configs go here |
| `src/cfbm/experiment.py` | harness, ledger, `compare_runs` (read only; don't edit) |
| `tests/` | 118 tests incl. holdout isolation, ledger, recovery, reproducibility |
