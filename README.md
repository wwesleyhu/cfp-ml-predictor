# cfb-playoff-model

This model gives win probabilities for College Football Playoff games and bracket advancement
odds, built from Wesley's offense/defense team index (SP+-based, 2014–2026). The design is
`docs/tdd.md` (TDD Draft v2).

**Status:** all four phases are complete (tags `phase-a` to `phase-d`). Phase B ran 28
experiments and kept the Phase A model. The holdout has been scored once. `HANDOFF.md` and
`AGENTS.md` record how the experiment phase was run.

## Setup

```bash
scripts/setup_env.sh                 # needs `uv`; creates .venv (Python 3.13) from requirements.lock
./cfbm --help                        # always use ./cfbm (repo launcher; see docs/decisions.md D24)
.venv/bin/python -m pytest -q        # full suite, ~50 s
```

## Commands (TDD §10.3)

| command | phase | writes |
|---|---|---|
| `./cfbm audit [--scope dev\|all]` | A, C | `outputs/audit_report.md`, `audit.json` (blocking: exit 1 on FAIL) |
| `./cfbm cv` | A | `outputs/cv_report.md`, `cv_results.json`, `oof_predictions.csv`, `reliability.png` |
| `./cfbm experiment --config F [--check]` | B | `experiments/runs/<id>/`, one line in `experiments/ledger.jsonl` |
| `./cfbm ledger` · `./cfbm compare A B` | B | nothing (read-only) |
| `./cfbm fit --scope dev` | C | `outputs/model_dev.json` |
| `./cfbm holdout` | C | **one shot**: `outputs/holdout_report.md`, `holdout_ledger.jsonl` |
| `./cfbm fit --scope all` | D | `outputs/model.json` (refuses until the holdout is scored) |
| `./cfbm predict [--mc-check]` | D | `outputs/game_probs.csv`, `team_advancement.csv`, `prediction_report.md`, … |
| `./cfbm report` | any | `outputs/model_card.md` |

Exit codes: 0 ok · 1 error or audit FAIL · 2 experiment config rejected · 3 refused (wrong order,
holdout locked, budget exhausted, search space modified).

## Results

Nested leave-one-season-out over 9 dev seasons (35 games):

- **M0** (logistic on Δcomposite) is chosen, with log loss **0.521** against 0.741 for the seed
  baseline (Δ −0.220, 90% CI [−0.352, −0.022]).
- Calibration is inside the consistency bands in 5/5 bins.

Holdout (2015 and 2025, 14 games, scored once): log loss **0.588** against 0.677 for the seed
baseline (Δ −0.089, 90% CI [−0.275, +0.122], so the edge is not established).

2026 prediction: Georgia to win the title, 0.67 [0.49, 0.87]. See
`outputs/prediction_report.md`.

Read every historical number as **optimistic**: the 2014–2025 ratings are end-of-season SP+
(see `docs/leakage_protocol.md`). Details: `outputs/cv_report.md`, `outputs/model_card.md`.

## Layout

```
config.yaml                 seeds, seasons, paths, audit overrides, CV grid (locked for Phase B)
data/raw/                   dev seasons + 2026 field, registry, 2026 bracket
data/holdout/               2015, 2020, 2025 (read only by src/cfbm/holdout.py)
src/cfbm/                   io, audit, features, models, baselines, cv, bootstrap, bracket,
                            pipeline, experiment, holdout, report, cli
experiments/                search space (locked), ledger, runs, configs, proposals
outputs/                    reports and predictions
docs/                       tdd.md, decisions.md, data_dictionary.md, leakage_protocol.md
scripts/                    build_data_from_md.py (one-time data build), setup_env.sh,
                            relock_search_space.py (Wesley only)
tests/                      §11 test plan + holdout isolation + CLI flow on synthetic data
```
