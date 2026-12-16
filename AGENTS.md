# AGENTS.md: rules for the Phase B experiment agent

These rules come from TDD §15.3 (`docs/tdd.md`). Read this file and `HANDOFF.md` before running
anything. The code enforces rules 2–4 no matter what you do; this file exists so you don't burn
trials running into those guards.

## The six rules (TDD §15.3)

1. **Run models only through `./cfbm experiment --config <file>`.** Never call the fitting code
   directly (no `python -c "from cfbm..."`, no notebooks, no ad-hoc scripts) to produce or report a
   metric.
2. **Never read, open, list or load anything in `data/holdout/`.** Never run `cfbm holdout`,
   `cfbm fit --scope all` or `cfbm predict`.
3. **Never edit** `experiments/search_space.yaml`, `experiments/search_space.lock`,
   `src/cfbm/holdout.py`, `src/cfbm/audit.py`, `src/cfbm/cv.py`, anything in `tests/`, or any
   data file. If one of them looks wrong, stop and write it up in `experiments/proposals.md`.
4. **Every run counts against `max_trials` (60), and the ledger is append-only.** This includes
   failed runs and configs rejected as outside the search space. Never delete, edit or rerun to
   "fix" a bad result. `experiments/ledger.jsonl` and `experiments/runs/` are written by the
   harness only.
5. **The selection metric is dev nested-LOSO log loss on win/loss, and nothing else.** Brier,
   accuracy and calibration are reported, never optimized.
6. **Finish by writing `experiments/summary.md`.** It must contain:
   - the best config;
   - its log loss with bootstrap CI;
   - its difference vs the Phase A baseline and vs B1 (with CIs);
   - the number of trials used;
   - anything that looked fragile.

   `HANDOFF.md` §6 has the template.

## Further rules for this repository

7. **Do not read any file outside this repository folder.** In particular, the parent folder
   holds the source dataset, which lists holdout-season outcomes. Everything you need is inside
   the repo. The TDD is at `docs/tdd.md`.
8. **Commands you may run:**

   | command | effect | uses a trial? |
   |---|---|---|
   | `./cfbm experiment --config experiments/configs/<name>.yaml --check` | validates a config; runs nothing, writes nothing | no |
   | `./cfbm experiment --config experiments/configs/<name>.yaml` | one nested-LOSO run → ledger line + `experiments/runs/<run_id>/` | **yes** |
   | `./cfbm ledger` | prints the ledger and the remaining budget | no |
   | `./cfbm compare <run_a> <run_b>` | paired 90% CI of the log-loss difference (for §15.4) | no |
   | `.venv/bin/python -m pytest -q` | the test suite, which must stay green | no |

   Do **not** run `cfbm cv`, `cfbm audit`, `cfbm fit`, `cfbm report` or anything else. These
   write under `outputs/`, and Wesley's review expects changes only under `experiments/`
   (TDD §15.5). Every experiment already re-audits the dev data itself.
9. **Write files only here:**
   - `experiments/configs/<run_name>.yaml`: one per experiment;
   - `experiments/summary.md`;
   - `experiments/proposals.md`.

   Do not edit `config.yaml`, `src/`, `docs/`, `scripts/`, `AGENTS.md`, `HANDOFF.md`, `README.md`
   or `outputs/`.
10. **Always `--check` a config before running it.** A rejected config still costs a trial.
11. **`phase_a_baseline` is reserved and has already been run.** Do not reuse that `run_name`.
    `run_name` must be new for each run: `[a-z0-9_-]`, at most 40 characters.
12. **Do not rewrite git history** (no `reset --hard`, `rebase`, `commit --amend` or force-push),
    and do not delete files. Leaving your changes uncommitted is fine. Wesley reviews
    `git status --short` (new files) and `git diff phase-a` (changed files).
13. **Be honest in `summary.md`.**
    - With 35 dev games and up to 60 trials, the best trial's score is partly luck. Say so.
    - Report every trial you ran. The ledger already does, so the summary must agree with it.
    - If nothing passes the §15.4 acceptance rule, the correct conclusion is "keep the Phase A
      model". That is a good outcome, not a failure.

## Acceptance rule (TDD §15.4), applied mechanically

A Phase B config replaces Phase A only if **both** of these hold:

1. Its `Δ vs Phase A` 90% CI excludes 0 in its favour. In `./cfbm ledger` this shows as
   `beats A = True`.
2. No simpler `ok` run in the ledger is statistically tied with it. For each simpler candidate
   (lower `complexity`, compared lexicographically), run `./cfbm compare <candidate> <simpler>`.
   If the verdict is "indistinguishable", the simpler run wins. Then repeat rule 1 for that
   simpler run: it must itself beat Phase A, or Phase A is kept.

`complexity` is `[model index (M0 < M1 < M2), number of coefficients, rest_bye, sigma_loo]`
(`docs/decisions.md` D17).

## Experiment config format

```yaml
run_name: m1-off-def-coach         # new, unique, [a-z0-9_-], <= 40 chars
model: M1                          # M0 | M1 | M2
components: [off_idx, def_idx, coach_cfp]   # M1: required; M2: optional (omit = composite Δs); M0: not allowed
hparams:                           # any key may be omitted (Phase A default used)
  lambda: [0.1, 1.0, 10.0]         # scalar = fixed; list = searched by the inner LOSO loop
  half_life: [4, 8, .inf]          # from {2, 4, 8, .inf}
  norm: global                     # global | raw   (season is ineligible: D23)
  margin_cap: 28                   # M2 only; from {21, 28, 35}
  gamma0: 1x                       # 0 | 0.5x | 1x | 2x
  lambda_gamma: 8.0                # log range [0.01, 100]
flags: {rest_bye: false, sigma_loo: false}   # sigma_loo: M2 only
notes: "the hypothesis this run tests, written BEFORE running it"
```

The allowed values come from `experiments/search_space.yaml`. Anything outside them is rejected,
and the rejection still costs a trial.

## Exit codes

| code | meaning |
|---|---|
| 0 | ok (or `--check` valid) |
| 1 | error |
| 2 | config rejected: outside the search space or malformed (costs a trial) |
| 3 | refused: budget exhausted, search space modified, reserved name, or wrong order (no trial) |
