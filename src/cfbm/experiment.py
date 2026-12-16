"""Config-driven experiment harness + append-only ledger (TDD §15).

`cfbm experiment --config X` runs ONE nested-LOSO evaluation on the dev seasons and appends
EXACTLY ONE line to experiments/ledger.jsonl, whatever happens:

    status      counts toward budget   meaning
    ok          yes                    ran; metrics recorded
    failed      yes                    valid config, error while running
    rejected    yes                    config outside search_space.yaml (or malformed)
    refused     no                     budget exhausted, search space modified, or reserved name reused

Rejected configs count because TDD §15.2 says the budget "counts every run, including failed
ones". Use `--check` to validate a config WITHOUT running or touching the ledger.

The Phase A baseline (run_name: phase_a_baseline) is reserved, may run once, and does not count
toward the Phase B budget.

Experiment config format (all hparams optional; omitted ones take the Phase A defaults):

    run_name: m2-sigma-loo            # [a-z0-9_-], <= 40 chars
    model: M2                         # M0 | M1 | M2
    components: [off_idx, def_idx]    # M1 required, M2 optional (omit = composite Δs), M0 not allowed
    hparams:                          # scalar = fixed; list = searched by the inner LOSO loop
      lambda: [0.01, 0.1, 1.0]
      half_life: [4, .inf]
      norm: global
      margin_cap: 28                  # M2 only
      gamma0: 1x                      # 0 | 0.5x | 1x | 2x
      lambda_gamma: 0.08
    flags: {rest_bye: false, sigma_loo: true}   # sigma_loo: M2 only
    notes: "hypothesis being tested"
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import Config, ConfigError, parse_gamma0_mult
from .cv import (default_spec_and_grid, eligible_norms, expand_grid, make_context, nested_loso,
                 rng_seed, select_hparams)
from .features import make_gameset
from .io import DataBundle
from .metrics import diff_ci, log_loss_vec, summarize
from .models import ModelSpec
from .provenance import canonical_json, provenance_block, sha256_bytes, to_jsonable, write_json

RESERVED = "phase_a_baseline"
COUNTED = {"ok", "failed", "rejected"}
ALLOWED_TOP = {"run_name", "model", "components", "hparams", "flags", "notes"}
NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")


class ExperimentRejected(ValueError):
    """Config outside the pre-registered search space (counts toward the budget)."""


class ExperimentRefused(RuntimeError):
    """Run not allowed at all (does not count toward the budget)."""


# --------------------------------------------------------------------------------------
# Search space
# --------------------------------------------------------------------------------------
def search_space_paths(cfg: Config) -> tuple[Path, Path]:
    d = cfg.experiments_dir
    return d / "search_space.yaml", d / "search_space.lock"


def load_search_space(cfg: Config) -> tuple[dict, str]:
    """Load the search space and verify it against its lock (sha256 of the file bytes)."""
    path, lock = search_space_paths(cfg)
    if not path.exists() or not lock.exists():
        raise ExperimentRefused("experiments/search_space.yaml or its .lock is missing")
    digest = sha256_bytes(path.read_bytes())
    locked = yaml.safe_load(lock.read_text()).get("sha256")
    if digest != locked:
        raise ExperimentRefused(
            "search_space.yaml does not match search_space.lock: the pre-registered search space "
            "was modified. Only Wesley may change it (AGENTS.md rule 3; scripts/relock_search_space.py).")
    return yaml.safe_load(path.read_text()), digest


def _num(x) -> float:
    if isinstance(x, str) and x.strip().lower() in {"inf", ".inf", "infinity"}:
        return math.inf
    return float(x)


def _check_value(name: str, value, spec: dict) -> None:
    vals = value if isinstance(value, list) else [value]
    if not vals:
        raise ExperimentRejected(f"hparams.{name}: empty list")
    t = spec["type"]
    for v in vals:
        if t == "log":
            try:
                x = _num(v)
            except (TypeError, ValueError):
                raise ExperimentRejected(f"hparams.{name}: {v!r} is not a number") from None
            lo, hi = float(spec["low"]), float(spec["high"])
            if not (lo * (1 - 1e-9) <= x <= hi * (1 + 1e-9)):
                raise ExperimentRejected(f"hparams.{name}={v} outside [{lo:g}, {hi:g}]")
        elif t == "choice":
            allowed = spec["values"]
            if name == "gamma0":
                ok = parse_gamma0_mult(v) in {parse_gamma0_mult(a) for a in allowed}
            elif name == "norm":
                ok = str(v) in {str(a) for a in allowed}
            else:
                try:
                    ok = _num(v) in {_num(a) for a in allowed}
                except (TypeError, ValueError):
                    ok = False
            if not ok:
                raise ExperimentRejected(f"hparams.{name}={v!r} not in {allowed}")
        else:
            raise ExperimentRejected(f"unsupported search-space type {t!r} for {name}")


def validate_config(exp: dict, space: dict) -> None:
    if not isinstance(exp, dict):
        raise ExperimentRejected("experiment config must be a mapping")
    extra = set(exp) - ALLOWED_TOP
    if extra:
        raise ExperimentRejected(f"unknown top-level keys {sorted(extra)} (out of scope: write a proposal)")
    model = exp.get("model")
    if model not in space["models"]:
        raise ExperimentRejected(f"model {model!r} not in search space {space['models']}")
    name = exp.get("run_name")
    if name is not None and not NAME_RE.match(str(name)):
        raise ExperimentRejected("run_name must match [a-z0-9_-]{1,40}")
    hspace = space["hparams"]
    for k, v in (exp.get("hparams") or {}).items():
        if k == "components" or k not in hspace:
            raise ExperimentRejected(f"hparams.{k} is not a pre-registered hyperparameter")
        models = hspace[k].get("models")
        if models and model not in models:
            raise ExperimentRejected(f"hparams.{k} applies only to {models}")
        _check_value(k, v, hspace[k])
    comps = exp.get("components")
    cspace = hspace["components"]
    if comps is not None:
        if model not in cspace.get("models", []):
            raise ExperimentRejected(f"components apply only to {cspace.get('models')}")
        if not isinstance(comps, list) or not comps:
            raise ExperimentRejected("components must be a non-empty list")
        if len(set(comps)) != len(comps):
            raise ExperimentRejected("duplicate components")
        bad = [c for c in comps if c not in cspace["of"]]
        if bad:
            raise ExperimentRejected(f"components {bad} not in {cspace['of']}")
        if len(comps) > int(cspace["max_size"]):
            raise ExperimentRejected(f"at most {cspace['max_size']} components")
    elif model == "M1":
        raise ExperimentRejected("M1 needs `components`")
    for k, v in (exp.get("flags") or {}).items():
        allowed = space.get("flags", {}).get(k)
        if allowed is None:
            raise ExperimentRejected(f"flag {k!r} is not pre-registered")
        if v not in allowed:
            raise ExperimentRejected(f"flag {k}={v!r} not in {allowed}")
    if (exp.get("flags") or {}).get("sigma_loo") and model != "M2":
        raise ExperimentRejected("sigma_loo applies to M2 only")


def resolve(exp: dict, cfg: Config) -> tuple[ModelSpec, dict]:
    """Fill omitted hyperparameters with the Phase A defaults; return (spec, grid)."""
    model = exp["model"]
    spec0, grid = default_spec_and_grid(cfg, model)
    hp = exp.get("hparams") or {}
    key_map = {"lambda": "lambda", "half_life": "half_life", "norm": "norm",
               "margin_cap": "margin_cap", "gamma0": "gamma0", "lambda_gamma": "lambda_gamma"}
    for k, gk in key_map.items():
        if k in hp:
            vals = hp[k] if isinstance(hp[k], list) else [hp[k]]
            grid[gk] = [str(v) for v in vals] if k in ("norm", "gamma0") else [_num(v) for v in vals]
    flags = exp.get("flags") or {}
    comps = exp.get("components")
    if comps is None and model != "M2":
        comps = list(spec0.components) if spec0.components else None
    spec = ModelSpec(model, tuple(comps) if comps else None,
                     bool(flags.get("rest_bye", spec0.rest_bye)),
                     bool(flags.get("sigma_loo", False)) if model == "M2" else False)
    return spec, grid


def complexity_key(spec: ModelSpec, order: list[str]) -> list[int]:
    """Lexicographic complexity for the §15.4 'simpler config' rule."""
    return [order.index(spec.model), len(spec.coef_names), int(spec.rest_bye), int(spec.sigma_loo)]


# --------------------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------------------
def ledger_path(cfg: Config) -> Path:
    return cfg.experiments_dir / "ledger.jsonl"


def read_ledger(cfg: Config) -> list[dict]:
    p = ledger_path(cfg)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def append_ledger(cfg: Config, entry: dict) -> None:
    p = ledger_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps(to_jsonable(entry), sort_keys=True) + "\n")


def trials_used(entries: list[dict]) -> int:
    return sum(1 for e in entries if e.get("status") in COUNTED and e.get("run_name") != RESERVED)


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------
@dataclass
class ExperimentOutcome:
    status: str
    run_id: str | None
    entry: dict
    message: str = ""


def _phase_a_oof(cfg: Config) -> pd.DataFrame | None:
    p = cfg.experiments_dir / "runs" / RESERVED / "oof.csv"
    return pd.read_csv(p) if p.exists() else None


def evaluate(cfg: Config, bundle: DataBundle, spec: ModelSpec, grid: dict) -> dict:
    """Nested LOSO for one experiment + final hyperparameters + comparisons."""
    gs = make_gameset(bundle.scores, bundle.games, bundle.lines)
    ctx = make_context(cfg, gs, bundle.scores)
    seasons = cfg.dev_seasons
    norms, notes = eligible_norms(grid["norm"], ctx.scores, seasons, ctx.min_pool)
    hps = expand_grid(spec, grid, norms)
    res = nested_loso(ctx, spec, hps, seasons, notes)
    final, sel = select_hparams(ctx, spec, hps, seasons)
    idx = res.idx
    y, game_seasons = gs.y[idx], gs.season[idx]
    loss = res.losses(gs)
    from .cv import baseline_oof
    base = baseline_oof(ctx, seasons)
    level, B = float(cfg.cv["ci_level"]), int(cfg.cv["ci_bootstrap_B"])
    # Same RNG streams as `cfbm cv` (pipeline._vs): identical CIs for an identical model.
    vs_b1 = diff_ci(loss, log_loss_vec(base["B1"], y), game_seasons, B, rng_seed(cfg.seed, "vs", "B1"), level)
    vs_b0 = diff_ci(loss, log_loss_vec(base["B0"], y), game_seasons, B, rng_seed(cfg.seed, "vs", "B0"), level)
    oof = pd.DataFrame({"game_id": gs.games.game_id.values[idx], "season": game_seasons,
                        "y_team_1_won": y, "p": res.p, "log_loss": loss})
    vs_a = None
    pa = _phase_a_oof(cfg)
    if pa is not None:
        merged = oof.merge(pa[["game_id", "log_loss"]], on="game_id", suffixes=("", "_a"))
        if len(merged) == len(oof):
            vs_a = diff_ci(merged.log_loss.values, merged.log_loss_a.values, merged.season.values, B,
                           rng_seed(cfg.seed, "vs", "phase_a"), level)
    return {"result": res, "final": final, "selection_log_loss_optimistic": float(sel.min()),
            "metrics": res.metrics(gs), "vs_b1": vs_b1, "vs_b0": vs_b0, "vs_phase_a": vs_a,
            "oof": oof, "grid_notes": notes, "grid_size": len(hps)}


def run_experiment(cfg: Config, config_path: Path, bundle_loader, audit_fn, check_only: bool = False) -> ExperimentOutcome:
    """bundle_loader() -> DataBundle (dev); audit_fn(bundle) -> AuditResult."""
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    raw_text = Path(config_path).read_text() if Path(config_path).exists() else ""
    entries = read_ledger(cfg)
    entry = {"timestamp": now, "config_path": str(config_path), "config_sha256": sha256_bytes(raw_text.encode())[:16]}

    def finish(status, run_id=None, message="", **kw) -> ExperimentOutcome:
        e = {**entry, "status": status, "run_id": run_id, "message": message, **kw}
        if not check_only:
            append_ledger(cfg, e)
        return ExperimentOutcome(status, run_id, e, message)

    # 1. Search space lock and budget (refusals do not count).
    try:
        space, space_hash = load_search_space(cfg)
    except ExperimentRefused as exc:
        return finish("refused", message=str(exc))
    entry["search_space_sha256"] = space_hash[:16]
    budget = int(space.get("budget", {}).get("max_trials", 60))
    used = trials_used(entries)
    # 2. Parse + validate (rejections count).
    try:
        exp = yaml.safe_load(raw_text) if raw_text else None
        if exp is None:
            raise ExperimentRejected(f"config {config_path} is missing or empty")
        validate_config(exp, space)
        spec, grid = resolve(exp, cfg)
    except (ExperimentRejected, yaml.YAMLError, ConfigError, ValueError) as exc:
        if not check_only and used >= budget:
            return finish("refused", message=f"budget exhausted ({used}/{budget}) and config invalid: {exc}")
        return finish("rejected", message=str(exc), trial=None if check_only else used + 1)
    name = exp.get("run_name")
    entry.update({"run_name": name, "model": spec.model, "label": spec.label,
                  "complexity": complexity_key(spec, list(cfg.models["complexity_order"]))})
    if name == RESERVED:
        if any(e.get("run_name") == RESERVED and e.get("status") == "ok" for e in entries):
            return finish("refused", message="phase_a_baseline already recorded; the baseline runs once")
    elif not check_only and used >= budget:
        return finish("refused", message=f"trial budget exhausted: {used}/{budget} (TDD §15.2)")
    if check_only:
        return ExperimentOutcome("valid", None, {**entry, "resolved": {"spec": spec.to_dict(), "grid": grid}},
                                 "config is valid (nothing run, ledger untouched)")

    trial = None if name == RESERVED else used + 1
    cfg_hash = sha256_bytes(canonical_json({"spec": spec.to_dict(), "grid": grid}).encode())[:8]
    run_id = RESERVED if name == RESERVED else f"exp{trial:03d}-{name or cfg_hash}"
    entry["trial"] = trial
    # 3. Run.
    try:
        bundle = bundle_loader()
        audit = audit_fn(bundle)
        if not audit.ok:
            raise RuntimeError("leakage audit FAILED")
        ev = evaluate(cfg, bundle, spec, grid)
    except Exception as exc:  # noqa: BLE001 - every failure must land in the ledger
        return finish("failed", run_id, message=f"{type(exc).__name__}: {exc}")

    from .pipeline import data_hash
    dh = data_hash(bundle, cfg)
    prov = provenance_block(run_id, dh, audit)
    run_dir = cfg.experiments_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(raw_text)
    spec_doc = {"provenance": prov, "spec": spec.to_dict(), "label": spec.label,
                "hparams": ev["final"].to_dict(), "grid": grid, "source_run": run_id,
                "selection": "plain LOSO over all dev seasons with this run's grid (cv.select_hparams)"}
    write_json(run_dir / "spec.json", spec_doc)
    metrics = {"provenance": prov, "label": spec.label, "metrics": ev["metrics"],
               "vs_b0": ev["vs_b0"], "vs_b1": ev["vs_b1"], "vs_phase_a": ev["vs_phase_a"],
               "final_hparams": ev["final"].to_dict(),
               "selection_log_loss_optimistic": ev["selection_log_loss_optimistic"],
               "grid_size": ev["grid_size"], "grid_notes": ev["grid_notes"],
               "folds": [f.to_dict() for f in ev["result"].folds]}
    cv_path = cfg.outputs_dir / "cv_results.json"
    if name == RESERVED and cv_path.exists():
        cvr = json.loads(cv_path.read_text())
        ref = cvr["models"][spec.model]["metrics"]["log_loss"]
        metrics["reproduces_cv"] = {"cv_log_loss": ref, "experiment_log_loss": ev["metrics"]["log_loss"],
                                    "match": bool(abs(ref - ev["metrics"]["log_loss"]) < 1e-12)}
    write_json(run_dir / "metrics.json", metrics)
    oof = ev["oof"].copy()
    for k in ("run_id", "data_hash", "audit_status"):
        oof[k] = prov[k]
    oof.to_csv(run_dir / "oof.csv", index=False)
    (run_dir / "report.md").write_text(_run_report(run_id, prov, audit, spec, metrics, exp))
    vs_a = ev["vs_phase_a"]
    return finish(
        "ok", run_id, trial=trial, data_hash=dh, grid_size=ev["grid_size"],
        log_loss=ev["metrics"]["log_loss"], brier=ev["metrics"]["brier"], accuracy=ev["metrics"]["accuracy"],
        delta_vs_b1={k: ev["vs_b1"][k] for k in ("mean", "lo", "hi")},
        delta_vs_phase_a=None if vs_a is None else {k: vs_a[k] for k in ("mean", "lo", "hi")},
        beats_phase_a=None if vs_a is None else bool(vs_a["hi"] < 0),
        final_hparams=ev["final"].to_dict(),
        reproduces_cv=metrics.get("reproduces_cv", {}).get("match"))


def _fmt_ci(c: dict | None) -> str:
    if c is None:
        return "n/a"
    return f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"


def _run_report(run_id, prov, audit, spec, m, exp) -> str:
    from .provenance import provenance_header_md
    met = m["metrics"]
    lines = [f"# Experiment `{run_id}`: {spec.label}", "", provenance_header_md(prov, audit),
             f"**Notes:** {exp.get('notes', '')}", "",
             "| metric (dev nested LOSO) | value |", "|---|---|",
             f"| log loss | {met['log_loss']:.4f} |", f"| Brier | {met['brier']:.4f} |",
             f"| accuracy (not used for decisions) | {met['accuracy']:.3f} |", "",
             "| delta log loss (negative = this run better), 90% season-block CI | |", "|---|---|",
             f"| vs Phase A baseline | {_fmt_ci(m['vs_phase_a'])} |",
             f"| vs B1 seed | {_fmt_ci(m['vs_b1'])} |", f"| vs B0 coin flip | {_fmt_ci(m['vs_b0'])} |", "",
             f"Final hyperparameters (plain LOSO on all dev seasons; selection loss "
             f"{m['selection_log_loss_optimistic']:.4f} is optimistic): `{json.dumps(to_jsonable(m['final_hparams']))}`",
             "", f"Grid size: {m['grid_size']}. " + " ".join(m["grid_notes"])]
    if "reproduces_cv" in m:
        r = m["reproduces_cv"]
        lines += ["", f"Reproduces `cfbm cv`: **{r['match']}** (cv {r['cv_log_loss']:.12f} vs "
                      f"experiment {r['experiment_log_loss']:.12f})"]
    return "\n".join(lines) + "\n"


def ledger_table(cfg: Config) -> str:
    entries = read_ledger(cfg)
    space_budget = "?"
    try:
        space, _ = load_search_space(cfg)
        space_budget = space.get("budget", {}).get("max_trials", 60)
    except ExperimentRefused:
        pass
    rows = ["| trial | run_id | status | label | log loss | Δ vs Phase A [90% CI] | beats A | complexity |",
            "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        ll = f"{e['log_loss']:.4f}" if e.get("log_loss") is not None else ""
        d = e.get("delta_vs_phase_a")
        ds = f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" if d else ""
        rows.append(f"| {e.get('trial') or ''} | {e.get('run_id') or ''} | {e['status']} | {e.get('label', '')} | "
                    f"{ll} | {ds} | {e.get('beats_phase_a', '')} | {e.get('complexity', '')} |")
    head = f"Trials used: {trials_used(entries)}/{space_budget} (phase_a_baseline and refusals excluded)\n\n"
    return head + "\n".join(rows) + "\n"


# --------------------------------------------------------------------------------------
# Read-only pairwise comparison of two ledger runs (TDD §15.4 "simpler config within the CI")
# --------------------------------------------------------------------------------------
class CompareError(ValueError):
    pass


def compare_runs(cfg: Config, run_a: str, run_b: str) -> dict:
    """Paired season-block CI of mean log loss(A) - log loss(B) over the same dev games.

    Reads only experiments/runs/<id>/oof.csv and the ledger: fits nothing, writes nothing, and
    does not count toward the trial budget. Uses the same CI machinery (and B, level) as every
    other comparison, so §15.4 can be applied mechanically:
      * Δ CI excludes 0 -> the lower-loss run is better;
      * Δ CI includes 0 -> indistinguishable: prefer the simpler run (complexity_key, D17).
    """
    if run_a == run_b:
        raise CompareError("compare two different runs")
    led = {e.get("run_id"): e for e in read_ledger(cfg) if e.get("status") == "ok"}
    frames, entries = [], []
    for rid in (run_a, run_b):
        if rid not in led:
            raise CompareError(f"run {rid!r} is not an ok run in the ledger (see `cfbm ledger`)")
        p = cfg.experiments_dir / "runs" / rid / "oof.csv"
        if not p.exists():
            raise CompareError(f"missing {p}")
        frames.append(pd.read_csv(p))
        entries.append(led[rid])
    a, b = frames
    m = a[["game_id", "season", "log_loss"]].merge(b[["game_id", "log_loss"]], on="game_id",
                                                   suffixes=("_a", "_b"), validate="one_to_one")
    if not (len(m) == len(a) == len(b)):
        raise CompareError("the two runs were not scored on the same dev games")
    level, B = float(cfg.cv["ci_level"]), int(cfg.cv["ci_bootstrap_B"])
    ci = diff_ci(m.log_loss_a.values, m.log_loss_b.values, m.season.values, B,
                 rng_seed(cfg.seed, "compare", *sorted((run_a, run_b))), level)
    ca, cb = entries[0].get("complexity"), entries[1].get("complexity")
    if ci["excludes_zero"]:
        verdict = f"{run_a if ci['mean'] < 0 else run_b} is better (CI excludes 0)"
    elif ca == cb:
        verdict = "indistinguishable (CI includes 0); equal complexity"
    else:
        simpler = run_a if ca < cb else run_b
        verdict = f"indistinguishable (CI includes 0): prefer the simpler run, {simpler}"
    return {"run_a": run_a, "run_b": run_b, "n_games": int(len(m)),
            "log_loss_a": float(m.log_loss_a.mean()), "log_loss_b": float(m.log_loss_b.mean()),
            "delta": ci, "complexity_a": ca, "complexity_b": cb, "verdict": verdict}
