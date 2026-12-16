"""Locked holdout (TDD §7.5). THIS IS THE ONLY MODULE THAT READS the holdout directory.

* `run_holdout` scores a frozen dev-scope model (outputs/model_dev.json) once on 2015/2020/2025
  and appends the result to outputs/holdout_ledger.jsonl. If the ledger already has an entry,
  it refuses unless burn=True (CLI: --i-know-this-burns-the-holdout), and every later report
  says the holdout was burned.
* `load_all` (dev + holdout) serves `fit --scope all` and `predict`. These are production steps
  that happen after the holdout is scored (TDD §7.4 step 5). `cli.py` enforces that order.

Normalization for the holdout evaluation comes from the dev fit (stored in model_dev.json).
Holdout CIs resample games within each holdout season (only 3 seasons exist).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .features import features_team1, make_gameset
from .io import DataBundle, combine, load_dev, read_bundle, read_registry, registry_path
from .metrics import log_loss_vec, reliability_table, stratified_game_ci, summarize
from .provenance import hash_files, read_json, sha256_bytes, to_jsonable

BURN_FLAG = "--i-know-this-burns-the-holdout"


class HoldoutLocked(RuntimeError):
    pass


def _dir(cfg: Config) -> Path:
    return cfg.path_of("holdout_dir")


def holdout_files(cfg: Config) -> list[Path]:
    d = _dir(cfg)
    return [d / "team_scores.csv", d / "games.csv", d / "market_lines.csv"]


def load_holdout(cfg: Config) -> DataBundle:
    reg = read_registry(registry_path(cfg))
    s, g, l = holdout_files(cfg)
    b = read_bundle(s, g, l, reg, "holdout")
    for what, df in (("team_scores", b.scores), ("games", b.games)):
        extra = sorted(set(df.season) - set(cfg.holdout_seasons))
        if extra:
            raise ValueError(f"data/holdout/{what} contains non-holdout seasons {extra}")
    return b


def load_all(cfg: Config) -> DataBundle:
    return combine(load_dev(cfg), load_holdout(cfg), "all")


def ledger_path(cfg: Config) -> Path:
    return cfg.outputs_dir / "holdout_ledger.jsonl"


def read_ledger(cfg: Config) -> list[dict]:
    p = ledger_path(cfg)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def holdout_scored(cfg: Config) -> bool:
    return any(e.get("status") == "scored" for e in read_ledger(cfg))


def burned(cfg: Config) -> bool:
    return any(e.get("burned_override") for e in read_ledger(cfg))


def run_holdout(cfg: Config, model_dev_path: Path, burn: bool, audit) -> dict:
    from .pipeline import model_from_doc, norm_for_season  # deferred: pipeline imports nothing from here

    entries = read_ledger(cfg)
    if entries and not burn:
        raise HoldoutLocked(
            f"the holdout was already scored ({len(entries)} ledger entr{'y' if len(entries) == 1 else 'ies'} "
            f"in {ledger_path(cfg)}). It is single-shot (TDD §7.5). Re-running requires {BURN_FLAG}, "
            "which is recorded in the ledger and in every report.")
    if not audit.ok:
        raise RuntimeError("leakage audit FAILED; refusing to score the holdout")
    if not model_dev_path.exists():
        raise FileNotFoundError(f"{model_dev_path} not found; run `cfbm fit --scope dev` first")
    doc = read_json(model_dev_path)
    if doc.get("scope") != "dev":
        raise ValueError("the holdout must be scored with the dev-scope model (model_dev.json)")
    spec, hp, model, norm = model_from_doc(doc)

    hb = load_holdout(cfg)
    gs = make_gameset(hb.scores, hb.games, hb.lines)
    for s in cfg.holdout_seasons:
        norm = norm_for_season(norm, hb.scores, s)
    idx = np.arange(len(gs))
    X1, h1 = features_team1(gs, idx, spec.feature_cols, norm, spec.rest_bye)
    p = model.predict_proba(X1, h1)
    y, strata = gs.y, gs.season
    from scipy.special import expit
    p_b1 = expit(float(doc["b1_alpha"]) * gs.seed_diff)
    loss, l_b1, l_b0 = log_loss_vec(p, y), log_loss_vec(p_b1, y), log_loss_vec(np.full(len(y), 0.5), y)
    level, B = float(cfg.cv["ci_level"]), int(cfg.cv["ci_bootstrap_B"])
    seed = [cfg.seed, 7_515]
    has_line = ~np.isnan(gs.market_p)
    res = {
        "n_games_scored": int(len(gs)), "excluded_games": gs.excluded.game_id.tolist(),
        "excluded_reason": "teams without index scores (2020 is unscored in the dataset)",
        "model": summarize(p, y), "B0": summarize(np.full(len(y), 0.5), y), "B1": summarize(p_b1, y),
        "model_log_loss_ci": stratified_game_ci(loss, strata, B, seed + [1], level),
        "delta_vs_b1": stratified_game_ci(loss - l_b1, strata, B, seed + [2], level),
        "delta_vs_b0": stratified_game_ci(loss - l_b0, strata, B, seed + [3], level),
        "B2": ({"coverage": f"{int(has_line.sum())}/{len(y)}", **summarize(gs.market_p[has_line], y[has_line])}
               if has_line.any() else {"coverage": f"0/{len(y)}", "note": "no market lines (TDD O3)"}),
        "calibration": reliability_table(p, y, 5, 10000, level, seed + [4]),
        "per_season": {int(s): summarize(p[strata == s], y[strata == s]) for s in np.unique(strata)},
    }
    res["S1b_no_worse_than_B1"] = bool(res["model"]["log_loss"] <= res["B1"]["log_loss"])
    res["failure_rule_warning"] = (None if res["S1b_no_worse_than_B1"] else
                                   "HOLDOUT LOG LOSS IS WORSE THAN THE SEED BASELINE B1. Per TDD §7.5 the model "
                                   "ships anyway with this warning; do NOT re-tune against the holdout.")
    dh = hash_files([cfg.root / f for f in doc.get("data_files", [])] + holdout_files(cfg), cfg.root) \
        if doc.get("data_files") else hash_files(holdout_files(cfg), cfg.root)
    entry = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "status": "scored", "attempt": len(entries) + 1, "burned_override": bool(burn and entries),
        "model_hash": sha256_bytes(model_dev_path.read_bytes())[:16],
        "spec_hash": doc.get("spec_hash"), "label": doc.get("label"),
        "holdout_data_hash": hash_files(holdout_files(cfg), cfg.root),
        "audit_status": audit.status, "results": res,
    }
    p_ = ledger_path(cfg)
    p_.parent.mkdir(parents=True, exist_ok=True)
    with p_.open("a") as fh:
        fh.write(json.dumps(to_jsonable(entry), sort_keys=True) + "\n")
    preds = pd.DataFrame({"game_id": gs.games.game_id, "season": gs.season, "round": gs.games["round"],
                          "team_1": gs.games.team_1, "team_2": gs.games.team_2, "y_team_1_won": y,
                          "p_model": p, "p_B1": p_b1, "p_B2": gs.market_p, "log_loss": loss})
    return {"entry": entry, "predictions": preds, "model_doc": doc}
