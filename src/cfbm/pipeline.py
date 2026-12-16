"""Orchestration shared by the CLI commands: audit gate, Phase A CV suite, frozen-spec fitting,
and bracket prediction.

This module never reads the holdout directory. Commands that need holdout data (holdout,
fit --scope all, predict) get a DataBundle from holdout.py, passed in by cli.py.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import __version__
from .audit import AuditResult, run_audit
from .baselines import SeedBaseline
from .bracket import (ADV_COLUMNS, Bracket, BracketPredictor, advancement, exact_win_probs,
                      load_bracket, mc_check, pair_probs, pair_table)
from .bootstrap import season_bootstrap, small_g_interval
from .config import Config
from .cv import (CVContext, baseline_oof, default_spec_and_grid, eligible_norms, expand_grid,
                 fit_on, make_context, nested_loso, rng_seed, run_spec, select_model)
from .features import NormStats, build_model_table, fit_norm_stats, make_gameset
from .io import DataBundle
from .metrics import (calibration_slope_ci, diff_ci, log_loss_vec, reliability_table, summarize)
from .models import HParams, ModelSpec, model_from_params
from .provenance import hash_files, make_run_id, provenance_block, read_json, sha256_bytes, repo_relative


class PipelineError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
# Audit gate
# --------------------------------------------------------------------------------------
def load_current_bracket(cfg: Config) -> Bracket | None:
    return load_bracket(cfg.bracket_path) if cfg.bracket_path.exists() else None


def audit_bundle(cfg: Config, bundle: DataBundle, scope: str, bracket: Bracket | None,
                 auc: bool) -> AuditResult:
    extra = {}
    if bracket is not None and bracket.first_game_date is not None:
        extra[bracket.season] = bracket.first_game_date
    return run_audit(
        bundle.scores, bundle.games, bundle.registry, cfg.audit_overrides, scope=scope,
        extra_first_game_dates=extra,
        auc_games=bundle.games if auc else None, auc_scores=bundle.scores if auc else None,
        auc_threshold=cfg.auc_threshold)


def require_ok(audit: AuditResult) -> None:
    if not audit.ok:
        raise PipelineError("leakage audit FAILED; refusing to fit (TDD §4). Run `cfbm audit` "
                            "for details.")


def data_hash(bundle: DataBundle, cfg: Config) -> str:
    return hash_files(bundle.files, cfg.root)


# --------------------------------------------------------------------------------------
# Phase A CV suite (`cfbm cv`)
# --------------------------------------------------------------------------------------
def _vs(loss_model, loss_base, seasons, cfg, label) -> dict:
    return diff_ci(loss_model, loss_base, seasons, int(cfg.cv["ci_bootstrap_B"]),
                   rng_seed(cfg.seed, "vs", label), float(cfg.cv["ci_level"]))


def run_cv_suite(cfg: Config, bundle: DataBundle, audit: AuditResult) -> dict:
    require_ok(audit)
    gs = make_gameset(bundle.scores, bundle.games, bundle.lines)
    ctx = make_context(cfg, gs, bundle.scores)
    seasons = cfg.dev_seasons
    idx = gs.idx_for(seasons)
    y, game_seasons = gs.y[idx], gs.season[idx]
    level, B = float(cfg.cv["ci_level"]), int(cfg.cv["ci_bootstrap_B"])

    base = baseline_oof(ctx, seasons)
    b_loss = {k: log_loss_vec(base[k], y) for k in ("B0", "B1")}
    has_line = ~np.isnan(base["B2"])

    models, losses, oof, specs = {}, {}, {}, {}
    for name in cfg.models["candidates"]:
        spec, grid = default_spec_and_grid(cfg, name)
        res, final, sel_ll = run_spec(ctx, spec, grid, seasons)
        lv = res.losses(gs)
        losses[name], oof[name], specs[name] = lv, res.p, (spec, final, grid)
        # Stream keyed by the baseline only: every model (and `cfbm experiment`) is compared to a
        # baseline on the SAME season resamples (common random numbers), so CIs are comparable.
        vs = {k: _vs(lv, b_loss[k], game_seasons, cfg, k) for k in ("B0", "B1")}
        vs["B2"] = (_vs(lv[has_line], log_loss_vec(base["B2"][has_line], y[has_line]),
                        game_seasons[has_line], cfg, "B2") if has_line.sum() >= 2 else None)
        models[name] = {
            "spec": spec.to_dict(), "label": spec.label, "grid_size": res.n_grid,
            "grid_notes": res.notes, "metrics": res.metrics(gs), "vs": vs,
            "final_hparams": final.to_dict(), "final_selection_log_loss_optimistic": sel_ll,
            "folds": [f.to_dict() for f in res.folds],
        }

    order = [m for m in cfg.models["complexity_order"] if m in losses]
    selection = select_model(losses, game_seasons, order, B, cfg.seed, level)
    chosen = selection["chosen"]
    c_spec, c_final, c_grid = specs[chosen]

    # Calibration of the chosen model's out-of-fold predictions (S2).
    cal_bins = reliability_table(oof[chosen], y, int(cfg.data.get("calibration", {}).get("n_bins", 5)),
                                 int(cfg.data.get("calibration", {}).get("band_draws", 10000)), level,
                                 rng_seed(cfg.seed, "calibration"))
    slope = calibration_slope_ci(oof[chosen], y, game_seasons, 2000, rng_seed(cfg.seed, "slope"), level)

    # Home-field prior sensitivity (TDD §12): gamma0 at 0x / 1x / 2x for the chosen spec.
    sens = []
    for mult in ("0x", "1x", "2x"):
        g = dict(c_grid, gamma0=[mult])
        norms, _ = eligible_norms(g["norm"], ctx.scores, seasons, ctx.min_pool)
        r = nested_loso(ctx, c_spec, expand_grid(c_spec, g, norms), seasons)
        sens.append({"gamma0": mult, **r.metrics(gs)})

    b1_vs = models[chosen]["vs"]["B1"]
    s1 = {"passed": bool(models[chosen]["metrics"]["log_loss"] < float(b_loss["B1"].mean())),
          "model_log_loss": models[chosen]["metrics"]["log_loss"],
          "b1_log_loss": float(b_loss["B1"].mean()), "diff_ci": b1_vs}
    nonempty = [b for b in cal_bins if b["n"]]
    s2 = {"passed": bool(all(b["within_band"] for b in nonempty) and not (slope["hi"] < 1.0)),
          "bins_within_band": f"{sum(b['within_band'] for b in nonempty)}/{len(nonempty)}",
          "calibration_slope": slope}
    s3 = {"n_with_lines": int(has_line.sum()), "n_games": int(len(idx)),
          "result": ("not evaluable: no closing moneylines in data/raw/market_lines.csv (TDD O3 open)"
                     if has_line.sum() < 2 else _s3_verdict(models[chosen]["vs"]["B2"]))}

    b2 = ({"coverage": f"{int(has_line.sum())}/{len(idx)}",
           **summarize(base["B2"][has_line], y[has_line])} if has_line.any()
          else {"coverage": f"0/{len(idx)}", "note": "no market lines available (TDD O3)"})
    return {
        "dev_seasons": seasons,
        "n_games": int(len(idx)),
        "n_home_games": int((gs.h[idx] != 0).sum()),
        "excluded_games": gs.excluded.game_id.tolist(),
        "models": models,
        "baselines": {
            "B0": summarize(base["B0"], y),
            "B1": {**summarize(base["B1"], y),
                   "alpha_by_fold": {str(k): v for k, v in base["_b1_alpha_by_fold"].items()}},
            "B2": b2,
        },
        "selection": selection,
        "chosen": {"model": chosen, "label": c_spec.label, "spec": c_spec.to_dict(),
                   "final_hparams": c_final.to_dict(),
                   "grid": {k: v for k, v in c_grid.items()}},
        "calibration": {"bins": cal_bins, "slope": slope},
        "gamma_sensitivity": sens,
        "success_criteria": {"S1": s1, "S2": s2, "S3": s3},
        "_oof": {"idx": idx, "y": y, "season": game_seasons, "models": oof,
                 "baselines": {k: base[k] for k in ("B0", "B1", "B2")}},
        "_gs": gs,
    }


def _s3_verdict(ci: dict) -> str:
    if ci is None:
        return "not evaluable"
    if ci["excludes_zero"]:
        return "model beats market" if ci["hi"] < 0 else "market beats model"
    return "indistinguishable from the market (CI includes 0)"


def oof_frame(cv: dict, cfg: Config, prov: dict) -> pd.DataFrame:
    gs, o = cv["_gs"], cv["_oof"]
    g = gs.games.iloc[o["idx"]]
    df = pd.DataFrame({"game_id": g.game_id.values, "season": g.season.values, "round": g["round"].values,
                       "team_1": g.team_1.values, "team_2": g.team_2.values, "y_team_1_won": o["y"]})
    for k, v in o["models"].items():
        df[f"p_{k}"] = v
    for k, v in o["baselines"].items():
        df[f"p_{k}"] = v
    for k in ("run_id", "data_hash", "audit_status"):
        df[k] = prov[k]
    return df


def write_model_table(cfg: Config, bundle: DataBundle, cv: dict) -> Path:
    hp = HParams.from_dict(cv["chosen"]["final_hparams"])
    cap = hp.margin_cap if hp.margin_cap is not None else 28.0
    table = build_model_table(bundle.scores, bundle.games, hp.norm, hp.half_life, cap,
                              min_pool=cfg.season_min_pool,
                              rest_bye=bool(cv["chosen"]["spec"]["rest_bye"]))
    out = cfg.processed_dir / "model_table.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.attrs = {}  # parquet metadata must be JSON-serialisable; stats live in cv_results.json
    table.to_parquet(out, index=False)
    return out


def phase_a_experiment_config(cv: dict) -> dict:
    """The experiment config that reproduces the Phase A choice through `cfbm experiment`."""
    c = cv["chosen"]
    grid = c["grid"]
    hp = {"lambda": grid["lambda"], "half_life": grid["half_life"], "norm": grid["norm"],
          "gamma0": grid["gamma0"], "lambda_gamma": grid["lambda_gamma"]}
    if c["model"] == "M2":
        hp["margin_cap"] = grid["margin_cap"]
    cfg = {"run_name": "phase_a_baseline", "model": c["model"], "hparams": hp,
           "flags": {"rest_bye": c["spec"]["rest_bye"], "sigma_loo": c["spec"]["sigma_loo"]},
           "notes": "Phase A baseline: the model chosen by `cfbm cv` with the default TDD §7.3 grid."}
    if c["spec"]["components"] is not None:
        cfg["components"] = c["spec"]["components"]
    return cfg


# --------------------------------------------------------------------------------------
# Frozen spec + fitting (`cfbm fit`)
# --------------------------------------------------------------------------------------
def load_frozen_spec(path: Path) -> dict:
    if not path.exists():
        raise PipelineError(f"frozen spec not found: {path}. Run Phase A (`cfbm cv` + the phase_a_baseline "
                            "experiment) or point config.paths.frozen_spec at an accepted run's spec.json")
    doc = read_json(path)
    return {"spec": ModelSpec.from_dict(doc["spec"]), "hparams": HParams.from_dict(doc["hparams"]),
            "path": str(path), "hash": sha256_bytes(path.read_bytes())[:16], "doc": doc}


def fit_frozen(cfg: Config, frozen: dict, bundle: DataBundle, seasons: list[int], scope: str,
               audit: AuditResult, extra: dict | None = None) -> dict:
    require_ok(audit)
    spec, hp = frozen["spec"], frozen["hparams"]
    gs = make_gameset(bundle.scores, bundle.games, bundle.lines)
    ctx = make_context(cfg, gs, bundle.scores, enforce_dev=(scope == "dev"))
    idx = gs.idx_for(seasons)
    usable = sorted(set(int(s) for s in gs.season[idx]))
    model, norm = fit_on(ctx, spec, hp, idx, T=max(usable))
    b1 = SeedBaseline().fit(gs.seed_diff[idx], gs.y[idx])
    dh = data_hash(bundle, cfg)
    run_id = make_run_id(f"fit-{scope}", {"spec": frozen["hash"], "data": dh, "seasons": seasons})
    doc = {
        "provenance": provenance_block(run_id, dh, audit),
        "scope": scope,
        "spec": spec.to_dict(), "label": spec.label, "hparams": hp.to_dict(),
        "spec_source": repo_relative(frozen["path"], cfg.root), "spec_hash": frozen["hash"],
        "gamma0_base": dict(cfg.models["gamma0_base"]),
        "gamma0": hp.gamma0(spec, cfg.models["gamma0_base"]),
        "params": {k: v for k, v in model.params.items() if k != "n_iter"},
        "coef_names": spec.coef_names,
        "norm_stats": norm.to_dict(),
        "train_seasons": seasons, "usable_seasons": usable, "T": max(usable),
        "n_games": int(len(idx)), "excluded_games": gs.excluded.game_id.tolist(),
        "b1_alpha": b1.alpha,
        "audit": audit.to_dict(),
        "cfbm_version": __version__,
    }
    doc.update(extra or {})
    return doc


def model_from_doc(doc: dict):
    spec, hp = ModelSpec.from_dict(doc["spec"]), HParams.from_dict(doc["hparams"])
    return spec, hp, model_from_params(spec, hp, doc["gamma0_base"], doc["params"]), \
        NormStats.from_dict(doc["norm_stats"])


def norm_for_season(norm: NormStats, scores: pd.DataFrame, season: int) -> NormStats:
    """Within-season normalization needs the new season's own pool (pre-playoff scores only)."""
    if norm.method != "season" or season in norm.sd:
        return norm
    extra = fit_norm_stats(scores[scores.season == season], [season], "season", list(norm.columns))
    return NormStats("season", norm.columns, {**norm.sd, **extra.sd}, norm.fit_seasons)


# --------------------------------------------------------------------------------------
# Prediction (`cfbm predict`)
# --------------------------------------------------------------------------------------
def current_team_values(scores: pd.DataFrame, bracket: Bracket) -> pd.DataFrame:
    cur = scores[scores.season == bracket.season].set_index("team_id")
    missing = [t for t in bracket.teams if t not in cur.index]
    if missing:
        raise PipelineError(f"team_scores.csv has no {bracket.season} rows for {missing}")
    for t in bracket.teams:
        if int(cur.at[t, "seed"]) != bracket.seeds[t]:
            raise PipelineError(f"seed mismatch for {t}: team_scores {cur.at[t, 'seed']} vs bracket "
                                f"{bracket.seeds[t]}")
        if pd.isna(cur.at[t, "composite"]):
            raise PipelineError(f"{t} has no index score for {bracket.season}")
    return cur


def predict_bracket(cfg: Config, model_doc: dict, all_bundle: DataBundle, bracket: Bracket,
                    B: int, seed, mc_N: int | None = None) -> dict:
    spec, hp, model, norm = model_from_doc(model_doc)
    scores_all = all_bundle.scores
    team_vals = current_team_values(scores_all, bracket)
    norm_cur = norm_for_season(norm, scores_all, bracket.season)
    pred = BracketPredictor(model, spec, norm_cur, team_vals, bracket)
    pairs = pair_table(bracket)
    p_pt, mu_pt = pair_probs(bracket, pred, pairs)
    W = exact_win_probs(bracket, pred.prob)
    adv = advancement(bracket, W)

    # Season-block bootstrap with the production hyperparameters fixed (TDD §8.4).
    gs = make_gameset(scores_all, all_bundle.games, all_bundle.lines)
    ctx = make_context(cfg, gs, scores_all, enforce_dev=False)

    def evaluate(m, n):
        n2 = norm_for_season(n, scores_all, bracket.season)
        bp = BracketPredictor(m, spec, n2, team_vals, bracket)
        pp, _ = pair_probs(bracket, bp, pairs)
        a = advancement(bracket, exact_win_probs(bracket, bp.prob))
        return {"pair_p": pp, "adv": a[ADV_COLUMNS].to_numpy(float)}

    boot = season_bootstrap(ctx, spec, hp, model_doc["usable_seasons"], B, seed, evaluate)
    q = tuple(cfg.data.get("bootstrap", {}).get("quantiles", [0.05, 0.5, 0.95]))
    level = float(q[-1] - q[0])
    b_lo, b_hi = small_g_interval(np.asarray(model.beta, float), boot.outputs["beta"], boot.n_clusters, level)
    g_lo, g_hi = small_g_interval(float(model.gamma), boot.outputs["gamma"], boot.n_clusters, level)
    pq = boot.quantiles("pair_p", q)
    aq = np.nanquantile(boot.outputs["adv"], q, axis=0)

    game_probs = pd.DataFrame({
        "team_A": [a for a, _, _ in pairs], "team_B": [b for _, b, _ in pairs],
        "seed_A": [bracket.seeds[a] for a, _, _ in pairs], "seed_B": [bracket.seeds[b] for _, b, _ in pairs],
        "round_possible": [n.round for _, _, n in pairs], "node": [n.name for _, _, n in pairs],
        "home_team": [n.home if n.round == "R1" else "" for _, _, n in pairs],
        "p": p_pt, "p_lo": pq[0], "p_median": pq[1], "p_hi": pq[2], "mu": mu_pt,
    })
    adv_out = adv.copy()
    for j, c in enumerate(ADV_COLUMNS):
        adv_out[f"{c}_lo"], adv_out[f"{c}_median"], adv_out[f"{c}_hi"] = aq[0][:, j], aq[1][:, j], aq[2][:, j]

    # Home-field sensitivity on first-round games: gamma in {0, gamma_hat, gamma0, 2*gamma0}.
    g0 = float(model_doc["gamma0"])
    sens_rows = []
    for node in bracket.internal_nodes():
        if node.round != "R1" or node.home is None:
            continue
        a, b = node.children[0].team, node.children[1].team
        home = node.home
        away = b if home == a else a
        for label, gval in (("gamma=0", 0.0), ("gamma_hat", float(model.gamma)), ("gamma0", g0), ("2*gamma0", 2 * g0)):
            orig = model.gamma
            model.gamma = gval
            P = BracketPredictor(model, spec, norm_cur, team_vals, bracket).prob(node)
            model.gamma = orig
            sens_rows.append({"node": node.name, "home": home, "away": away, "setting": label,
                              "gamma": gval, "p_home": float(P[pred.index[home], pred.index[away]])})
    out = {"game_probs": game_probs, "team_advancement": adv_out,
           "gamma_sensitivity": pd.DataFrame(sens_rows),
           "bootstrap": {"B_requested": B, "B_used": boot.B, "failures": boot.failures,
                         "quantiles": list(q),
                         "beta": np.quantile(boot.outputs["beta"], q, axis=0).tolist(),
                         "gamma": np.quantile(boot.outputs["gamma"], q).tolist(),
                         "n_clusters": boot.n_clusters,
                         "param_ci_method": "small-G t: theta_hat -/+ t_{G-1} * sqrt(G/(G-1)) * SD_boot (D22)",
                         "param_ci_level": level,
                         "beta_point": np.asarray(model.beta, float).tolist(),
                         "beta_ci": [b_lo.tolist(), b_hi.tolist()],
                         "gamma_point": float(model.gamma),
                         "gamma_ci": [float(g_lo), float(g_hi)]},
           "neutral_matrix": pd.DataFrame(pred.neutral_matrix(), index=bracket.teams, columns=bracket.teams)}
    if mc_N:
        out["mc_check"] = mc_check(bracket, pred.prob, int(mc_N), rng_seed(cfg.seed, "mc"))
    return out


def advancement_is_consistent(adv: pd.DataFrame, tol: float = 1e-12) -> bool:
    a = adv[ADV_COLUMNS].to_numpy(float)
    a = np.where(np.isnan(a), 1.0, a)
    return bool(np.all(np.diff(a, axis=1) <= tol) and abs(adv["P_title"].sum() - 1.0) < 1e-9)


def finite_or_none(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def dump_yaml(obj) -> str:
    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        if isinstance(o, float) and math.isinf(o):
            return float("inf")
        return o
    return yaml.safe_dump(conv(obj), sort_keys=False, default_flow_style=None)
