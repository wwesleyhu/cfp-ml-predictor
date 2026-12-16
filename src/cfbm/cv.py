"""Nested leave-one-season-out CV and model selection (TDD §7.3-7.4).

Outer loop: LOSO over the dev seasons -> unbiased-ish development metrics.
Inner loop: LOSO over the remaining dev seasons -> hyperparameters for that outer fold.
Selection metric everywhere: pooled per-game log loss on W/L.

Final hyperparameters for a frozen spec are chosen by running the SAME selection procedure
(plain LOSO) on all dev seasons. The nested estimate tells you how good that procedure is, not
how good one particular hyperparameter point is (Cawley & Talbot 2010, JMLR 11:2079-2107).

Normalization statistics and the time-decay anchor T are recomputed inside every training
fold from that fold's training seasons only (TDD §5.2, §5.4).
"""
from __future__ import annotations

import itertools
import math
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .baselines import SeedBaseline
from .config import Config, parse_gamma0_mult
from .features import GameSet, NormStats, design, features_team1, fit_norm_stats, \
    season_norm_eligible, training_weights
from .metrics import diff_ci, log_loss_vec, summarize
from .models import HParams, ModelSpec, make_model


def rng_seed(base: int, *labels: str) -> list[int]:
    """Deterministic, independent RNG streams per purpose: default_rng([base, crc32(label)...])."""
    return [int(base)] + [zlib.crc32(str(l).encode()) for l in labels]


@dataclass
class CVContext:
    gs: GameSet
    scores: pd.DataFrame
    gamma0_base: dict
    min_pool: int
    holdout_seasons: tuple[int, ...] = ()

    def __post_init__(self):
        leaked = set(self.gs.seasons) & set(self.holdout_seasons)
        if leaked:
            raise ValueError(f"holdout seasons {sorted(leaked)} present in CV input (TDD §7.3)")


# --------------------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------------------
def eligible_norms(norms: list[str], scores: pd.DataFrame, seasons, min_pool: int) -> tuple[list[str], list[str]]:
    keep, notes = [], []
    for n in norms:
        if n == "season" and not season_norm_eligible(scores, seasons, min_pool):
            notes.append(f"norm=season dropped: some season has < {min_pool} scored teams "
                         "(no in_playoff=False teams scored; TDD §5.2, open item O2)")
            continue
        keep.append(n)
    if not keep:
        raise ValueError("no eligible normalization left in the grid")
    return keep, notes


def expand_grid(spec: ModelSpec, grid: dict, norms: list[str]) -> list[HParams]:
    """Cartesian product. Canonical order puts MORE regularised / simpler points first, so
    np.argmin's first-occurrence rule breaks exact ties toward simplicity."""
    lams = sorted({float(v) for v in grid["lambda"]}, reverse=True)
    hls = sorted({float(v) for v in grid["half_life"]}, reverse=True)
    caps = sorted({float(v) for v in grid.get("margin_cap", [28.0])}) if spec.model == "M2" else [None]
    g0s = [parse_gamma0_mult(v) for v in grid.get("gamma0", ["1x"])]
    lgs = sorted({float(v) for v in grid["lambda_gamma"]}, reverse=True)
    return [HParams(l, h, n, c, g, lg)
            for n, h, c, g, lg, l in itertools.product(norms, hls, caps, g0s, lgs, lams)]


# --------------------------------------------------------------------------------------
# Fitting helpers
# --------------------------------------------------------------------------------------
def fit_on(ctx: CVContext, spec: ModelSpec, hp: HParams, train_idx: np.ndarray,
           T: int | None = None, train_seasons_for_norm=None):
    """Fit one model on games `train_idx` (may contain bootstrap duplicates)."""
    seasons = ctx.gs.season[train_idx]
    norm_seasons = train_seasons_for_norm if train_seasons_for_norm is not None else sorted(set(seasons))
    norm = fit_norm_stats(ctx.scores, norm_seasons, hp.norm, spec.feature_cols)
    w = training_weights(ctx.gs, train_idx, hp.half_life, T)
    d = design(ctx.gs, train_idx, spec.feature_cols, norm, hp.margin_cap, w, spec.rest_bye)
    model = make_model(spec, hp, ctx.gamma0_base).fit(d.X, d.h, d.y, d.m, d.w, groups=d.groups)
    return model, norm


def predict_on(ctx: CVContext, spec: ModelSpec, model, norm: NormStats, idx: np.ndarray) -> np.ndarray:
    X1, h1 = features_team1(ctx.gs, idx, spec.feature_cols, norm, spec.rest_bye)
    return model.predict_proba(X1, h1)


def _fit_predict_grid(ctx: CVContext, spec: ModelSpec, hps: list[HParams], train_idx, eval_idx) -> np.ndarray:
    """Predictions (len(hps) x len(eval_idx)). One design per (norm, half_life, cap) group."""
    out = np.empty((len(hps), len(eval_idx)))
    train_seasons = sorted(set(ctx.gs.season[train_idx]))
    groups: dict[tuple, list[int]] = {}
    for i, hp in enumerate(hps):
        groups.setdefault((hp.norm, hp.half_life, hp.margin_cap), []).append(i)
    norm_cache: dict[str, NormStats] = {}
    for (norm_name, hl, cap), members in groups.items():
        if norm_name not in norm_cache:
            norm_cache[norm_name] = fit_norm_stats(ctx.scores, train_seasons, norm_name, spec.feature_cols)
        norm = norm_cache[norm_name]
        w = training_weights(ctx.gs, train_idx, hl)
        d = design(ctx.gs, train_idx, spec.feature_cols, norm, cap, w, spec.rest_bye)
        X1, h1 = features_team1(ctx.gs, eval_idx, spec.feature_cols, norm, spec.rest_bye)
        for i in members:
            model = make_model(spec, hps[i], ctx.gamma0_base).fit(d.X, d.h, d.y, d.m, d.w, groups=d.groups)
            out[i] = model.predict_proba(X1, h1)
    return out


def loso_matrix(ctx: CVContext, spec: ModelSpec, hps: list[HParams], seasons) -> tuple[np.ndarray, np.ndarray]:
    """Plain LOSO over `seasons` for every grid point. Returns (P, idx): P[i, j] is the
    out-of-fold prediction of grid point i for game idx[j]."""
    seasons = sorted(int(s) for s in seasons)
    idx = ctx.gs.idx_for(seasons)
    P = np.empty((len(hps), len(idx)))
    for s in seasons:
        ev = ctx.gs.idx_for([s])
        tr = ctx.gs.idx_for([x for x in seasons if x != s])
        cols = np.searchsorted(idx, ev)
        P[:, cols] = _fit_predict_grid(ctx, spec, hps, tr, ev)
    return P, idx


def select_hparams(ctx: CVContext, spec: ModelSpec, hps: list[HParams], seasons) -> tuple[HParams, np.ndarray]:
    P, idx = loso_matrix(ctx, spec, hps, seasons)
    losses = log_loss_vec(P, ctx.gs.y[idx][None, :]).mean(axis=1)
    return hps[int(np.argmin(losses))], losses


# --------------------------------------------------------------------------------------
# Nested LOSO
# --------------------------------------------------------------------------------------
@dataclass
class FoldRecord:
    held_out: int
    train_seasons: list[int]
    T: int
    chosen: HParams
    inner_log_loss: float
    norm_stats: dict

    def to_dict(self) -> dict:
        return {"held_out": self.held_out, "train_seasons": self.train_seasons, "T": self.T,
                "chosen": self.chosen.to_dict(), "inner_log_loss": self.inner_log_loss,
                "norm_stats": self.norm_stats}


@dataclass
class CVResult:
    spec: ModelSpec
    seasons: list[int]
    idx: np.ndarray
    p: np.ndarray
    folds: list[FoldRecord]
    n_grid: int
    notes: list[str] = field(default_factory=list)

    def losses(self, gs: GameSet) -> np.ndarray:
        return log_loss_vec(self.p, gs.y[self.idx])

    def metrics(self, gs: GameSet) -> dict:
        return summarize(self.p, gs.y[self.idx])


def nested_loso(ctx: CVContext, spec: ModelSpec, hps: list[HParams], seasons, notes=None) -> CVResult:
    seasons = sorted(int(s) for s in seasons)
    idx = ctx.gs.idx_for(seasons)
    p = np.empty(len(idx))
    folds = []
    for s in seasons:
        inner = [x for x in seasons if x != s]
        best, losses = select_hparams(ctx, spec, hps, inner)
        tr, ev = ctx.gs.idx_for(inner), ctx.gs.idx_for([s])
        model, norm = fit_on(ctx, spec, best, tr)
        p[np.searchsorted(idx, ev)] = predict_on(ctx, spec, model, norm, ev)
        folds.append(FoldRecord(s, inner, int(max(inner)), best, float(losses.min()), norm.to_dict()))
    return CVResult(spec, seasons, idx, p, folds, len(hps), list(notes or []))


def baseline_oof(ctx: CVContext, seasons) -> dict[str, np.ndarray]:
    """B0, B1 (alpha fit in-fold), B2 (NaN where no line) on the same outer folds."""
    seasons = sorted(int(s) for s in seasons)
    idx = ctx.gs.idx_for(seasons)
    gs = ctx.gs
    b1 = np.empty(len(idx))
    alphas = {}
    for s in seasons:
        tr = gs.idx_for([x for x in seasons if x != s])
        ev = gs.idx_for([s])
        m = SeedBaseline().fit(gs.seed_diff[tr], gs.y[tr])
        alphas[s] = m.alpha
        b1[np.searchsorted(idx, ev)] = m.predict_proba(gs.seed_diff[ev])
    return {"B0": np.full(len(idx), 0.5), "B1": b1, "B2": gs.market_p[idx].copy(),
            "_b1_alpha_by_fold": alphas}


# --------------------------------------------------------------------------------------
# Selection (TDD §7.4)
# --------------------------------------------------------------------------------------
def select_model(losses: dict[str, np.ndarray], seasons_of_games: np.ndarray, order: list[str],
                 B: int, seed: int, level: float) -> dict:
    """1) lowest outer log loss wins; 2) if the season-block CI of (best - simpler) includes 0
    for a simpler model, take the SIMPLEST such model."""
    means = {k: float(v.mean()) for k, v in losses.items()}
    best = min(order, key=lambda k: (round(means[k], 15), order.index(k)))
    chosen, comparisons = best, []
    for simpler in order[: order.index(best)]:
        ci = diff_ci(losses[best], losses[simpler], seasons_of_games, B, rng_seed(seed, "select", best, simpler), level)
        includes = not ci["excludes_zero"]
        comparisons.append({"best": best, "simpler": simpler, "diff": ci, "ci_includes_zero": includes})
        if includes and chosen == best:
            chosen = simpler
    return {"log_loss": means, "best": best, "chosen": chosen, "comparisons": comparisons,
            "rule": "lowest outer-LOSO log loss; if the 90% season-block CI of the difference to a "
                    "simpler model includes 0, the simplest such model is chosen (TDD §7.4)"}


# --------------------------------------------------------------------------------------
# Default specs from config
# --------------------------------------------------------------------------------------
def default_spec_and_grid(cfg: Config, model: str) -> tuple[ModelSpec, dict]:
    d = cfg.models["defaults"][model]
    flags = cfg.models.get("flags", {})
    comps = d.get("components")
    spec = ModelSpec(model, tuple(comps) if comps else None,
                     bool(flags.get("rest_bye", False)),
                     bool(flags.get("sigma_loo", False)) and model == "M2")
    grid = cfg.default_grid()
    grid["gamma0"] = [d.get("gamma0", "1x")]
    grid["lambda_gamma"] = [float(d["lambda_gamma"])]
    return spec, grid


def make_context(cfg: Config, gs: GameSet, scores: pd.DataFrame, enforce_dev: bool = True) -> CVContext:
    return CVContext(gs, scores, dict(cfg.models["gamma0_base"]), cfg.season_min_pool,
                     tuple(cfg.holdout_seasons) if enforce_dev else ())


def run_spec(ctx: CVContext, spec: ModelSpec, grid: dict, seasons) -> tuple[CVResult, HParams, float]:
    """Nested LOSO for one spec + final hyperparameters by plain LOSO on all `seasons`."""
    norms, notes = eligible_norms(grid["norm"], ctx.scores, seasons, ctx.min_pool)
    hps = expand_grid(spec, grid, norms)
    res = nested_loso(ctx, spec, hps, seasons, notes)
    final, losses = select_hparams(ctx, spec, hps, seasons)
    return res, final, float(losses.min())


def is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
