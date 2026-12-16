"""Season-block bootstrap (TDD §8.4).

Each replicate resamples whole seasons with replacement, refits the chosen model with the
production hyperparameters FIXED, and recomputes everything downstream. Resampling seasons
(not games) keeps the within-season dependence intact: teams and index scale are shared
within a season.

Seasons without a usable game (2020: unscored) carry no information, so the draw is over the
seasons that have >= 1 usable game. See docs/decisions.md D13.

Point estimates always come from the full-data fit. Bootstrap quantiles are reported next to
them, never substituted.

Few-cluster correction for PARAMETER intervals (docs/decisions.md D22). With G ~ 9-12 seasons a
pairs-cluster (season-block) bootstrap understates sampling variance, and the plain percentile
interval also inherits the small-sample bias of the logistic MLE twice. In the TDD §11 recovery
simulation (n = 52 games, G = 12, R = 400) the nominal-90% percentile interval covered the true
beta only ~81% (M0) / ~83% (M2) of the time. Following Cameron & Miller (2015, J. Human
Resources 50(2), §VI: "at a minimum use T(G-1) critical values" and residuals scaled by
sqrt(G/(G-1))), `small_g_interval` uses

    theta_hat -/+ t_{G-1, (1+level)/2} * sqrt(G/(G-1)) * SD_boot(theta*)

which covered 0.93 (M0) / 0.88 (M2) in the same simulation. The probability bands of the bracket
outputs remain the TDD §8.4 percentile quantiles; they are documented as likely narrower than
nominal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import stats

from .cv import CVContext, fit_on
from .models import FitError, HParams, ModelSpec

Evaluate = Callable[[object, object], dict[str, np.ndarray]]


@dataclass
class BootstrapResult:
    B: int
    outputs: dict[str, np.ndarray]          # name -> (B, ...) stacked per-replicate values
    params: list[dict]
    seasons_drawn: list[list[int]]
    failures: int = 0
    n_clusters: int = 0                     # seasons the draw was over (G)
    notes: list[str] = field(default_factory=list)

    def quantiles(self, name: str, qs=(0.05, 0.5, 0.95)) -> np.ndarray:
        return np.quantile(self.outputs[name], qs, axis=0)


def season_bootstrap(ctx: CVContext, spec: ModelSpec, hp: HParams, seasons, B: int, seed,
                     evaluate: Evaluate | None = None) -> BootstrapResult:
    gs = ctx.gs
    usable = [int(s) for s in sorted(set(seasons)) if len(gs.idx_for([s]))]
    if len(usable) < 2:
        raise ValueError("bootstrap needs at least 2 seasons with games")
    rng = np.random.default_rng(seed)
    outs: dict[str, list] = {}
    params, drawn = [], []
    failures = 0
    for _ in range(B):
        pick = sorted(int(s) for s in rng.choice(usable, size=len(usable), replace=True))
        train_idx = np.concatenate([gs.idx_for([s]) for s in pick])
        try:
            model, norm = fit_on(ctx, spec, hp, train_idx, T=max(pick), train_seasons_for_norm=pick)
        except FitError:
            failures += 1
            continue
        drawn.append(pick)
        p = dict(model.params)
        p.pop("n_iter", None)
        params.append(p)
        if evaluate is not None:
            for k, v in evaluate(model, norm).items():
                outs.setdefault(k, []).append(np.asarray(v, float))
    res = BootstrapResult(B - failures, {k: np.stack(v) for k, v in outs.items()}, params, drawn, failures,
                          n_clusters=len(usable))
    res.outputs["beta"] = np.array([p["beta"] for p in params])
    res.outputs["gamma"] = np.array([p["gamma"] for p in params])
    if spec.link == "probit":
        res.outputs["sigma"] = np.array([p["sigma"] for p in params])
    if failures:
        res.notes.append(f"{failures} replicate fits failed and were skipped")
    return res


def small_g_interval(point, draws, n_clusters: int, level: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Few-cluster-corrected bootstrap-SE interval (see module docstring and D22).

    `draws` is (B, ...) replicate values; `point` the full-data estimate with the trailing shape.
    Returns (lo, hi). Symmetric about the point estimate by construction.
    """
    G = int(n_clusters)
    if G < 2:
        raise ValueError("need at least 2 clusters")
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    draws = np.asarray(draws, float)
    point = np.asarray(point, float)
    se = draws.std(axis=0, ddof=1) * np.sqrt(G / (G - 1))
    half = stats.t.ppf(0.5 + level / 2, G - 1) * se
    return point - half, point + half
