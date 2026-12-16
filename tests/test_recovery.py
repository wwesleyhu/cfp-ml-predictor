"""TDD §11 Recovery: on synthetic data generated with known beta and gamma (n = 52 games, 12
seasons), the bootstrap CIs contain the TRUE parameters in >= 85% of replications.

Interval under test: the few-cluster-corrected season-block bootstrap interval that the code ships
for parameters (`cfbm.bootstrap.small_g_interval`, docs/decisions.md D22):

    theta_hat -/+ t_{G-1, 0.95} * sqrt(G/(G-1)) * SD_boot        (nominal 90%)

Why not the plain 5th-95th percentile interval: with G = 12 clusters it under-covers. Measured
with these generators at R = 400, B = 300 it covered beta 0.81 (M0) and 0.83 (M2). The causes
were diagnosed rather than tuned away:
  * M0: the small-sample logistic MLE is biased away from zero (+9% here); a percentile
    interval inherits that bias instead of correcting it (misses were 13% low vs 5.5% high).
  * M2: the season-block (pairs-cluster) bootstrap SD understates the true sampling SD
    (ratio ~0.91), the few-cluster problem of Cameron & Miller (2015, §VI).
The corrected interval covered 0.93 (M0) and 0.88 (M2) in the same run.

Replication counts were fixed before running the test (R chosen so the binomial SE of the
coverage estimate is <= 0.02); seeds are the ones the first prototype used (simulation seed
1000 + r, bootstrap seed [7, r]) and were not searched over.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from cfbm.bootstrap import season_bootstrap, small_g_interval
from cfbm.cv import CVContext, fit_on
from cfbm.features import make_gameset
from cfbm.models import HParams, ModelSpec

from synth import simulate_all

SEASONS = list(range(2014, 2026))          # 12 seasons: 10 four-team (3 games) + 2 twelve-team (11)
THRESHOLD = 0.85
GAMMA0 = {"logit": 0.25, "points": 2.5}


def _coverage(model: str, R: int, B: int, beta: float, gamma: float, link: str,
              cap: float | None, lambda_gamma: float) -> dict:
    spec = ModelSpec(model)
    hp = HParams(1e-3, math.inf, "raw", cap, 1.0, lambda_gamma)
    hit_b = hit_g = hit_pct = 0
    n_games = set()
    for r in range(R):
        scores, games = simulate_all(1000 + r, beta=beta, gamma=gamma, link=link, seasons=SEASONS,
                                     sigma_pts=14.0)
        gs = make_gameset(scores, games)
        n_games.add(len(gs))
        ctx = CVContext(gs, scores, GAMMA0, 12)
        fit, _ = fit_on(ctx, spec, hp, np.arange(len(gs)), T=max(SEASONS), train_seasons_for_norm=SEASONS)
        boot = season_bootstrap(ctx, spec, hp, SEASONS, B, [7, r])
        assert boot.failures == 0
        assert boot.n_clusters == len(SEASONS)
        b_lo, b_hi = small_g_interval(fit.beta[0], boot.outputs["beta"][:, 0], boot.n_clusters, 0.90)
        g_lo, g_hi = small_g_interval(fit.gamma, boot.outputs["gamma"], boot.n_clusters, 0.90)
        hit_b += b_lo <= beta <= b_hi
        hit_g += g_lo <= gamma <= g_hi
        q05, q95 = np.quantile(boot.outputs["beta"][:, 0], [0.05, 0.95])
        hit_pct += q05 <= beta <= q95
    assert n_games == {52}, n_games
    return {"beta": hit_b / R, "gamma": hit_g / R, "beta_percentile": hit_pct / R}


@pytest.mark.slow
def test_recovery_m0_logit():
    cov = _coverage("M0", R=300, B=200, beta=0.08, gamma=GAMMA0["logit"], link="logit",
                    cap=None, lambda_gamma=8.0)
    msg = f"coverage {cov} (percentile shown for reference only; see module docstring)"
    assert cov["beta"] >= THRESHOLD, msg
    assert cov["gamma"] >= THRESHOLD, msg


@pytest.mark.slow
def test_recovery_m2_margin():
    cov = _coverage("M2", R=400, B=200, beta=0.8, gamma=GAMMA0["points"], link="probit",
                    cap=35.0, lambda_gamma=0.08)
    msg = f"coverage {cov} (percentile shown for reference only; see module docstring)"
    assert cov["beta"] >= THRESHOLD, msg
    assert cov["gamma"] >= THRESHOLD, msg


def test_small_g_interval_formula():
    rng = np.random.default_rng(0)
    draws = rng.normal(2.0, 0.5, size=(500, 3))
    point = np.array([1.0, 2.0, 3.0])
    lo, hi = small_g_interval(point, draws, n_clusters=12, level=0.90)
    se = draws.std(axis=0, ddof=1) * math.sqrt(12 / 11)
    t = stats.t.ppf(0.95, 11)
    np.testing.assert_allclose(lo, point - t * se)
    np.testing.assert_allclose(hi, point + t * se)
    np.testing.assert_allclose((lo + hi) / 2, point)          # symmetric about the full-data fit
    # strictly wider than the uncorrected normal interval
    assert np.all(hi - lo > 2 * stats.norm.ppf(0.95) * draws.std(axis=0, ddof=1))
    with pytest.raises(ValueError):
        small_g_interval(point, draws, n_clusters=1)
    with pytest.raises(ValueError):
        small_g_interval(point, draws, n_clusters=12, level=1.0)
