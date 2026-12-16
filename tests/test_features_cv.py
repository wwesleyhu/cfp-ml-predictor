"""TDD §11: Orientation, Fold isolation; plus normalization, weights, selection logic."""
import math

import numpy as np
import pandas as pd
import pytest

from cfbm.cv import (CVContext, baseline_oof, expand_grid, fit_on, loso_matrix, nested_loso,
                     select_model)
from cfbm.features import (NormStats, build_model_table, design, features_team1, fit_norm_stats,
                           make_gameset, rest_bye_feature, season_norm_eligible, time_decay_weights,
                           training_weights)
from cfbm.io import SchemaError, assert_no_holdout_seasons
from cfbm.models import HParams, ModelSpec

from synth import simulate_all

BASE = {"logit": 0.25, "points": 2.5}


@pytest.fixture(scope="module")
def synth_set():
    scores, games = simulate_all(11, seasons=[2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024])
    return scores, games, make_gameset(scores, games)


def test_orientation_rows_are_exact_mirrors(dev_bundle):
    t = build_model_table(dev_bundle.scores, dev_bundle.games, "global", 4.0, 28, rest_bye=True)
    a = t[t.orientation == 1].reset_index(drop=True)
    b = t[t.orientation == 2].reset_index(drop=True)
    assert (a.game_id == b.game_id).all() and (a.team_A == b.team_B).all()
    feat = [c for c in t.columns if c.startswith("dx_")] + ["ds", "h", "rb", "m"]
    np.testing.assert_array_equal(a[feat].to_numpy(), -b[feat].to_numpy())
    np.testing.assert_array_equal(a.y.to_numpy(), 1 - b.y.to_numpy())
    np.testing.assert_array_equal(a.w.to_numpy(), b.w.to_numpy())
    # every game counts once: sum of row weights = number of games
    assert t.w.sum() == pytest.approx(len(a))
    assert (t.m.abs() <= 28).all()


def test_fast_path_equals_model_table(dev_bundle):
    s, g = dev_bundle.scores, dev_bundle.games
    gs = make_gameset(s, g)
    norm = fit_norm_stats(s, gs.seasons, "global", gs.columns)
    t = build_model_table(s, g, "global", 8.0, 21, norm_stats=norm)
    idx = np.arange(len(gs))
    d = design(gs, idx, gs.columns, norm, 21, training_weights(gs, idx, 8.0), False)
    cols = [f"dx_{c}" for c in gs.columns[:-1]] + ["ds"]
    # table rows are game-major (all orientation 1 then 2), same as design()
    np.testing.assert_allclose(t[cols].to_numpy(), d.X, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t.w.to_numpy(), d.w)
    np.testing.assert_allclose(t.m.to_numpy(), d.m)


def test_time_decay_weights():
    s = np.array([2014] * 3 + [2023] * 3 + [2024] * 11)
    w = time_decay_weights(s, 2024, 2.0)
    assert w.sum() == pytest.approx(len(s))
    assert w[0] / w[-1] == pytest.approx(0.5 ** 5)
    np.testing.assert_allclose(time_decay_weights(s, 2024, math.inf), 1.0)


def test_global_norm_differences_scale_only(dev_bundle):
    s = dev_bundle.scores
    n = fit_norm_stats(s, [2014, 2016], "global", ["composite"])
    pool = s[s.season.isin([2014, 2016])].composite
    assert n.scale(2014, "composite") == pytest.approx(1 / pool.std(ddof=1))
    assert fit_norm_stats(s, [2014], "raw", ["composite"]).scale(2014, "composite") == 1.0


def test_season_norm_ineligible_without_extra_teams(dev_bundle):
    assert not season_norm_eligible(dev_bundle.scores, [2014, 2024], 12)
    assert season_norm_eligible(dev_bundle.scores, [2024], 12)  # 12-team field alone is enough
    with pytest.raises(ValueError):
        build_model_table(dev_bundle.scores, dev_bundle.games, "season", 4.0, 28)


def test_rest_bye_only_in_12_team_quarterfinals(dev_bundle):
    gs = make_gameset(dev_bundle.scores, dev_bundle.games)
    rounds = gs.games["round"].to_numpy()
    nz = gs.rb != 0
    assert set(rounds[nz]) == {"QF"} and nz.sum() == 4
    assert set(gs.season[nz]) == {2024}


def test_fold_isolation_train_test_disjoint_and_norm_from_train_only(synth_set):
    scores, games, gs = synth_set
    ctx = CVContext(gs, scores, BASE, 12)
    spec = ModelSpec("M0")
    hps = expand_grid(spec, {"lambda": [0.1, 1.0], "half_life": [math.inf], "norm": ["global"],
                             "lambda_gamma": [8.0]}, ["global"])
    res = nested_loso(ctx, spec, hps, gs.seasons)
    for f in res.folds:
        assert f.held_out not in f.train_seasons
        pool = scores[scores.season.isin(f.train_seasons)].composite
        assert f.norm_stats["sd"]["composite"] == pytest.approx(pool.std(ddof=1))
        assert f.held_out not in f.norm_stats["fit_seasons"]
        assert f.T == max(f.train_seasons)


def test_heldout_team_scores_do_not_change_fold_fit(synth_set):
    """Perturb the held-out season's team scores: the model fit for that fold must not move."""
    scores, games, gs = synth_set
    spec, hp = ModelSpec("M0"), HParams(1.0, 4.0, "global", None, 1.0, 8.0)
    held = 2019
    train = [s for s in gs.seasons if s != held]
    m1, _ = fit_on(CVContext(gs, scores, BASE, 12), spec, hp, gs.idx_for(train))
    s2 = scores.copy()
    s2.loc[s2.season == held, "composite"] *= 3.0
    gs2 = make_gameset(s2, games)
    m2, _ = fit_on(CVContext(gs2, s2, BASE, 12), spec, hp, gs2.idx_for(train))
    np.testing.assert_allclose(m1.beta, m2.beta, rtol=0, atol=0)
    assert m1.gamma == m2.gamma


def test_holdout_seasons_rejected_by_cv_and_dev_loaders(synth_set):
    scores, games, _ = synth_set
    s, g = simulate_all(3, seasons=[2015, 2016])
    with pytest.raises(ValueError):
        CVContext(make_gameset(s, g), s, BASE, 12, holdout_seasons=(2015, 2020, 2025))
    with pytest.raises(SchemaError):
        assert_no_holdout_seasons(g, [2015, 2020, 2025], "games")


def test_baseline_b1_fit_in_fold(synth_set):
    scores, games, gs = synth_set
    ctx = CVContext(gs, scores, BASE, 12)
    out = baseline_oof(ctx, gs.seasons)
    assert len(out["_b1_alpha_by_fold"]) == len(gs.seasons)
    assert len(set(round(a, 12) for a in out["_b1_alpha_by_fold"].values())) > 1  # really refit per fold
    np.testing.assert_allclose(out["B0"], 0.5)


def test_selection_prefers_simpler_when_ci_includes_zero():
    rng = np.random.default_rng(0)
    seasons = np.repeat(np.arange(9), 4)
    base = rng.uniform(0.3, 0.8, len(seasons))
    # M0 is worse on average (+0.0076) but alternates ±0.05 by season: the season-block CI of
    # (M1 - M0) straddles 0, so the simpler M0 must be chosen.
    season_shift = 0.002 + 0.05 * (-1.0) ** seasons
    losses = {"M0": base + season_shift, "M1": base, "M2": base + 0.05}
    sel = select_model(losses, seasons, ["M0", "M1", "M2"], 2000, 1, 0.9)
    assert sel["best"] == "M1" and sel["chosen"] == "M0"
    # A clearly better complex model survives the tie-break.
    losses2 = {"M0": base + 0.2, "M1": base + 0.2, "M2": base}
    sel2 = select_model(losses2, seasons, ["M0", "M1", "M2"], 2000, 1, 0.9)
    assert sel2["chosen"] == "M2"


def test_grid_canonical_order_and_season_filter():
    spec = ModelSpec("M2")
    hps = expand_grid(spec, {"lambda": [0.01, 10.0], "half_life": [2, math.inf], "norm": ["global"],
                             "margin_cap": [21, 35], "lambda_gamma": [0.08]}, ["global"])
    assert len(hps) == 8
    assert hps[0].lam == 10.0 and math.isinf(hps[0].half_life)   # most regularised first
