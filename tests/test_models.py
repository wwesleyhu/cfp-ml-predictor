"""TDD §11: Symmetry, Gradient, M2 closed form; plus baseline arithmetic."""
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from cfbm.baselines import SeedBaseline, american_to_implied, devig
from cfbm.models import HParams, LogisticModel, MarginModel, ModelSpec, make_model

BASE = {"logit": 0.25, "points": 2.5}


def _data(seed=0, n=40, k=2, home_frac=0.2):
    rng = np.random.default_rng(seed)
    X1 = rng.normal(0, 1, (n, k))
    h1 = np.where(rng.random(n) < home_frac, 1.0, 0.0) * rng.choice([-1, 1], n)
    mu = X1 @ np.linspace(0.8, -0.3, k) + 0.3 * h1
    y1 = (rng.random(n) < 1 / (1 + np.exp(-mu))).astype(float)
    m1 = np.rint(mu * 12 + rng.normal(0, 13, n))
    m1[m1 == 0] = 1
    w1 = rng.uniform(0.3, 1.5, n)
    X = np.vstack([X1, -X1])
    return (X, np.r_[h1, -h1], np.r_[y1, 1 - y1], np.r_[m1, -m1], np.r_[w1, w1] / 2,
            np.r_[np.arange(n), np.arange(n)])


ALL_SPECS = [
    (ModelSpec("M0"), HParams(0.1, math.inf, "global", None, 1.0, 8.0)),
    (ModelSpec("M1", ("off_idx", "def_idx")), HParams(0.5, 4, "raw", None, 2.0, 1.0)),
    (ModelSpec("M1", ("off_idx", "def_idx"), rest_bye=True), HParams(0.5, 4, "raw", None, 2.0, 1.0)),
    (ModelSpec("M2"), HParams(0.01, 8, "global", 28.0, 1.0, 0.08)),
    (ModelSpec("M2", ("off_idx", "def_idx"), sigma_loo=True), HParams(1.0, 2, "raw", 21.0, 0.5, 0.5)),
]


@pytest.mark.parametrize("spec,hp", ALL_SPECS, ids=lambda x: getattr(x, "label", ""))
def test_symmetry_every_model(spec, hp):
    k = len(spec.coef_names)
    X, h, y, m, w, g = _data(1, k=k)
    model = make_model(spec, hp, BASE).fit(X, h, y, m, w, groups=g)
    rng = np.random.default_rng(5)
    dX = rng.normal(0, 3, (500, k))
    hh = rng.choice([-1.0, 0.0, 1.0], 500)
    p_ab = model.predict_proba(dX, hh)
    p_ba = model.predict_proba(-dX, -hh)
    assert np.max(np.abs(p_ab + p_ba - 1.0)) < 1e-12


@pytest.mark.parametrize("k", [1, 2, 4])
def test_logistic_gradient_matches_finite_differences(k):
    X, h, y, m, w, g = _data(2, k=k)
    rng = np.random.default_rng(3)
    for _ in range(5):
        theta = rng.normal(0, 0.7, k + 1)
        args = (X, h, y, w, 0.37, 2.1, 0.25)
        _, grad = LogisticModel.objective(theta, *args)
        num = np.empty_like(theta)
        for i in range(len(theta)):
            e = np.zeros_like(theta)
            step = 1e-6 * max(1.0, abs(theta[i]))
            e[i] = step
            num[i] = (LogisticModel.objective(theta + e, *args)[0] - LogisticModel.objective(theta - e, *args)[0]) / (2 * step)
        np.testing.assert_allclose(grad, num, rtol=1e-6, atol=1e-8)


def test_logistic_fit_is_the_minimum():
    X, h, y, m, w, g = _data(4, k=2)
    mod = LogisticModel(0.2, 8.0, 0.25).fit(X, h, y, w=w)
    theta = np.r_[mod.beta, mod.gamma]
    _, grad = LogisticModel.objective(theta, X, h, y, w, 0.2, 8.0, 0.25)
    assert np.max(np.abs(grad)) < 1e-7


@pytest.mark.parametrize("lam,lg,k", [(1e-3, 0.08, 1), (0.5, 0.08, 2), (30.0, 5.0, 3), (100.0, 0.01, 1)])
def test_m2_closed_form_matches_generic_optimizer(lam, lg, k):
    X, h, y, m, w, g = _data(6, k=k)
    mod = MarginModel(lam, lg, 2.5).fit(X, h, y, m, w)

    def f(z):
        return MarginModel.objective(z[:-1], z[-1], X, h, m, w, lam, lg, 2.5)

    best = None
    for start in (np.zeros(k + 2), np.r_[np.ones(k) * 3, 2.5, math.log(5.0)], np.r_[-np.ones(k), 0, math.log(40.0)]):
        start = start.copy()
        if start[-1] == 0:
            start[-1] = math.log(np.std(m))
        r = minimize(f, start, method="L-BFGS-B", options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r
    closed = np.r_[mod.beta, mod.gamma, math.log(mod.sigma_insample)]
    assert f(closed) <= best.fun + 1e-9
    np.testing.assert_allclose(closed, best.x, rtol=1e-5, atol=1e-5)


def test_m2_sigma_loo_matches_brute_force_refits():
    X, h, y, m, w, g = _data(8, k=2, n=25)
    mod = MarginModel(0.3, 0.08, 2.5, sigma_loo=True).fit(X, h, y, m, w, groups=g)
    # Brute force: drop each GAME (both mirrored rows) with the penalty scale held fixed.
    s2 = mod.sigma_insample ** 2  # the fixed point sigma used to scale the penalty
    Z = np.column_stack([X, h])
    m_adj = m - 2.5 * h
    pen = np.r_[0.3, 0.3, 0.08]
    num = 0.0
    for gid in np.unique(g):
        keep = g != gid
        A = (Z[keep].T * w[keep]) @ Z[keep] + 2 * s2 * np.diag(pen)
        theta = np.linalg.solve(A, (Z[keep].T * w[keep]) @ m_adj[keep])
        r = m_adj[~keep] - Z[~keep] @ theta
        num += float(w[~keep] @ (r * r))
    assert mod.sigma_loo_value == pytest.approx(math.sqrt(num / w.sum()), rel=1e-6)
    assert mod.sigma_loo_value > mod.sigma_insample   # LOO undoes in-sample shrinkage of sigma
    assert mod.sigma == mod.sigma_loo_value


def test_gamma_is_pulled_to_prior_without_home_games():
    X, h, y, m, w, g = _data(9, k=1, home_frac=0.0)
    assert np.all(h == 0)
    assert LogisticModel(0.1, 8.0, 0.25).fit(X, h, y, w=w).gamma == pytest.approx(0.25, abs=1e-8)
    assert MarginModel(0.1, 0.08, 2.5).fit(X, h, y, m, w).gamma == pytest.approx(2.5, abs=1e-8)


def test_devig_and_implied():
    assert american_to_implied(-150) == pytest.approx(0.6)
    assert american_to_implied(130) == pytest.approx(100 / 230)
    p = devig(-150, 130)
    assert p == pytest.approx(0.6 / (0.6 + 100 / 230))
    assert devig(-150, 130) + devig(130, -150) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        american_to_implied(50)


def test_seed_baseline_sign():
    sd = np.array([3, 1, 2, 3, 1, 2, 5, 7], float)
    y = np.array([1, 1, 1, 1, 0, 1, 1, 1], float)  # better seed mostly wins
    b = SeedBaseline().fit(sd, y)
    assert b.alpha > 0
    np.testing.assert_allclose(b.predict_proba(sd) + b.predict_proba(-sd), 1.0, atol=1e-12)


def test_spec_validation():
    with pytest.raises(ValueError):
        ModelSpec("M0", ("off_idx",))
    with pytest.raises(ValueError):
        ModelSpec("M1")
    with pytest.raises(ValueError):
        ModelSpec("M1", ("off_idx",), sigma_loo=True)
    assert ModelSpec.from_dict(ModelSpec("M2", ("a", "b"), True, True).to_dict()) == ModelSpec("M2", ("a", "b"), True, True)
    hp = HParams(0.1, math.inf, "global", 28.0, 0.5, 0.08)
    assert HParams.from_dict(hp.to_dict()) == hp
