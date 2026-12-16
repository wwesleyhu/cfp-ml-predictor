"""Models M0, M1, M2 (TDD §6-7).

All models share the latent gap  mu = beta' dx + gamma * h  with NO intercept, so
P(A beats B) + P(B beats A) = 1 exactly (TDD §6). Ridge on beta (strength lam); gamma gets a
Gaussian penalty lambda_gamma * (gamma - gamma0)^2 centred on a home-field prior (TDD §6.4).

M0/M1 minimise weighted binary cross-entropy (TDD §7.1) with L-BFGS and analytic gradients.
M2 minimises the weighted Gaussian NLL of the capped margin

    L(beta, gamma, sigma) = sum_i w_i [log sigma + (m_i - mu_i)^2 / (2 sigma^2)]
                            + lam ||beta||^2 + lambda_gamma (gamma - gamma0)^2

exactly. For fixed sigma this is weighted ridge with no intercept (closed form, penalty
scaled by 2 sigma^2). For fixed (beta, gamma), sigma^2 = weighted residual variance. Every
fixed point of that pair of conditions is a stationary point of L; tests check it against a
generic optimiser on the same loss (TDD §11 "M2 closed form").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, ndtr

from .config import parse_gamma0_mult

LINKS = {"M0": "logit", "M1": "logit", "M2": "probit"}


class FitError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
# Specifications
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Structural choices (fixed within one CV run)."""
    model: str
    components: tuple[str, ...] | None = None   # None -> composite Δs
    rest_bye: bool = False
    sigma_loo: bool = False

    def __post_init__(self):
        if self.model not in LINKS:
            raise ValueError(f"unknown model {self.model!r}")
        if self.model == "M0" and self.components is not None:
            raise ValueError("M0 is the composite model; it takes no components")
        if self.model == "M1" and not self.components:
            raise ValueError("M1 needs a non-empty component list")
        if self.sigma_loo and self.model != "M2":
            raise ValueError("sigma_loo applies to M2 only")

    @property
    def link(self) -> str:
        return LINKS[self.model]

    @property
    def feature_cols(self) -> list[str]:
        return ["composite"] if self.components is None else list(self.components)

    @property
    def coef_names(self) -> list[str]:
        names = ["ds" if c == "composite" else f"dx_{c}" for c in self.feature_cols]
        return names + (["rb"] if self.rest_bye else [])

    @property
    def label(self) -> str:
        feats = "Δs" if self.components is None else ",".join(self.components)
        flags = "".join([" +rest_bye" if self.rest_bye else "", " +sigma_loo" if self.sigma_loo else ""])
        return f"{self.model}[{feats}]{flags}"

    def to_dict(self) -> dict:
        return {"model": self.model,
                "components": list(self.components) if self.components is not None else None,
                "rest_bye": self.rest_bye, "sigma_loo": self.sigma_loo}

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        comps = d.get("components")
        return cls(d["model"], tuple(comps) if comps is not None else None,
                   bool(d.get("rest_bye", False)), bool(d.get("sigma_loo", False)))


@dataclass(frozen=True)
class HParams:
    """Tunable hyperparameters (one point of the CV grid)."""
    lam: float
    half_life: float
    norm: str
    margin_cap: float | None = None
    gamma0_mult: float = 1.0
    lambda_gamma: float = 8.0

    def gamma0(self, spec: ModelSpec, base: dict) -> float:
        return self.gamma0_mult * float(base["points" if spec.link == "probit" else "logit"])

    def to_dict(self) -> dict:
        return {"lambda": self.lam, "half_life": self.half_life, "norm": self.norm,
                "margin_cap": self.margin_cap, "gamma0": f"{self.gamma0_mult:g}x",
                "lambda_gamma": self.lambda_gamma}

    @classmethod
    def from_dict(cls, d: dict) -> "HParams":
        from .provenance import from_json_float
        cap = d.get("margin_cap")
        return cls(float(d["lambda"]), from_json_float(d["half_life"]), str(d["norm"]),
                   None if cap is None else float(cap), parse_gamma0_mult(d.get("gamma0", 1.0)),
                   float(d["lambda_gamma"]))


# --------------------------------------------------------------------------------------
# M0 / M1: ridge logistic regression without intercept
# --------------------------------------------------------------------------------------
class LogisticModel:
    link = "logit"

    def __init__(self, lam: float, lambda_gamma: float, gamma0: float):
        self.lam, self.lambda_gamma, self.gamma0 = float(lam), float(lambda_gamma), float(gamma0)
        self.beta: np.ndarray | None = None
        self.gamma: float | None = None
        self.n_iter = 0

    @staticmethod
    def objective(theta, X, h, y, w, lam, lambda_gamma, gamma0):
        k = X.shape[1]
        beta, gamma = theta[:k], theta[k]
        mu = X @ beta + gamma * h
        # -[y log s(mu) + (1-y) log s(-mu)] = softplus(mu) - y*mu, computed stably
        f = float(w @ (np.logaddexp(0.0, mu) - y * mu))
        f += lam * float(beta @ beta) + lambda_gamma * (gamma - gamma0) ** 2
        r = w * (expit(mu) - y)
        grad = np.empty_like(theta)
        grad[:k] = X.T @ r + 2.0 * lam * beta
        grad[k] = h @ r + 2.0 * lambda_gamma * (gamma - gamma0)
        return f, grad

    def fit(self, X, h, y, m=None, w=None, groups=None) -> "LogisticModel":
        X = np.asarray(X, float)
        h = np.asarray(h, float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        theta0 = np.zeros(X.shape[1] + 1)
        theta0[-1] = self.gamma0
        args = (X, h, y, w, self.lam, self.lambda_gamma, self.gamma0)
        res = minimize(self.objective, theta0, args=args, jac=True, method="L-BFGS-B",
                       options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 5000})
        theta = res.x
        # Gradient scale grows with feature magnitude (raw Δoff_idx reaches ±40), so judge
        # convergence relative to it. L-BFGS-B may stop on a line-search failure right at the
        # optimum; a few exact Newton steps (convex objective, analytic Hessian) finish the job.
        Z = np.column_stack([X, h])
        scale = max(1.0, float(w.sum()) * float(np.max(np.abs(Z))) if Z.size else 1.0)
        _, g = self.objective(theta, *args)
        if np.max(np.abs(g)) > 1e-10 * scale:
            theta = self._newton_polish(theta, Z, y, w)
            _, g = self.objective(theta, *args)
        if np.max(np.abs(g)) > 1e-7 * scale:
            raise FitError(f"logistic fit did not converge: {res.message} (|grad|={np.max(np.abs(g)):.2e})")
        self.beta, self.gamma, self.n_iter = theta[:-1].copy(), float(theta[-1]), int(res.nit)
        return self

    def _newton_polish(self, theta, Z, y, w, steps: int = 25):
        k = Z.shape[1] - 1
        pen = np.r_[np.full(k, self.lam), self.lambda_gamma]
        args = (Z[:, :k], Z[:, k], y, w, self.lam, self.lambda_gamma, self.gamma0)
        f, g = self.objective(theta, *args)
        for _ in range(steps):
            p = expit(Z @ theta)
            H = (Z.T * (w * p * (1 - p))) @ Z + 2.0 * np.diag(pen)
            step = np.linalg.solve(H, g)
            t = 1.0
            while True:  # backtracking keeps the polish monotone
                f_new, g_new = self.objective(theta - t * step, *args)
                if f_new <= f + 1e-16 * max(1.0, abs(f)) or t < 1e-8:
                    break
                t *= 0.5
            theta, f, g = theta - t * step, f_new, g_new
            if np.max(np.abs(t * step)) < 1e-14 * max(1.0, np.max(np.abs(theta))):
                break
        return theta

    def mu(self, dX, h) -> np.ndarray:
        return np.asarray(dX, float) @ self.beta + self.gamma * np.asarray(h, float)

    def predict_proba(self, dX, h) -> np.ndarray:
        return expit(self.mu(dX, h))

    @property
    def params(self) -> dict:
        return {"beta": self.beta.tolist(), "gamma": self.gamma, "n_iter": self.n_iter}

    def set_params(self, p: dict) -> "LogisticModel":
        self.beta, self.gamma = np.asarray(p["beta"], float), float(p["gamma"])
        return self


# --------------------------------------------------------------------------------------
# M2: Gaussian margin model, probit win probability
# --------------------------------------------------------------------------------------
class MarginModel:
    link = "probit"

    def __init__(self, lam: float, lambda_gamma: float, gamma0: float, sigma_loo: bool = False,
                 tol: float = 1e-13, max_iter: int = 500):
        self.lam, self.lambda_gamma, self.gamma0 = float(lam), float(lambda_gamma), float(gamma0)
        self.sigma_loo = bool(sigma_loo)
        self.tol, self.max_iter = tol, max_iter
        self.beta: np.ndarray | None = None
        self.gamma: float | None = None
        self.sigma: float | None = None
        self.sigma_insample: float | None = None
        self.sigma_loo_value: float | None = None
        self.n_iter = 0

    @staticmethod
    def objective(theta, log_sigma, X, h, m, w, lam, lambda_gamma, gamma0) -> float:
        """The TDD §7.1 M2 loss, used by tests to verify the closed-form fit."""
        k = X.shape[1]
        beta, gamma = theta[:k], theta[k]
        r = m - (X @ beta + gamma * h)
        s2 = math.exp(2 * log_sigma)
        return float(w @ (log_sigma + r * r / (2 * s2))) + lam * float(beta @ beta) \
            + lambda_gamma * (gamma - gamma0) ** 2

    def fit(self, X, h, y=None, m=None, w=None, groups=None) -> "MarginModel":
        if m is None:
            raise ValueError("M2 needs margins")
        X = np.asarray(X, float)
        h = np.asarray(h, float)
        m = np.asarray(m, float)
        w = np.ones(len(m)) if w is None else np.asarray(w, float)
        k = X.shape[1]
        Z = np.column_stack([X, h])
        m_adj = m - self.gamma0 * h               # gamma' = gamma - gamma0 is shrunk to 0
        pen = np.r_[np.full(k, self.lam), self.lambda_gamma]
        ZtW = Z.T * w
        A0, b, W = ZtW @ Z, ZtW @ m_adj, float(w.sum())

        def theta_at(s2: float) -> np.ndarray:
            return np.linalg.solve(A0 + 2.0 * s2 * np.diag(pen), b)

        def rss_mean(s2: float) -> float:
            r = m_adj - Z @ theta_at(s2)
            return float(w @ (r * r)) / W

        s_max = float(w @ (m_adj * m_adj)) / W    # residual variance at theta = 0 (upper bound)
        s2, converged = s_max, False
        for it in range(1, self.max_iter + 1):
            s_new = rss_mean(s2)
            if abs(s_new - s2) <= self.tol * max(s2, 1e-300):
                s2, converged = s_new, True
                break
            s2 = s_new
        self.n_iter = it
        if not converged:
            # Fixed point of s2 = f(s2), with f increasing and bounded by s_max (ridge RSS never
            # exceeds the RSS at theta = 0). Bracket it and root-find.
            g = lambda s: rss_mean(s) - s  # noqa: E731
            lo, hi = 1e-12 * s_max, s_max * (1 + 1e-9)
            s2 = s_max if g(hi) >= 0 else brentq(g, lo, hi, xtol=1e-14 * s_max, rtol=4e-16)
        theta = theta_at(s2)
        r = m_adj - Z @ theta
        self.beta, self.gamma = theta[:k].copy(), float(theta[k] + self.gamma0)
        self.sigma_insample = math.sqrt(max(float(w @ (r * r)) / W, 1e-300))
        self.sigma_loo_value = None
        if self.sigma_loo:
            if groups is None:
                raise ValueError("sigma_loo needs game groups so both mirrored rows are left out")
            A = A0 + 2.0 * s2 * np.diag(pen)
            self.sigma_loo_value = self._group_loo_sigma(Z, w, r, np.linalg.inv(A), np.asarray(groups))
        self.sigma = self.sigma_loo_value if self.sigma_loo else self.sigma_insample
        return self

    @staticmethod
    def _group_loo_sigma(Z, w, r, Ainv, groups) -> float:
        """Leave-one-GAME-out residuals for weighted ridge with the penalty held fixed:
        e_(g) = (I - H_gg)^{-1} e_g, with H_gg = Z_g A^{-1} Z_g' W_g (Sherman-Morrison-Woodbury).
        Both mirrored rows of a game share a group, so the mirror never leaks into its own LOO fit.
        """
        order = np.argsort(groups, kind="stable")
        _, counts = np.unique(groups, return_counts=True)
        num = 0.0
        if np.all(counts == counts[0]):
            s = int(counts[0])
            Zg = Z[order].reshape(-1, s, Z.shape[1])
            wg = w[order].reshape(-1, s)
            eg = r[order].reshape(-1, s)
            H = np.einsum("gip,pq,gjq->gij", Zg, Ainv, Zg) * wg[:, None, :]
            e_loo = np.linalg.solve(np.eye(s)[None] - H, eg[..., None])[..., 0]
            num = float((wg * e_loo * e_loo).sum())
        else:  # irregular groups (not produced by design(), kept for generality)
            start = 0
            for c in counts:
                ix = order[start:start + c]
                start += c
                H = (Z[ix] @ Ainv @ Z[ix].T) * w[ix][None, :]
                e = np.linalg.solve(np.eye(c) - H, r[ix])
                num += float(w[ix] @ (e * e))
        return math.sqrt(num / float(w.sum()))

    def mu(self, dX, h) -> np.ndarray:
        return np.asarray(dX, float) @ self.beta + self.gamma * np.asarray(h, float)

    def predict_proba(self, dX, h) -> np.ndarray:
        return ndtr(self.mu(dX, h) / self.sigma)

    @property
    def params(self) -> dict:
        return {"beta": self.beta.tolist(), "gamma": self.gamma, "sigma": self.sigma,
                "sigma_insample": self.sigma_insample, "sigma_loo": self.sigma_loo_value,
                "n_iter": self.n_iter}

    def set_params(self, p: dict) -> "MarginModel":
        self.beta, self.gamma, self.sigma = np.asarray(p["beta"], float), float(p["gamma"]), float(p["sigma"])
        self.sigma_insample = p.get("sigma_insample")
        self.sigma_loo_value = p.get("sigma_loo")
        return self


def make_model(spec: ModelSpec, hp: HParams, gamma0_base: dict):
    g0 = hp.gamma0(spec, gamma0_base)
    if spec.link == "logit":
        return LogisticModel(hp.lam, hp.lambda_gamma, g0)
    return MarginModel(hp.lam, hp.lambda_gamma, g0, sigma_loo=spec.sigma_loo)


def model_from_params(spec: ModelSpec, hp: HParams, gamma0_base: dict, params: dict):
    return make_model(spec, hp, gamma0_base).set_params(params)
