"""Baselines (TDD §9).

B0  coin flip:  p = 0.5  (log loss ln 2)
B1  seed:       p = sigma(alpha * (seed_B - seed_A)), alpha fit in-fold by (near-)unpenalised MLE
B2  market:     de-vigged closing moneyline, p_A = q_A / (q_A + q_B). No fitting; evaluated
                only on games that have a line, with coverage reported.
"""
from __future__ import annotations

import numpy as np

from .models import LogisticModel

B1_RIDGE = 1e-8   # numerical guard only; B1 is effectively unpenalised


def american_to_implied(ml: float) -> float:
    """Implied probability of an American moneyline, vig included.
    -150 -> 150/250 = 0.6 ; +130 -> 100/230 = 0.4348."""
    ml = float(ml)
    if abs(ml) < 100:
        raise ValueError(f"American odds must satisfy |ml| >= 100, got {ml}")
    return -ml / (-ml + 100.0) if ml < 0 else 100.0 / (ml + 100.0)


def devig(ml_1: float, ml_2: float) -> float:
    """Proportional (multiplicative) de-vig, exactly as specified in TDD §9."""
    q1, q2 = american_to_implied(ml_1), american_to_implied(ml_2)
    return q1 / (q1 + q2)


class SeedBaseline:
    """B1. Same oriented, mirrored rows as the models (each game weight 1 in total), no decay."""

    def __init__(self):
        self.alpha: float | None = None

    def fit(self, seed_diff: np.ndarray, y: np.ndarray) -> "SeedBaseline":
        sd = np.asarray(seed_diff, float)
        y = np.asarray(y, float)
        X = np.concatenate([sd, -sd])[:, None]
        yy = np.concatenate([y, 1 - y])
        w = np.full(len(yy), 0.5)
        m = LogisticModel(lam=B1_RIDGE, lambda_gamma=1.0, gamma0=0.0)
        m.fit(X, np.zeros(len(yy)), yy, w=w)
        self.alpha = float(m.beta[0])
        return self

    def predict_proba(self, seed_diff: np.ndarray) -> np.ndarray:
        from scipy.special import expit
        return expit(self.alpha * np.asarray(seed_diff, float))
