"""Metrics and uncertainty for evaluation (TDD §9).

Per-game metrics are computed in one orientation (team_1 as A). With mirrored rows the
loss of the two orientations is identical, so this equals the weighted two-row loss.

Deltas between models/baselines use a SEASON-BLOCK bootstrap over out-of-fold per-game
losses: resample seasons with replacement and take the pooled per-game mean. That keeps the
within-season dependence (shared teams and index scale), as TDD §9 requires.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

EPS = 1e-12


def log_loss_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def summarize(p: np.ndarray, y: np.ndarray) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return {"n": 0, "log_loss": float("nan"), "brier": float("nan"), "accuracy": float("nan")}
    return {
        "n": int(len(p)),
        "log_loss": float(log_loss_vec(p, y).mean()),
        "brier": float(brier_vec(p, y).mean()),
        # accuracy is reported, never used for decisions (TDD §9); p == 0.5 counts as half
        "accuracy": float(np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == (y == 1)))),
    }


def _season_sums(values: np.ndarray, seasons: np.ndarray):
    uniq, inv = np.unique(seasons, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    return uniq, sums, counts


def season_block_means(values: np.ndarray, seasons: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """B bootstrap replicates of the pooled per-game mean, resampling whole seasons."""
    _, sums, counts = _season_sums(np.asarray(values, float), np.asarray(seasons))
    k = len(sums)
    draw = rng.integers(0, k, size=(B, k))
    return sums[draw].sum(1) / counts[draw].sum(1)


def diff_ci(loss_a: np.ndarray, loss_b: np.ndarray, seasons: np.ndarray, B: int, seed,
            level: float = 0.90) -> dict:
    """Mean of (loss_a - loss_b) with a season-block percentile CI. Negative = a is better."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    rng = np.random.default_rng(seed)
    reps = season_block_means(d, seasons, B, rng)
    a = (1 - level) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "level": level, "B": B,
            "excludes_zero": bool(hi < 0 or lo > 0), "n": int(len(d)),
            "n_seasons": int(len(np.unique(seasons)))}


def stratified_game_ci(values: np.ndarray, strata: np.ndarray, B: int, seed, level: float = 0.90) -> dict:
    """Holdout CI (TDD §7.5): resample GAMES within each holdout season (only 3 seasons exist)."""
    values, strata = np.asarray(values, float), np.asarray(strata)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    reps = np.zeros(B)
    total = sum(len(g) for g in groups)
    for g in groups:
        draw = rng.integers(0, len(g), size=(B, len(g)))
        reps += values[g][draw].sum(1)
    reps /= total
    a = (1 - level) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "level": level, "B": B,
            "excludes_zero": bool(hi < 0 or lo > 0), "n": int(len(values))}


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------
def favorite_orientation(p: np.ndarray, y: np.ndarray):
    """Re-orient each game so A is the predicted favourite (p >= 0.5). With mirrored data the
    two halves of a [0, 1] reliability diagram carry the same information. Folding them gives
    5 usable bins on [0.5, 1] at n ~ 35."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    flip = p < 0.5
    return np.where(flip, 1 - p, p), np.where(flip, 1 - y, y)


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 5, band_draws: int = 10000,
                      level: float = 0.90, seed=0) -> list[dict]:
    """Binned observed vs predicted favourite win rate, with consistency bands: the range of
    observed frequencies expected IF the forecasts were calibrated, by resampling outcomes
    y* ~ Bernoulli(p) (Bröcker & Smith 2007, Weather and Forecasting 22:651-661)."""
    pf, yf = favorite_orientation(p, y)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_bins):
        lo_e, hi_e = edges[i], edges[i + 1]
        mask = (pf >= lo_e) & ((pf < hi_e) if i < n_bins - 1 else (pf <= hi_e))
        n = int(mask.sum())
        row = {"bin_lo": float(lo_e), "bin_hi": float(hi_e), "n": n}
        if n:
            pb = pf[mask]
            sims = (rng.random((band_draws, n)) < pb).mean(1)
            a = (1 - level) / 2
            band_lo, band_hi = np.quantile(sims, [a, 1 - a])
            obs = float(yf[mask].mean())
            row.update({"mean_pred": float(pb.mean()), "observed": obs,
                        "band_lo": float(band_lo), "band_hi": float(band_hi),
                        "within_band": bool(band_lo - 1e-12 <= obs <= band_hi + 1e-12)})
        rows.append(row)
    return rows


def calibration_slope(p: np.ndarray, y: np.ndarray) -> float:
    """Slope b of P(y) = sigma(b * logit(p)) on mirrored data (intercept is 0 by symmetry).
    b < 1: predictions too extreme (overconfident); b > 1: too timid. Fitted by Newton."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    x = logit(p)
    y = np.asarray(y, float)
    x2, y2 = np.concatenate([x, -x]), np.concatenate([y, 1 - y])
    if np.allclose(x2, 0):
        return float("nan")
    b = 1.0
    for _ in range(100):
        q = expit(b * x2)
        g = float(x2 @ (q - y2))
        H = float((x2 * x2) @ (q * (1 - q)))
        if H <= 0:
            break
        step = g / H
        b -= step
        if abs(step) < 1e-12:
            break
        if abs(b) > 1e6:  # separable: slope diverges
            return float("inf")
    return float(b)


def calibration_slope_ci(p, y, seasons, B: int, seed, level: float = 0.90) -> dict:
    p, y, seasons = np.asarray(p, float), np.asarray(y, float), np.asarray(seasons)
    rng = np.random.default_rng(seed)
    uniq = np.unique(seasons)
    idx_by = [np.flatnonzero(seasons == s) for s in uniq]
    reps = []
    for _ in range(B):
        pick = np.concatenate([idx_by[j] for j in rng.integers(0, len(uniq), len(uniq))])
        reps.append(calibration_slope(p[pick], y[pick]))
    reps = np.array([r for r in reps if np.isfinite(r)])
    a = (1 - level) / 2
    lo, hi = (np.quantile(reps, [a, 1 - a]) if len(reps) else (np.nan, np.nan))
    return {"slope": calibration_slope(p, y), "lo": float(lo), "hi": float(hi), "level": level,
            "B_finite": int(len(reps))}
