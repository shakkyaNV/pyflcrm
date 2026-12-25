"""The simulation design of Kong et al. (2018), Section 3.

`design="as_run"`` follows the script from the authors. Set as default;
``design="as_printed"`` reproduces what the original author presents on paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fpca import trapezoid_weights

GAMMA = np.full(4, 0.2)


@dataclass(frozen=True)
class Simulated:
    s: np.ndarray
    W: np.ndarray  # curves as observed, with noise
    X: np.ndarray  # the true curves
    Z: np.ndarray
    time: np.ndarray
    event: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray


def true_beta(s, c1=1.0, c2=1.0, design="as_run"):
    """Coefficient function; c1 = c2 = 0 gives the null."""
    printed = _is_printed(design)
    p = np.pi * np.asarray(s, dtype=float)
    waves = np.sin(p) - np.cos(p) + np.sin(3 * p / (10 if printed else 1)) - np.cos(3 * p)
    for k, scale in ((5, 9), (7, 16), (9, 25)):
        waves = waves + (np.sin(k * p) - np.cos(k * p)) / scale
    width = 1.0 if printed else 0.3
    bump = np.exp(-0.5 * ((np.asarray(s) - 0.5) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    return 0.3 * (c1 * waves + c2 * bump)


def _is_printed(design):
    if design not in ("as_run", "as_printed"):
        raise ValueError("design must be 'as_run' or 'as_printed'")
    return design == "as_printed"


def simulate(n, censoring=0.1, c1=1.0, c2=1.0, seed=None, design="as_run"):
    """Dataset with exponential failure times and uniform censoring."""
    if not 0 <= censoring < 1:
        raise ValueError("censoring must lie in [0, 1)")
    printed = _is_printed(design)
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 101)

    j = np.arange(1, 11)
    sd = 1 / j if printed else 1 / np.maximum(j - 1, 1)
    # Scalars are AR(1) with rho = 0.5
    lag = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    cov = np.diag(np.concatenate([np.ones(4), sd**2]))
    cov[:4, :4] = 0.5**lag
    cov[4, :4] = cov[:4, 4] = 0.1
    if not printed:
        cov[0, 4:8] = cov[4:8, 0] = 0.1
    joint = rng.multivariate_normal(np.zeros(14), cov, size=n)
    Z, sines = joint[:, :4], joint[:, 4:]
    cosines = rng.normal(size=(n, 10)) * sd
    angle = (2 if printed else 1) * np.pi * np.outer(2 * j - 1, s)
    if not printed:
        sines, cosines = np.sqrt(2) * sines, np.sqrt(2) * cosines
    X = rng.normal(size=(n, 1)) + rng.normal(size=(n, 1)) * s
    X = X + sines @ np.sin(angle) + cosines @ np.cos(angle)
    W = X + rng.normal(scale=np.sqrt(0.5), size=X.shape)

    beta = true_beta(s, c1, c2, design)
    rate = np.exp(X @ (trapezoid_weights(s) * beta) + Z @ GAMMA)
    failure = rng.exponential(1 / rate)
    u = rng.uniform(size=n)
    limit = _censoring_limit(failure, u, censoring)
    return Simulated(
        s=s,
        W=W,
        X=X,
        Z=Z,
        time=np.minimum(failure, u * limit),
        event=failure <= u * limit,
        beta=beta,
        gamma=GAMMA.copy(),
    )


def _censoring_limit(failure, u, target):
    """Upper end c0 of the uniform censoring to reprodue the wanted rate"""
    if target == 0:
        return np.inf
    # subject i is censored when c0 < failure_i / u_i
    return np.quantile(failure / u, 1 - target)
