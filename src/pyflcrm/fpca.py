"""Functional PCA on a fixed grid, and the presmoothing step for noisy curves."""

from __future__ import annotations

import numpy as np


def trapezoid_weights(s):
    """Trapezoid quadrature weights for a sorted 1-D grid ``s``."""
    s = np.asarray(s, dtype=float)
    if s.ndim != 1 or s.size < 2:
        raise ValueError("s must be a 1-D grid with at least two points")
    step = np.diff(s)
    if (step <= 0).any():
        raise ValueError("s must be strictly increasing")
    w = np.zeros_like(s)
    w[:-1] += step / 2
    w[1:] += step / 2
    return w


class FPCA:
    """Karhunen-Loeve decomposition of functions sampled on a common grid.

    The eigenfunctions are orthonormal under the quadrature weights, so
    ``sum_m w_m phi_j(s_m) phi_k(s_m)`` is 1 when j == k and 0 otherwise.
    This bypass the requirment for a fine grid to attain a score approximate
    the integral in the model.

    Attributes set by :meth:`fit`: ``mean_`` (m,), ``eigenfunctions_`` (r, m),
    ``eigenvalues_`` (r,) and ``pve_`` (r,), the cumulative proportion of
    variance explained.
    """

    def __init__(self, weights=None):
        self.weights = weights

    def fit(self, X):
        X = _as_matrix(X)
        n, m = X.shape
        if n < 2:
            raise ValueError("FPCA needs at least two samples")
        if self.weights is None:
            w = np.full(m, 1.0 / m)
        else:
            w = np.asarray(self.weights, dtype=float).ravel()
            if w.size != m:
                raise ValueError(f"got {w.size} weights for {m} grid points")
            if not np.isfinite(w).all() or (w <= 0).any():
                raise ValueError("quadrature weights must be positive and finite")

        self.mean_ = X.mean(axis=0)
        # Eigenproblem of the weighted covariance, through the SVD of the
        # centred data so the m x m covariance is never formed.
        root = np.sqrt(w)
        _, sv, vt = np.linalg.svd((X - self.mean_) * root, full_matrices=False)
        keep = sv > sv[0] * max(n, m) * np.finfo(float).eps if sv[0] > 0 else sv > 0
        if not keep.any():
            raise ValueError("all samples are identical, there is nothing to decompose")
        phi = vt[keep] / root

        # Eigenfunctions are defined up to sign. Make the largest entry positive
        # so refits agree with each other.
        peak = np.abs(phi).argmax(axis=1)
        phi *= np.sign(phi[np.arange(len(phi)), peak])[:, None]

        self.weights_ = w
        self.eigenfunctions_ = phi
        self.eigenvalues_ = sv[keep] ** 2 / (n - 1)
        self.pve_ = np.cumsum(self.eigenvalues_) / self.eigenvalues_.sum()
        return self

    def transform(self, X, n_components=None):
        """FPC scores, shape (n, n_components)."""
        X = _as_matrix(X)
        if X.shape[1] != self.mean_.size:
            raise ValueError(
                f"X has {X.shape[1]} grid points, FPCA was fitted on {self.mean_.size}"
            )
        phi = self.eigenfunctions_[:n_components]
        return ((X - self.mean_) * self.weights_) @ phi.T

    def n_components_for(self, pve):
        """Smallest number of components explaining at least ``pve`` of the variance."""
        if not 0 < pve <= 1:
            raise ValueError("pve must lie in (0, 1]")
        # the small slack stops rounding in the cumulative sum asking for one more
        return int(np.argmax(self.pve_ >= pve - 1e-12)) + 1


def local_linear_smooth(W, s, bandwidth=None):
    """Smooth noisy curves by local linear regression (Step I in Kong et al.).

    Parameters
    ----------
    W : array (n, m)
        One noisy curve per row, all observed on ``s``.
    s : array (m,)
    bandwidth : float, optional
        Gaussian kernel bandwidth. When omitted, one bandwidth shared by all
        curves is picked by generalised cross-validation.

    Returns
    -------
    (X, bandwidth)
    """
    W = _as_matrix(W)
    s = np.asarray(s, dtype=float)
    if s.ndim != 1 or s.size != W.shape[1]:
        raise ValueError("s must have one entry per column of W")
    if bandwidth is not None:
        if bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        return W @ _smoother(s, bandwidth).T, float(bandwidth)

    m = s.size
    best = None
    for h in np.geomspace(np.diff(s).max(), np.ptp(s) / 2, 25):
        L = _smoother(s, h)
        fitted = W @ L.T
        gcv = ((W - fitted) ** 2).sum() / (1 - np.trace(L) / m) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, h, fitted)
    return best[2], float(best[1])


def _smoother(s, h):
    """Rows are the local linear weights in estimating the curve at each s."""
    d = s[None, :] - s[:, None]
    k = np.exp(-0.5 * (d / h) ** 2)
    s0 = k.sum(axis=1, keepdims=True)
    s1 = (k * d).sum(axis=1, keepdims=True)
    s2 = (k * d**2).sum(axis=1, keepdims=True)
    return k * (s2 - s1 * d) / (s0 * s2 - s1**2)


def _as_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim < 2:
        raise ValueError("expected one function per row")
    X = X.reshape(len(X), -1)
    if not np.isfinite(X).all():
        raise ValueError("functional data contains NaN or infinite values")
    return X
