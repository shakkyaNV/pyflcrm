"""Cox partial likelihood with Efron or Breslow ties, fitted by Newton-Raphson."""

from __future__ import annotations

import warnings

import numpy as np


class ConvergenceWarning(UserWarning):
    """The partial likelihood failed to reach a proper maximum."""


class PartialLikelihood:
    """Efficiently compute the log partial likelihood,
    score and information for a Cox model given coefficient.
    (Some quantities are precomputed, even for subsequent
    calls with different values of coef are relatively inexpensive."""

    def __init__(self, X, time, event, ties="efron"):
        if ties not in ("efron", "breslow"):
            raise ValueError("ties must be 'efron' or 'breslow'")
        time, event = check_survival(time, event)
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) != len(time):
            raise ValueError("X must be 2-D with one row per subject")
        if not np.isfinite(X).all():
            raise ValueError("covariates contain NaN or infinite values")

        order = np.argsort(time, kind="stable")
        self.X = X[order]
        self.event = event[order]
        self.times, self.start, self.group = np.unique(
            time[order], return_index=True, return_inverse=True
        )
        self.deaths = np.bincount(self.group[self.event], minlength=len(self.times))
        # One row per death. frac is the share of the tied deaths that Efron's
        # approximation is taken out from teh risk set; Breslow method does not remove any.
        self.row = np.repeat(np.arange(len(self.times)), self.deaths)
        first = np.cumsum(self.deaths) - self.deaths
        self.frac = (np.arange(len(self.row)) - first[self.row]) / self.deaths[self.row]
        if ties == "breslow":
            self.frac = np.zeros_like(self.frac)

    def _at_risk(self, values):
        """Sum over subjects still under observation at each distinct time."""
        return np.add.reduceat(values, self.start)[::-1].cumsum(axis=0)[::-1]

    def evaluate(self, beta):
        """Return (log likelihood, score vector, information matrix)."""
        X, event = self.X, self.event
        eta = X @ np.asarray(beta, dtype=float)
        eta = eta - eta.max()  # cancels in the likelihood (avoids overflow in exp)
        risk = np.exp(eta)
        dead = risk * event

        f = self.frac
        denom = self._at_risk(risk)[self.row]
        denom = denom - f * np.add.reduceat(dead, self.start)[self.row]
        rx = self._at_risk(risk[:, None] * X)[self.row]
        rx = rx - f[:, None] * np.add.reduceat(dead[:, None] * X, self.start)[self.row]
        means = rx / denom[:, None]

        # Hazard accumulated by each subject.
        # pxp matrix computation is avoided by swapping the order of summation
        n_times = len(self.times)
        jumps = np.bincount(self.row, 1 / denom, n_times)
        tied = np.bincount(self.row, f / denom, n_times)
        cumulative = jumps.cumsum()[self.group] - event * tied[self.group]
        expected = risk * cumulative

        loglik = eta[event].sum() - np.log(denom).sum()
        score = X.T @ (event - expected)
        info = X.T @ (expected[:, None] * X) - means.T @ means
        return loglik, score, info

    def baseline_hazard(self, beta):
        """Cumulative baseline hazard at each distinct death time"""
        risk = np.exp(self.X @ beta)
        jumps = self.deaths / self._at_risk(risk)
        died = self.deaths > 0
        return self.times[died], jumps.cumsum()[died]


class CoxPH:
    """Cox proportional hazards model.

    Attributes set by :meth:`fit`: ``coef_``, ``covariance_``, ``se_``,
    ``loglik_``, ``loglik_null_``, ``converged_``, ``means_``,
    ``baseline_times_`` and ``baseline_cumhaz_``.
    h_0 is the baseline hazard: belongs to a subject whose covariates are at their repsective means.
    """

    def __init__(self, ties="efron", max_iter=50, tol=1e-9):
        self.ties = ties
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, time, event):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        means = X.mean(axis=0)
        scale = X.std(axis=0)
        # relative to the size of the column, (since a column can be constant)
        # out of std() as rounding noise instead of an exact zero
        if (scale <= 1e-12 * np.maximum(np.abs(X).max(axis=0, initial=0), 1e-300)).any():
            raise ValueError("a covariate is constant")

        # FPC scores can differ by orders of magnitude, so standard units are used.
        pl = PartialLikelihood((X - means) / scale, time, event, self.ties)
        beta = np.zeros(X.shape[1])
        loglik, score, info = pl.evaluate(beta)
        self.loglik_null_ = float(loglik)
        self.converged_ = X.shape[1] == 0

        for _ in range(self.max_iter):
            if self.converged_:
                break
            step = _solve(info, score)
            for _ in range(30):
                trial = pl.evaluate(beta + step)
                if np.isfinite(trial[0]) and trial[0] >= loglik - 1e-12 * abs(loglik):
                    break
                step = step / 2
            else:
                break
            gain = trial[0] - loglik
            beta = beta + step
            loglik, score, info = trial
            self.converged_ = bool(
                abs(gain) <= self.tol * (abs(loglik) + self.tol) and np.abs(step).max() < 1e-4
            )
        # Very Large Standardized effects imply
        # some covariate can separate the deaths perfectly.
        # Near infinite(ly growing) likelihood
        if beta.size and np.abs(beta).max() > 20:
            self.converged_ = False
        if not self.converged_:
            warnings.warn(
                "Cox fit did not converge; there may be too many covariates for "
                "the number of events, or one that separates them perfectly",
                ConvergenceWarning,
                stacklevel=2,
            )

        self.means_ = means
        self.coef_ = beta / scale
        self.covariance_ = _solve(info, np.eye(len(beta))) / np.outer(scale, scale)
        self.se_ = np.sqrt(np.diag(self.covariance_))
        self.loglik_ = float(loglik)
        self.baseline_times_, self.baseline_cumhaz_ = pl.baseline_hazard(beta)
        return self

    def predict_risk(self, X):
        """Linear predictor relative to an average subject. Lower is better."""
        return (np.asarray(X, dtype=float) - self.means_) @ self.coef_

    def predict_survival(self, X, times):
        """Survival probabilities, shape (n_subjects, n_times)."""
        idx = np.searchsorted(self.baseline_times_, np.atleast_1d(times), side="right")
        cumhaz = np.concatenate([[0.0], self.baseline_cumhaz_])[idx]
        return np.exp(-np.exp(self.predict_risk(X))[:, None] * cumhaz)


def _solve(info, rhs):
    if len(info) and np.linalg.cond(info) > 1e13:
        raise np.linalg.LinAlgError(
            "information matrix is singular; covariates may be collinear, or there "
            "are too many (FPC scores included) for the number of events"
        )
    return np.linalg.solve(info, rhs)


def check_survival(time, event):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event)
    if time.ndim != 1 or event.shape != time.shape:
        raise ValueError("time and event must be 1-D and the same length")
    if not np.isfinite(time).all() or (time < 0).any():
        raise ValueError("times must be finite and non-negative")
    if not np.isin(event, (0, 1)).all():
        raise ValueError("event must be 0/1 or boolean")
    event = event.astype(bool)
    if not event.any():
        raise ValueError("no events observed")
    return time, event
