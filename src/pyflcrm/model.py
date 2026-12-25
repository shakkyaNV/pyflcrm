"""The functional linear Cox regression model and its score test."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .cox import ConvergenceWarning, CoxPH, PartialLikelihood, _solve, check_survival
from .fpca import FPCA


class FLCRM:
    """Functional linear Cox regression by truncated FPCA.

    The hazard is ``h0(t) exp(Z' gamma + sum_k int X_k(s) beta_k(s) ds)``. Each
    functional predictor X_k is replaced by its leading FPC scores and the
    result is fitted as an ordinary Cox model at the end.

    Parameters
    ----------
    n_components : "aic", "pve", int or dict
        "aic" searches every combination of component counts, zero included,
        and keeps the one minimising ``2 * (number of FPCs) - 2 * loglik``.
        "pve" takes `n` many components to explain ``pve`` of the variance.

    max_components : int
        Largest count tried per predictor under "aic".
    pve : float
    ties : {"efron", "breslow"}

    Attributes
    ----------
    n_components_ : dict of name to count
    cox_ : the fitted CoxPH. Scalar covariates come first, then the FPC scores.
    fpca_ : dict of name to fitted FPCA
    aic_ : float
    aic_path_ : dict of count tuples to AIC, only under "aic"
    """

    def __init__(self, n_components="aic", max_components=10, pve=0.85, ties="efron"):
        self.n_components = n_components
        self.max_components = max_components
        self.pve = pve
        self.ties = ties

    def fit(self, functional, time, event, scalars=None, weights=None):
        """Fit the model.

        Parameters
        ----------
        functional : array or dict of name to array
            First axis is taken as the subjects. Surfaces can be
            passed as (n, rows, cols).
        time, event : arrays (n,)
        scalars : array (n, p), optional
            Ordinary Scalar covariates (selection does not apply).
        weights : array or dict of name to array, optional
            Quadrature weights, for example ``grid.weights`` or
            ``trapezoid_weights(s)``. Default is '1/m' at evenly spaced points.
        """
        time, event = check_survival(time, event)
        functional = _named(functional)
        weights = _named_weights(weights, functional)
        Z = _scalars(scalars, len(time))
        _check_lengths(functional, len(time))

        self.names_ = list(functional)
        self.shapes_ = {k: v.shape[1:] for k, v in functional.items()}
        self.fpca_ = {k: FPCA(weights[k]).fit(v) for k, v in functional.items()}
        scores = {k: self.fpca_[k].transform(v) for k, v in functional.items()}
        self.n_scalars_ = Z.shape[1]
        self.aic_path_ = None

        if isinstance(self.n_components, str) and self.n_components == "aic":
            counts = self._search(scores, Z, time, event)
        else:
            counts = self._fixed_counts(scores)
        self.n_components_ = dict(zip(self.names_, counts))
        self.cox_ = CoxPH(self.ties).fit(_design(Z, scores, counts), time, event)
        self.aic_ = 2 * sum(counts) - 2 * self.cox_.loglik_
        return self

    def _fixed_counts(self, scores):
        choice = self.n_components
        if isinstance(choice, str):
            if choice != "pve":
                raise ValueError("n_components must be 'aic', 'pve', an int or a dict")
            return tuple(self.fpca_[k].n_components_for(self.pve) for k in self.names_)
        if not isinstance(choice, dict):
            choice = dict.fromkeys(self.names_, choice)
        if set(choice) != set(self.names_):
            raise ValueError(f"n_components needs exactly these keys: {self.names_}")
        for k, r in choice.items():
            if not 0 <= r <= scores[k].shape[1]:
                raise ValueError(f"{k!r} allows 0 to {scores[k].shape[1]} components, got {r}")
        return tuple(int(choice[k]) for k in self.names_)

    def _search(self, scores, Z, time, event):
        limits = [min(self.max_components, scores[k].shape[1]) for k in self.names_]
        self.aic_path_ = {}
        for counts in itertools.product(*(range(r + 1) for r in limits)):
            if Z.shape[1] + sum(counts) >= event.sum():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                try:
                    fit = CoxPH(self.ties).fit(_design(Z, scores, counts), time, event)
                except np.linalg.LinAlgError:
                    continue
            if fit.converged_:
                self.aic_path_[counts] = 2 * sum(counts) - 2 * fit.loglik_
        if not self.aic_path_:
            raise ValueError("no combination of components gave a stable Cox fit")
        return min(self.aic_path_, key=self.aic_path_.get)

    @property
    def scalar_coef_(self):
        return self.cox_.coef_[: self.n_scalars_]

    def coefficient_function(self, name=None):
        """Estimated beta(s) on the grid, in the shape the predictor came in."""
        name = self._pick(name)
        start = self.n_scalars_
        for k in self.names_[: self.names_.index(name)]:
            start += self.n_components_[k]
        r = self.n_components_[name]
        beta = self.cox_.coef_[start : start + r] @ self.fpca_[name].eigenfunctions_[:r]
        return beta.reshape(self.shapes_[name])

    def _pick(self, name):
        if name is None:
            if len(self.names_) > 1:
                raise ValueError(f"name one of {self.names_}")
            return self.names_[0]
        if name not in self.names_:
            raise KeyError(name)
        return name

    def _design_for(self, functional, scalars):
        functional = _named(functional)
        if set(functional) != set(self.names_):
            raise ValueError(f"expected functional predictors {self.names_}")
        n = len(functional[self.names_[0]])
        _check_lengths(functional, n)
        for k in self.names_:
            if functional[k].shape[1:] != self.shapes_[k]:
                raise ValueError(
                    f"{k!r} was fitted on a {self.shapes_[k]} grid, got {functional[k].shape[1:]}"
                )
        Z = _scalars(scalars, n)
        if Z.shape[1] != self.n_scalars_:
            raise ValueError(f"expected {self.n_scalars_} scalar covariates")
        scores = {k: self.fpca_[k].transform(functional[k]) for k in self.names_}
        return _design(Z, scores, [self.n_components_[k] for k in self.names_])

    def predict_risk(self, functional, scalars=None):
        """Log hazard relative to the average training subject."""
        return self.cox_.predict_risk(self._design_for(functional, scalars))

    def predict_survival(self, functional, times, scalars=None):
        return self.cox_.predict_survival(self._design_for(functional, scalars), times)

    def summary(self):
        """Coefficient table as a dict(columns)

        The p-values takes n_component as given.
        :func:`score_test` for inference on a functional predictor.
        """
        terms = [f"z{j + 1}" for j in range(self.n_scalars_)]
        for k in self.names_:
            terms += [f"{k}_fpc{j + 1}" for j in range(self.n_components_[k])]
        coef, se = self.cox_.coef_, self.cox_.se_
        z = coef / se
        return {
            "term": terms,
            "coef": coef,
            "hazard_ratio": np.exp(coef),
            "se": se,
            "z": z,
            "p": 2 * stats.norm.sf(np.abs(z)),
        }


@dataclass(frozen=True)
class ScoreTest:
    statistic: float
    df: int
    pvalue: float


def score_test(
    functional, time, event, scalars=None, tested=None, pve=0.85, weights=None, ties="efron"
):
    """Score test that the coefficient function of a predictor is zero.

    Component counts are from the proportion of variance explained (not from AIC)
    (Refer to Kong et al. for more details)

    Parameters
    ----------
    tested : str or list of str, optional
        Functional predictors set to zero under the null. Default is all of
        them. The others stay in the null model along with the scalars.
    """
    time, event = check_survival(time, event)
    functional = _named(functional)
    weights = _named_weights(weights, functional)
    Z = _scalars(scalars, len(time))
    _check_lengths(functional, len(time))
    if tested is None:
        tested = list(functional)
    elif isinstance(tested, str):
        tested = [tested]
    if not tested or not set(tested) <= set(functional):
        raise ValueError(f"tested must name some of {list(functional)}")

    nuisance, target = [Z], []
    for k, X in functional.items():
        fpca = FPCA(weights[k]).fit(X)
        block = fpca.transform(X, fpca.n_components_for(pve))
        (target if k in tested else nuisance).append(block)
    nuisance, target = np.hstack(nuisance), np.hstack(target)

    null = CoxPH(ties).fit(nuisance, time, event)
    # scaling keeps the matrix well conditioned
    scale = np.concatenate([nuisance.std(axis=0), target.std(axis=0)])
    X = np.hstack([nuisance - nuisance.mean(axis=0), target]) / scale
    eta0 = np.concatenate([null.coef_, np.zeros(target.shape[1])]) * scale
    _, score, info = PartialLikelihood(X, time, event, ties).evaluate(eta0)
    statistic = float(score @ _solve(info, score))
    df = target.shape[1]
    return ScoreTest(statistic, df, float(stats.chi2.sf(statistic, df)))


def _design(Z, scores, counts):
    return np.hstack([Z] + [S[:, :r] for S, r in zip(scores.values(), counts)])


def _named(functional):
    if not isinstance(functional, dict):
        functional = {"x": functional}
    if not functional:
        raise ValueError("need at least one functional predictor")
    return {k: np.asarray(v, dtype=float) for k, v in functional.items()}


def _named_weights(weights, functional):
    if not isinstance(weights, dict):
        return dict.fromkeys(functional, weights)
    if set(weights) != set(functional):
        raise ValueError("weights must have the same names as the functional predictors")
    return weights


def _scalars(scalars, n):
    if scalars is None:
        return np.empty((n, 0))
    Z = np.asarray(scalars, dtype=float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    if Z.ndim != 2 or len(Z) != n:
        raise ValueError("scalars must have one row per subject")
    return Z


def _check_lengths(functional, n):
    for k, v in functional.items():
        if v.ndim < 2 or len(v) != n:
            raise ValueError(f"functional predictor {k!r} must have one row per subject")
