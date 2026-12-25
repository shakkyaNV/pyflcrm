"""Out-of-sample risk scores and the usual summaries of them."""

from __future__ import annotations

import copy

import numpy as np
from scipy import stats

from .cox import check_survival


def concordance_index(time, event, risk):
    """Harrell's C: Higher risk should imply an earlier event.
    Only pairs with (where we know) the event are compared. (Subject with shorter time
    is not censored by have experienced the event). SImilarly if one subject has
    the event at the same time another is censored, the event is taken to come first.
    Two events at the same time are not considered, hence skipped.
    """
    time, event = check_survival(time, event)
    risk = np.asarray(risk, dtype=float)
    if risk.shape != time.shape:
        raise ValueError("risk must have one entry per subject")
    wins = pairs = 0.0
    for i in np.flatnonzero(event):
        later = (time > time[i]) | ((time == time[i]) & ~event)
        pairs += later.sum()
        wins += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    if pairs == 0:
        raise ValueError("no comparable pairs")
    return float(wins / pairs)


def cross_val_risk(
    model, functional, time, event, scalars=None, weights=None, folds=None, seed=None
):
    """K-fold cross validation.

    The mean function, the eigenfunctions and the number of components are all
    re-estimated for every fold.
    ``folds=None`` loocv. ``model`` is the config and is not changed.
    """
    time, event = check_survival(time, event)
    n = len(time)
    folds = n if folds is None else folds
    if not 2 <= folds <= n:
        raise ValueError(f"folds must be between 2 and {n}")
    if not isinstance(functional, dict):
        functional = {"x": functional}
    functional = {k: np.asarray(v, dtype=float) for k, v in functional.items()}
    if weights is not None and not isinstance(weights, dict):
        weights = dict.fromkeys(functional, weights)
    Z = None if scalars is None else np.asarray(scalars, dtype=float)

    risk = np.empty(n)
    for test in np.array_split(np.random.default_rng(seed).permutation(n), folds):
        train = np.setdiff1d(np.arange(n), test)
        fitted = copy.deepcopy(model).fit(
            {k: v[train] for k, v in functional.items()},
            time[train],
            event[train],
            None if Z is None else Z[train],
            weights,
        )
        risk[test] = fitted.predict_risk(
            {k: v[test] for k, v in functional.items()}, None if Z is None else Z[test]
        )
    return risk


def logrank_test(time, event, group):
    """Two-sample log-rank test. Returns (chi-square statistic, p-value)."""
    time, event = check_survival(time, event)
    group = np.asarray(group)
    levels = np.unique(group)
    if group.shape != time.shape or len(levels) != 2:
        raise ValueError("group must label every subject with one of two values")
    first = group == levels[0]
    excess = variance = 0.0
    for t in np.unique(time[event]):
        at_risk = time >= t
        n, n1 = at_risk.sum(), (at_risk & first).sum()
        died = event & (time == t)
        d, d1 = died.sum(), (died & first).sum()
        excess += d1 - d * n1 / n
        if n > 1:
            variance += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if variance == 0:
        raise ValueError("the groups are never at risk together")
    statistic = float(excess**2 / variance)
    return statistic, float(stats.chi2.sf(statistic, 1))
