"""Rerun part of the simulation study in Kong et al. (2018).

    python scripts/reproduce_kong.py estimation --reps 100
    python scripts/reproduce_kong.py type1 --reps 2000

"estimation" reproduced Table 2 (n = 200, 10% censoring)
"type1" reproduce Table 3 [first row]. The published values are printed next to the script values.

Add --design as_printed to use the formulas in the paper's published text.
"""

import argparse

import numpy as np

from pyflcrm import (
    FLCRM,
    FPCA,
    concordance_index,
    local_linear_smooth,
    score_test,
    trapezoid_weights,
)
from pyflcrm.simulate import simulate

# number of FPCs: (relative error of beta, relative error of gamma, concordance)
TABLE_2 = {
    1: (0.22, 0.24, 0.731),
    4: (0.09, 0.26, 0.738),
    7: (0.46, 0.28, 0.736),
    10: (1.42, 0.29, 0.733),
    "aic": (0.28, 0.26, 0.737),
}


def estimation(reps, seed, design):
    results = {k: [] for k in TABLE_2}
    picked = []
    for i in range(reps):
        d = simulate(200, 0.1, seed=(seed, i), design=design)
        new = simulate(200, 0.1, seed=(seed, i, 1), design=design)
        w = trapezoid_weights(d.s)
        X, h = local_linear_smooth(d.W, d.s)
        X_new, _ = local_linear_smooth(new.W, d.s, h)
        for k in TABLE_2:
            model = FLCRM(k).fit(X, d.time, d.event, d.Z, w)
            miss = model.coefficient_function() - d.beta
            results[k].append(
                (
                    w @ miss**2 / (w @ d.beta**2),
                    ((model.scalar_coef_ - d.gamma) ** 2).sum() / (d.gamma**2).sum(),
                    concordance_index(new.time, new.event, model.predict_risk(X_new, new.Z)),
                )
            )
            if k == "aic":
                picked.append(model.n_components_["x"])
    print("FPCs   beta error (paper)     gamma error (paper)    concordance (paper)")
    for k, rows in results.items():
        mean = np.mean(rows, axis=0)
        se = np.std(rows, axis=0, ddof=1) / np.sqrt(reps)
        cells = [f"{m:.3f} +/- {e:.3f} ({p})" for m, e, p in zip(mean, se, TABLE_2[k])]
        print(f"{k!s:>4}  ", "  ".join(cells))
    print(f"mean number of FPCs picked by AIC: {np.mean(picked):.2f} (3.68)")
    limits(seed, design)


def limits(seed, design):
    """Best values any truncated-FPCA fit can attain for this design"""
    d = simulate(4000, 0.1, seed=(seed, 0, 2), design=design)
    w = trapezoid_weights(d.s)
    best = concordance_index(d.time, d.event, d.X @ (w * d.beta) + d.Z @ d.gamma)
    print(f"limit on concordance, from the true risk score: {best:.3f}")
    explained = ((d.beta * w) @ FPCA(w).fit(d.X).eigenfunctions_.T) ** 2 / (w @ d.beta**2)
    floor = 1 - explained.cumsum()
    print("limit on beta error:", ", ".join(f"{r} FPCs {floor[r - 1]:.2f}" for r in (1, 4, 7, 10)))


def type1(reps, seed, design):
    reject = 0
    for i in range(reps):
        d = simulate(200, 0.1, c1=0, c2=0, seed=(seed, i), design=design)
        X, _ = local_linear_smooth(d.W, d.s)
        test = score_test(X, d.time, d.event, d.Z, weights=trapezoid_weights(d.s))
        reject += test.pvalue < 0.05
    rate = reject / reps
    se = np.sqrt(rate * (1 - rate) / reps)
    print(f"type I error at 5%: {rate:.4f} +/- {se:.4f} (paper: 0.059)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("study", choices=["estimation", "type1"])
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--design", choices=["as_run", "as_printed"], default="as_run")
    args = parser.parse_args()
    {"estimation": estimation, "type1": type1}[args.study](args.reps, args.seed, args.design)
