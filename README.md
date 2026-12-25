# pyflcrm

Python Implementation of Functional Linear Cox Regression Model. A cox regression model to evaluate risk with 
scalar and functional covariates: curves, images (E.g. Persistence Images), surfaces or higher dimensional manifolds.
The model: 

```math
h(t) = h_0(t)\, \exp\!\left( Z^\top \gamma + \sum_{k} \int X_k(s)\, \beta_k(s)\, ds \right)
```
Each function $X_k$ is reduced to its leading principal component scores. Each fit can be mapped back to a 
coefficient function $\beta_k(s)$ which can visually show where on the domain the risk exists.

## Install

From a clone of this repository:

```bash
pip install .
```
## Example: Curves

```python
from pyflcrm import FLCRM, local_linear_smooth, score_test, trapezoid_weights
from pyflcrm.simulate import simulate

d = simulate(n=300, censoring=0.3, seed=1)
X, bandwidth = local_linear_smooth(d.W, d.s)  # d.W holds noisy curves, one per row
w = trapezoid_weights(d.s)

model = FLCRM().fit(X, d.time, d.event, scalars=d.Z, weights=w)
model.n_components_  # chosen by AIC
beta = model.coefficient_function()
risk = model.predict_risk(X, d.Z)

score_test(X, d.time, d.event, scalars=d.Z, weights=w)  # H0: beta(s) = 0
```

## Example: Persistence diagrams

```python
import numpy as np
from pyflcrm import FLCRM, Grid, concordance_index, cross_val_risk, persistence_surface

rng = np.random.default_rng(0)
time, event = rng.exponential(size=200), rng.uniform(size=200) < 0.7


def random_diagram():
    birth = rng.uniform(0, 5, size=(10, 1))
    return np.hstack([birth, birth + rng.exponential(size=(10, 1))])


dgms0 = [np.vstack([random_diagram(), [0, np.inf]]) for _ in range(200)]
dgms1 = [random_diagram() for _ in range(200)]

grid = Grid(birth=(-1, 8), death=(-1, 10), shape=(50, 50))
surfaces = {
    "H0": np.array([persistence_surface(d, grid, essential="birth") for d in dgms0]),
    "H1": np.array([persistence_surface(d, grid, essential="drop") for d in dgms1]),
}
model = FLCRM(max_components=5).fit(surfaces, time, event, weights=grid.weights)
model.coefficient_function("H1")  # 50 x 50, rows=deaths

risk = cross_val_risk(FLCRM(2), surfaces, time, event, weights=grid.weights, folds=5)
concordance_index(time, event, risk)  # note how near 0.5, digrams are noise.
```

Any number of functional predictors can be used, on any mix of grids (including scalars). 
Use a single `Grid` per predictor for all subjects, and pass its weights to the model fit.

## Note

- Default method in choosing number of FPC is by AIC. Directly obtains $\beta(s)$. 
- See Kong et al. for discrepancies in methods: `variance explained` and `n_components by AIC`
- There are no confidence bands for β(s).
- `scripts/reproduce_kong.py` reruns part of the simulation study in Kong et al.
- `pyflcrm.simulate` follows the authors script by default (And is different from formlas in text. Use `design="as_printed"`)
- The parameter values of the simulation design are from the script distributed with Kong et al.'s data.

## Not included

1. The penalised spline approach to the same model (Gellar et al., 2015),
2. time-dependent accuracy measures
3. ADNI hippocampal simulations.

## References and credit

This package is only intended as a ready-to-use implementation of Kong el al's FLCRM.
The statistical methods are neither my work nor have they been reviewed or endorsed by the original authors.
If you use this package, please cite the papers behind it.

- D. Kong, J. G. Ibrahim, E. Lee and H. Zhu (2018). FLCRM: Functional linear
  Cox regression model. *Biometrics* 74(1), 109-117. The model, the
  estimation steps, the score test and the simulation design.
- H. Adams et al. (2017). Persistence images: a stable vector representation
  of persistent homology. *JMLR* 18(8), 1-35.
- J. E. Gellar, E. Colantuoni, D. M. Needham and C. M. Crainiceanu (2015).
  Cox regression models with functional covariates for survival data.
  *Statistical Modelling* 15(3), 256-278.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
```

MIT license.
