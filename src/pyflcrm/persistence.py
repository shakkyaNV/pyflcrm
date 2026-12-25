"""Persistence diagrams to functions on a (birth, death) grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """Grid over the (birth, death) plane.

    The Grid should be shared by every subject and by the coefficient surface.
    Passing the same object around is what guarantees a pixel means the same
    (birth, death) location everywhere.

    Each cell value carries area of quadrature weight.
    Arrays have shape (n_death, n_birth): rows are deaths.
    """

    birth: tuple[float, float]
    death: tuple[float, float]
    shape: tuple[int, int] = (50, 50)

    def __post_init__(self):
        for low, high in (self.birth, self.death):
            if not (np.isfinite([low, high]).all() and low < high):
                raise ValueError("grid limits must be finite with low < high")
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError("shape must be (n_death, n_birth)")

    @property
    def birth_centres(self):
        return _centres(self.birth, self.shape[1])

    @property
    def death_centres(self):
        return _centres(self.death, self.shape[0])

    @property
    def weights(self):
        """Quadrature weights with the shape of the grid."""
        width = self.birth[1] - self.birth[0]
        height = self.death[1] - self.death[0]
        return np.full(self.shape, width * height / np.prod(self.shape))


def _centres(limits, n):
    edges = np.linspace(*limits, n + 1)
    return (edges[:-1] + edges[1:]) / 2


def max_distance_weight(birth, death):
    """max(|b|, |d|, d - b). Large for points far from the origin."""
    return np.maximum.reduce([np.abs(birth), np.abs(death), death - birth])


def linear_weight(birth, death):
    """Persistence, d - b."""
    return death - birth


def arctan_weight(birth, death):
    """arctan(d - b). Persistence with the long bars damped."""
    return np.arctan(death - birth)


WEIGHTS = {
    "max_distance": max_distance_weight,
    "linear": linear_weight,
    "arctan": arctan_weight,
}


def persistence_surface(diagram, grid, sigma=1.0, weight="max_distance", essential="raise"):
    """Weighted sum of Gaussian kernels, one per point of a persistence diagram.

    Parameters
    ----------
    diagram : array (n_points, 2)
        (birth, death) pairs of a single homology dimension. May be empty.
    grid : Grid
    sigma : float
        Standard deviation of the kernel, in filtration units.
    weight : {"max_distance", "linear", "arctan"} or callable(birth, death)
    essential : {"raise", "birth", "drop"} or float
        Condition on how to handle persistence bars that never die.
        "birth" adjusts them to (b, b).
        "drop" removes such entries. A number is used as the death value.

    Returns
    -------
    array with shape ``grid.shape``
    """
    points = np.asarray(diagram, dtype=float)
    points = points.reshape(-1, 2) if points.size == 0 else points
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("diagram must have two columns, birth and death")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    birth, death = points[:, 0].copy(), points[:, 1].copy()
    if not np.isfinite(birth).all() or np.isnan(death).any():
        raise ValueError("births must be finite and deaths must not be NaN")

    never = np.isposinf(death)
    if never.any():
        if isinstance(essential, str) and essential == "birth":
            death[never] = birth[never]
        elif isinstance(essential, str) and essential == "drop":
            birth, death = birth[~never], death[~never]
        elif isinstance(essential, str):
            raise ValueError(
                f"{never.sum()} bars never die; set essential to 'birth', 'drop' or a death value"
            )
        else:
            death[never] = float(essential)
    if (death < birth).any():
        raise ValueError("found a bar that dies before it is born")

    w = np.asarray((WEIGHTS[weight] if isinstance(weight, str) else weight)(birth, death))
    if (w < 0).any():
        raise ValueError("weights must be non-negative")
    along_birth = np.exp(-((grid.birth_centres[:, None] - birth) ** 2) / (2 * sigma**2))
    along_death = np.exp(-((grid.death_centres[:, None] - death) ** 2) / (2 * sigma**2))
    return (along_death * w) @ along_birth.T
