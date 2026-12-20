"""Disk quadrature and geometry for horizontally uniform atmospheres."""

from dataclasses import dataclass
from functools import lru_cache
from math import pi
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

# PICASO's five-point disk quadrature. The nodes are projected positions
# across the disk. Their corresponding viewing cosines are sqrt(1 - x**2).
_DISK_NODES = (0.0985350858, 0.3045357266, 0.5620251898, 0.8019865821, 0.9601901429)
_DISK_WEIGHTS = (0.0157479145, 0.0739088701, 0.1463869871, 0.1671746381, 0.0967815902)

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Phase:
    """Disk quadrature for a horizontally uniform reflected spectrum.

    Parameters
    ----------
    angle : float, optional
        Orbital phase angle in radians in [0, 2*pi]. Zero is full phase.
        The default is zero.
    num_gangle, num_tangle : int, optional
        Number of Gaussian and Chebyshev nodes on the full grid. Both
        default to eight. Mirrored latitudes share one intensity solve,
        so the solver evaluates num_gangle * ceil(num_tangle / 2) rays.
        Use a fixed quadrature when batching or differentiating phases.

    Notes
    -----
    The angle is dynamic and the node counts are static. Passing no Phase
    to the solver uses the azimuthally symmetric five-point full-phase rule.
    """

    angle: ArrayLike = 0.0
    num_gangle: int = 8
    num_tangle: int = 8

    def __post_init__(self):
        for n in (self.num_gangle, self.num_tangle):
            if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2:
                raise ValueError("general-phase quadrature counts must be integers of at least two")

    def tree_flatten(self):
        return (self.angle,), (self.num_gangle, self.num_tangle)

    @classmethod
    def tree_unflatten(cls, counts, leaves):
        return cls(*leaves, *counts)


class ReflectedGeometry(NamedTuple):
    incident: jax.Array
    viewing: jax.Array
    weights: jax.Array
    cos_phase: jax.Array


@lru_cache(maxsize=32)
def _quadrature(num_gangle, num_tangle, fold_latitudes):
    gangle, gweight = np.polynomial.legendre.leggauss(num_gangle)
    # Keep the original node spacing. Both direction cosines depend on
    # colatitude only through its sine, which is equal at theta and pi-theta.
    count = (num_tangle + 1) // 2 if fold_latitudes else num_tangle
    colatitude = np.pi * np.arange(1, count + 1) / (num_tangle + 1)
    sin_latitude_factor = np.sin(colatitude)
    tweight = np.pi / (num_tangle + 1) * sin_latitude_factor**2
    if fold_latitudes:
        # For odd orders the last retained node is the unpaired equator.
        tweight[:num_tangle // 2] *= 2
    return gangle, gweight, sin_latitude_factor, tweight


def reflected_geometry(phase, dtype, *, fold_latitudes=True):
    """Build 1D disk rays, optionally retaining the full grid for comparison."""
    if phase is None:
        nodes = jnp.asarray(_DISK_NODES, dtype=dtype)
        mu = jnp.sqrt(1.0 - nodes**2)
        return ReflectedGeometry(mu, mu, 2.0 * jnp.asarray(_DISK_WEIGHTS, dtype=dtype),
                                 jnp.asarray(1.0, dtype=dtype))
    nodes, gweight, latitude, tweight = (
        jnp.asarray(x, dtype=dtype) for x in _quadrature(phase.num_gangle, phase.num_tangle, fold_latitudes)
    )
    angle = jnp.minimum(phase.angle, 2.0 * pi - phase.angle)
    half_cos = jnp.where(angle == pi, 0.0, jnp.cos(0.5 * angle))
    # Use the complementary longitude to avoid arcsin(1) at new phase.
    longitude_offset = 2.0 * jnp.arcsin(jnp.sqrt(0.5 * (1.0 - nodes)) * half_cos)
    viewing = jnp.sin(longitude_offset)[:, None] * latitude
    incident = jnp.sin(longitude_offset + angle)[:, None] * latitude
    weights = (gweight[:, None] * tweight * half_cos**2) / pi
    return ReflectedGeometry(incident.ravel(), viewing.ravel(), weights.ravel(), jnp.cos(angle))
