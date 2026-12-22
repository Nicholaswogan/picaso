"""Transmission through a continuous, isothermal atmosphere with variable gravity."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax.atmosphere import prepare_atmosphere
from picaso.experimental_jax.transmission import prepare_geometry, solve_tile


_RADIUS, _STAR, _MASS = 7e9, 7e10, 1.9e30  # cm, cm, g
_TEMP, _MU = 1200., 2.3
_KB = 1.380649e-16
_HEIGHT = _KB * _TEMP * _RADIUS**2 / (6.67430e-8 * _MASS * _MU * 1.66053906660e-24)
_TOP_PRESSURE = 1e-8  # bar, with the radius specified at 1 bar


def _continuous_solution(power, extinction):
    # Hydrostatic equilibrium gives ln(n/n_bottom) = R/H * (R/r - 1).
    # Integrate each chord and the projected disk directly, without layers.
    top = _RADIUS / (1 + _HEIGHT / _RADIUS * np.log(_TOP_PRESSURE))
    nodes, weights = np.polynomial.legendre.leggauss(128)
    u, w = (nodes + 1) / 2, weights / 2
    # Use half-chord length L as the disk coordinate. For impact parameter
    # b, b² = top² - L², so the area measure is 2 L dL in units of pi.
    limit = np.sqrt(top**2 - _RADIUS**2)
    length = limit * u
    b2 = top**2 - length**2
    r = np.sqrt(b2[:, None] + (length[:, None] * u)**2)
    log_density_ratio = (_RADIUS / r - 1) * _RADIUS / _HEIGHT
    path = 2 * length * (np.exp(power * log_density_ratio) @ w)
    tau = path[:, None] * extinction
    area = 2 * length * limit * w / _STAR**2
    depth = (_RADIUS / _STAR)**2 + area @ -np.expm1(-tau)
    # Derivative with respect to a common log extinction multiplier.
    return depth, area @ (tau * np.exp(-tau))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("power", [1, 2], ids=["molecular", "binary"])
def test_transit_converges_to_continuous_atmosphere(dtype, power):
    # Bottom extinction in cm^-1, spanning thin to saturated grazing rays.
    extinction = np.logspace(-2, 6, 9) / np.sqrt(2 * np.pi * _RADIUS * _HEIGHT / power)
    expected = _continuous_solution(power, extinction)
    depth_per_height = 2 * _RADIUS * _HEIGHT / _STAR**2
    errors = []
    for layers in (40, 160):
        pressure = np.geomspace(_TOP_PRESSURE, 1., layers + 1)
        inputs = (pressure, np.full_like(pressure, _TEMP), np.ones((1, pressure.size)),
                  [_MU], _RADIUS, _MASS, 1.)
        column = prepare_atmosphere(*(jnp.asarray(x, dtype=dtype) for x in inputs))
        geometry = prepare_geometry(column, jnp.asarray(_STAR, dtype=dtype))
        bottom_density = 1e6 / (_KB * _TEMP)
        if power == 1:
            path = column.species_column[0] / bottom_density
        else:
            path = (column.species_column[0] / bottom_density) * (column.cia_density / bottom_density)
        tau = path[:, None] * jnp.asarray(extinction, dtype=dtype)

        def spectrum(log_scale):
            return solve_tile(tau * jnp.exp(log_scale), geometry)

        zero = jnp.asarray(0., dtype=dtype)
        actual = jax.jvp(spectrum, (zero,), (jnp.ones_like(zero),))
        errors.append(np.max(np.abs(np.asarray(actual) - expected), axis=1) / depth_per_height)

    # Check convergence of both observables and bound the fine-grid errors
    # in units of the transit depth contributed by one base scale height.
    assert np.all(errors[1] < errors[0])
    assert np.all(errors[1] < [0.02, 0.008])
