import numpy as np
import pytest

jax = pytest.importorskip("jax")

from picaso import fluxes
from picaso.experimental_jax.atmosphere import PreparedAtmosphere
from picaso.experimental_jax.transmission import prepare_geometry, solve_tile


def test_transit_kernel_matches_core_at_matched_geometry_and_opacity():
    z = np.array([9., 8.8, 8.5, 8.2]) * 1e8
    dz = np.array([2., 2., 3., 3.]) * 1e7
    pressure = np.array([1e3, 1e4, 1e5])
    temperature = np.array([230., 255., 280.])
    mu = np.full(3, 28.0)
    column = np.array([2., 3., 4.]) * 1e3
    star = 7e10
    kb, amu = 1.380649e-16, 1.66053906660e-24
    density = pressure / (kb * temperature)
    # Vertical optical depth shaped (layer, wavelength), as both solvers expect.
    # Use more wavelengths than layers so an axis swap cannot pass.
    vertical_tau = np.array([[0., 0., 0.], [0.2, 0.5, 2.], [0.3, 0.1, 0.01], [1., 0.05, 0.3]]).T
    expected = fluxes.get_transit_1d(
        z, dz, z.size, vertical_tau.shape[1], star, mu, kb, amu,
        pressure, temperature, column, vertical_tau,
    )
    atmosphere = PreparedAtmosphere(z, dz, -np.diff(z), pressure, temperature,
                                    density, mu, column, density[None], (column / (mu * amu))[None])
    actual = jax.jit(lambda tau: solve_tile(tau, prepare_geometry(atmosphere, star)))(vertical_tau)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
