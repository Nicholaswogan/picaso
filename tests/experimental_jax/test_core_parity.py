import numpy as np
import pytest

jax = pytest.importorskip("jax")

from picaso import disco, fluxes
from picaso.experimental_jax.atmosphere import PreparedAtmosphere
from picaso.experimental_jax.thermal import solve_thermal_tile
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


@pytest.mark.parametrize("hard_surface", [False, True], ids=["deep_atmosphere", "hard_surface"])
def test_thermal_kernel_matches_core_at_top_layer_midpoint(hard_surface):
    wavelength = np.array([0.8, 1.0, 1.7, 2.4, 4.0])
    pressure = np.array([0.01, 0.05, 0.2, 0.8])  # bar
    temperature = np.array([630.0, 700.0, 770.0, 910.0])
    tau = np.array([[0.03, 0.4, 2.0, 8.0, 12.0],
                    [0.4, 0.1, 2.0, 4.0, 6.0],
                    [0.6, 1.0, 0.5, 7.0, 10.0]])
    albedo = np.array([[0.001, 0.5, 0.93, 0.15, 0.07],
                       [0.01, 0.6, 0.85, 0.4, 0.2],
                       [0.03, 0.4, 0.55, 0.2, 0.1]])
    asymmetry = np.array([[0.1, 0.7, 0.25, 0.65, 0.35],
                          [0.0, 0.55, 0.45, 0.8, 0.25],
                          [0.2, 0.6, 0.3, 0.4, 0.15]])
    reflectance = np.linspace(0.05, 0.55, wavelength.size) if hard_surface else np.zeros_like(wavelength)

    # Match the JAX solver's five-point, azimuthally symmetric disk quadrature.
    gangle, gweight, tangle, tweight = disco.get_angles_1d(5)
    _, viewing_cosine, *_ = disco.compute_disco(gangle.size, tangle.size, gangle, tangle, 0.0)
    wavenumber = 1e4 / wavelength
    # Core now reports the top level (PICASO #443). The experimental
    # solvers still return the upward flux halfway through the top layer.
    _, (_, _, _, upward_midpoints) = fluxes.get_thermal_1d(
        pressure.size, wavenumber, wavelength.size, gangle.size, tangle.size,
        temperature, tau, albedo, asymmetry, pressure * 1e6, viewing_cosine,
        reflectance, hard_surface, np.zeros_like(wavenumber),
        integrated_energy=False, get_lvl_flux=True,
    )
    expected = disco.compress_thermal(wavelength.size, upward_midpoints[:, :, 0, :], gweight, tweight)
    actual = jax.jit(solve_thermal_tile, static_argnames="hard_surface")(
        wavelength, pressure, temperature, tau, albedo, asymmetry, reflectance, hard_surface,
    )
    assert np.all(expected > 0.0)
    np.testing.assert_allclose(actual, expected, rtol=2e-11)
