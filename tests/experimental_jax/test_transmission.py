import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Radtran


def _spectrum(model, pressure, temperature, mixing):
    return model.spectrum(
        pressure, temperature, mixing, planet_radius_cm=6.4e8,
        planet_mass_g=6e27, star_radius_cm=7e10, reference_pressure_bar=1.0,
    )[1]


def test_transparent_atmosphere_returns_surface_depth(opacity_file, atmosphere):
    model = Radtran(opacity_file(empty=True), ["N2", "CO2"], [28., 44.],
                    tile_size=3, include_rayleigh=False)
    actual = _spectrum(model, *atmosphere)
    assert actual.dtype == jnp.float64
    np.testing.assert_allclose(actual, np.full(7, (6.4e8 / 7e10)**2), rtol=1e-14)


def test_tiles_batch_and_gradients_through_spectrum(opacity_file, atmosphere):
    filename = opacity_file()
    tiled = Radtran(filename, ["N2", "CO2"], [28., 44.], tile_size=3, include_rayleigh=False)
    full = Radtran(filename, ["N2", "CO2"], [28., 44.], tile_size=7, include_rayleigh=False)
    pressure, temperature, mixing = atmosphere

    def spectra(temperature):
        return _spectrum(tiled, pressure, temperature, mixing)

    temps = jnp.stack([temperature, temperature + 5])
    actual = jax.jit(jax.vmap(spectra))(temps)
    expected = np.stack([_spectrum(full, pressure, t, mixing) for t in temps])
    np.testing.assert_allclose(actual, expected, rtol=2e-13)

    def objective(temperature):
        return spectra(temperature).sum()

    gradient = jax.jit(jax.grad(objective))(temperature)
    direction = jnp.linspace(-0.5, 1.0, temperature.size)
    step = 1e-2
    numerical = (objective(temperature + step * direction)
                 - objective(temperature - step * direction)) / (2 * step)
    assert np.isfinite(gradient).all() and abs(numerical) > 0
    np.testing.assert_allclose(gradient @ direction, numerical, rtol=1e-7, atol=1e-13)
