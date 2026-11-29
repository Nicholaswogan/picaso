import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Radtran
from picaso.experimental_jax import opacities


def _spectrum(model, pressure, temperature, mixing):
    return model.spectrum(
        pressure, temperature, mixing, planet_radius_cm=6.4e8,
        planet_mass_g=6e27, star_radius_cm=7e10, reference_pressure_bar=1.0,
    )[1]


@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_transparent_atmosphere_returns_surface_depth(opacity_file, atmosphere, mode):
    model = Radtran(opacity_file(empty=True), ["N2", "CO2"], [28., 44.],
                    tile_size=3, include_rayleigh=False, opacity_mode=mode)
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


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
def test_streamed_spectrum_matches_resident(opacity_file, atmosphere, storage):
    filename = opacity_file(storage)
    args = (filename, ["N2", "CO2"], [28., 44.])
    # Five wavelengths, starting inside the file and ending in a partial tile.
    kwargs = dict(tile_size=2, wavelength_range=(0.75, 1.75))
    resident = Radtran(*args, **kwargs)
    streamed = Radtran(*args, **kwargs, opacity_mode="streamed")
    expected = _spectrum(resident, *atmosphere)
    actual = _spectrum(streamed, *atmosphere)

    np.testing.assert_array_equal(streamed.wavelength, resident.wavelength)
    assert actual.shape == (5,)
    np.testing.assert_allclose(actual, expected, rtol=2e-13)

    pressure, temperature, mixing = atmosphere
    updated = _spectrum(streamed, pressure, temperature + 10, mixing)
    expected_updated = _spectrum(resident, pressure, temperature + 10, mixing)
    np.testing.assert_allclose(updated, expected_updated, rtol=2e-13)
    np.testing.assert_allclose(actual, expected, rtol=2e-13)


def test_streamed_reads_only_contributing_rows(opacity_file, atmosphere, monkeypatch):
    reads = []
    read = opacities._read_packed_tables

    def record(file, tables, out, rows, start, count):
        reads.append((tuple(rows), start, count))
        return read(file, tables, out, rows, start, count)

    monkeypatch.setattr(opacities, "_read_packed_tables", record)
    args = (opacity_file(), ["N2", "CO2"], [28., 44.])
    resident = Radtran(*args, tile_size=3)
    streamed = Radtran(*args, tile_size=3, opacity_mode="streamed")
    pressure, temperature, mixing = atmosphere
    # All layers lie beyond the upper temperature grid edge.
    hot = np.full_like(temperature, 400.0)
    np.testing.assert_allclose(_spectrum(streamed, pressure, hot, mixing),
                               _spectrum(resident, pressure, hot, mixing), rtol=2e-13)
    assert reads == [
        ((2, 5, 8), 0, 3), ((1,), 0, 3),
        ((2, 5, 8), 3, 3), ((1,), 3, 3),
        ((2, 5, 8), 6, 1), ((1,), 6, 1),
    ]


def test_streamed_spectrum_reports_transform_boundary(opacity_file, atmosphere):
    model = Radtran(opacity_file(), ["N2", "CO2"], [28., 44.], opacity_mode="streamed")
    pressure, temperature, mixing = atmosphere
    with pytest.raises(TypeError, match="host HDF5 I/O"):
        jax.jit(lambda t: _spectrum(model, pressure, t, mixing))(temperature)
