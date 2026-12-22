"""Check the core HDF5 writer and JAX absorption together."""

from contextlib import closing
from io import BytesIO
import sqlite3

import h5py
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Radtran
from picaso.experimental_jax.opacity_kernels import _bracket, accumulate_gas_tau, prepare_column_optics
from picaso.opacity_hdf5 import convert_sqlite_to_hdf5


def test_reject_unversioned_opacity(opacity_file):
    path = opacity_file()
    with h5py.File(path, "r+") as file:
        del file["header/format_version"]
    with pytest.raises(ValueError, match="version 2"):
        Radtran(path, ["N2"])


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_hydrogen_continuum_in_cgs(tmp_path, storage, precision):
    def blob(values):
        stream = BytesIO()
        np.save(stream, values)
        return stream.getvalue()

    # One active process per wavelength, in increasing wavenumber order.
    source = tmp_path / "hydrogen.db"
    with closing(sqlite3.connect(source)) as db:
        db.executescript("""
            CREATE TABLE header (pressure_unit, temperature_unit, molecular_unit,
                                 continuum_unit, wavenumber_grid);
            CREATE TABLE molecular (molecule, pressure, temperature, opacity);
            CREATE TABLE continuum (molecule, temperature, opacity);
        """)
        db.execute("INSERT INTO header VALUES ('bar', 'kelvin', 'cm2/molecule', 'cm-1 amagat-2', ?)",
                   (blob([2000., 2500., 5000., 10000.]),))
        db.execute("INSERT INTO molecular VALUES ('CO', 1., 1000., ?)", (blob(np.ones(4)),))
        for name, values in zip(("H-bf", "H-ff", "H2-", "H2H2"),
                                np.diag([1e-17, 1e-39, 1e-26, 1e-3])):
            db.execute("INSERT INTO continuum VALUES (?, 1000., ?)", (name, blob(values)))
        db.commit()

    path = tmp_path / "hydrogen.h5"
    convert_sqlite_to_hdf5(source, path, storage_format=storage, verbose=False)
    model = Radtran(path, ["H2", "H", "e-", "H-"], opacity_mode="resident", precision=precision)
    np.testing.assert_array_equal(model.wavelength, [1., 2., 4., 5.])
    assert float(model._species_mu[2]) == pytest.approx(5.4858e-4)
    dtype = model.wavelength.dtype
    mixing = jnp.repeat(jnp.array([[0.89], [0.1], [0.009], [0.001]], dtype), 2, axis=1)
    column, interpolation = prepare_column_optics(
        model._axes, model._species_mu, jnp.array([0.1, 1.], dtype), jnp.full(2, 1000., dtype),
        mixing, 7e9, 1.9e30, 1.,
    )
    tau = accumulate_gas_tau(jnp.zeros((1, 4), dtype), model._tables, model._axes, column,
                             interpolation, 0, 4, model._encoding)
    h2, h, _, h_minus = np.asarray(column.species_column[:, 0], dtype=np.float64)
    # SQLite H2- uses electron pressure in dyn/cm². Ordinary CIA uses amagats.
    electron_pressure = 0.009 * np.sqrt(0.1) * 1e6
    electrons = electron_pressure / (1.380649e-16 * 1000.)
    mean_h2 = 0.89 * 0.55e6 / (1.380649e-16 * 1000.)
    amagat = 1013250. / (1.380649e-16 * 273.15)
    expected = np.array([1e-3 * h2 * mean_h2 / amagat**2, 1e-26 * h2 * electron_pressure,
                         1e-39 * h * electrons, 1e-17 * h_minus])
    np.testing.assert_allclose(tau[0], expected, rtol=2e-5 if precision == "float32" else 5e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_inverse_temperature_values_and_slopes(dtype):
    grid = jnp.array([180., 275., 370.], dtype=dtype)
    logs = jnp.array([-30., -27., -28.], dtype=dtype)

    def interpolate(t):
        left, right, w = _bracket(grid, t, inverse=True)
        return logs[left] + w * (logs[right] - logs[left])

    temperatures = np.array([150., 180., 235., 275., 300., 370., 400.])
    actual, gradient = jax.jit(jax.vmap(jax.value_and_grad(interpolate)))(
        jnp.asarray(temperatures, dtype=dtype))
    # The slope changes sign at 275 K. Take the right-hand slope there
    # and the interior slope at each endpoint.
    cold, warm = np.diff(np.asarray(logs, float)) / np.diff(1. / np.asarray(grid, float))
    expected = np.interp(1. / temperatures, 1. / np.asarray(grid, float)[::-1], np.asarray(logs)[::-1])
    derivative = -np.array([0., cold, cold, warm, warm, warm, 0.]) / temperatures**2
    rtol = 1e-6 if dtype == jnp.float32 else 1e-13
    np.testing.assert_allclose(actual, expected, rtol=rtol)
    np.testing.assert_allclose(gradient, derivative, rtol=rtol)


def test_log_pressure_and_singleton_slopes():
    def pressure_weight(log_p):
        return _bracket(jnp.array([-3., -1., 0.]), log_p)[2]

    log_p = jnp.array([-4., -3., -2., -1., 0., 1.])
    weights, slopes = jax.vmap(jax.value_and_grad(pressure_weight))(log_p)
    np.testing.assert_allclose(weights, [0., 0., 0.5, 0., 1., 1.])
    np.testing.assert_allclose(slopes, [0., 0.5, 0.5, 1., 1., 0.])

    def singleton_weight(t):
        return _bracket(jnp.array([275.]), t, inverse=True)[2]

    np.testing.assert_array_equal(jax.value_and_grad(singleton_weight)(jnp.array(275.)), [0., 0.])
