"""Check the core HDF5 writer and JAX absorption together."""

from contextlib import closing
from io import BytesIO
import sqlite3

import h5py
import numpy as np
import pytest

pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Radtran
from picaso.experimental_jax.opacity_kernels import accumulate_gas_tau, prepare_column_optics
from picaso.opacity_hdf5 import convert_sqlite_to_hdf5


def test_reject_unversioned_opacity(opacity_file):
    path = opacity_file()
    with h5py.File(path, "r+") as file:
        del file["header/format_version"]
    with pytest.raises(ValueError, match="version 2"):
        Radtran(path, ["N2"])


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
def test_hydrogen_continuum_in_cgs(tmp_path, storage):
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
    model = Radtran(path, ["H2", "H", "e-", "H-"])
    np.testing.assert_array_equal(model.wavelength, [1., 2., 4., 5.])
    assert float(model._species_mu[2]) == pytest.approx(5.4858e-4)
    mixing = jnp.repeat(jnp.array([[0.89], [0.1], [0.009], [0.001]]), 2, axis=1)
    column, interpolation = prepare_column_optics(
        model._axes, model._species_mu, jnp.array([0.1, 1.]), jnp.full(2, 1000.),
        mixing, 7e9, 1.9e30, 1.,
    )
    tau = accumulate_gas_tau(jnp.zeros((1, 4)), model._tables, model._axes, column,
                             interpolation, 0, 4, model._encoding)
    h2, h, electrons, h_minus = np.asarray(column.species_density[:, 0])
    # SQLite H2- uses electron pressure in dyn/cm². Ordinary CIA uses amagats.
    electron_pressure = electrons * 1.380649e-16 * 1000.
    amagat = 1013250. / (1.380649e-16 * 273.15)
    expected = np.array([1e-3 * (h2 / amagat)**2, 1e-26 * h2 * electron_pressure,
                         1e-39 * h * electrons, 1e-17 * h_minus])
    np.testing.assert_allclose(tau[0] / column.layer_dz[0], expected, rtol=5e-6)
