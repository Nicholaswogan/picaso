import h5py
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def float64():
    jax = pytest.importorskip("jax")
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture(params=["float32", "float64"])
def precision(request, float64):
    """Run the whole test in the requested JAX mode, restored by float64."""
    import jax
    jax.config.update("jax_enable_x64", request.param == "float64")
    return request.param


@pytest.fixture
def x64():
    """Scope precision changes in tests comparing two calculations."""
    import jax
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64
    from jax.experimental import enable_x64
    return enable_x64


@pytest.fixture
def atmosphere():
    pressure = np.array([0.002, 0.011, 0.05, 0.2, 1.0])
    temperature = np.array([220., 240., 260., 300., 330.])
    fraction = np.linspace(0.03, 0.07, pressure.size)
    mixing = np.array([1 - fraction, fraction])
    return pressure, temperature, mixing


@pytest.fixture
def opacity_file(tmp_path):
    def write(storage="log10_float32", empty=False, wavelength_chunk=None, wavelength_count=7):
        if not isinstance(wavelength_chunk, tuple):
            wavelength_chunk = (wavelength_chunk, wavelength_chunk)
        path = tmp_path / f"{storage}.h5"
        with h5py.File(path, "w") as file:
            header = file.create_group("header")
            header["format_version"] = "2.0"
            header["molecular_floor"] = 1e-50
            header["cross_section_floor"] = 1e-50
            header["binary_floor"] = 1e-150
            header["opacity_type"] = "molecular+continuum"
            header["storage_format"] = storage
            header["pressure_unit"] = "bar"
            header["temperature_unit"] = "kelvin"
            header["wavelength_unit"] = "micron"
            header["molecular_unit"] = "cm2/molecule"
            header["pressure"] = [0.001, 0.1, 1.5]
            header["temperature"] = [180., 275., 370.]
            header["continuum_temperatures"] = [] if empty else [180., 370.]
            header["wavelength"] = np.linspace(0.5, 2.0, wavelength_count)
            names = h5py.string_dtype()
            header.create_dataset("molecular_names", data=[] if empty else ["CO2"], dtype=names)
            header.create_dataset("continuum_names", data=[] if empty else ["N2-N2", "N2-xs"], dtype=names)
            mol = file.create_group("molecular")
            con = file.create_group("continuum")

            def table(group, name, log_values):
                chunk = wavelength_chunk[0 if group is mol else 1]
                chunks = (1,) * (log_values.ndim - 1) + (chunk,) if chunk is not None else None
                if storage == "log10_uint16":
                    low, high = log_values.min(), log_values.max()
                    encoded = np.rint((log_values - low) * (65535 / (high - low))).astype("u2")
                    dataset = group.create_dataset(name, data=encoded, chunks=chunks)
                    dataset.attrs.update(log10_min=low, log10_max=high)
                    return dataset
                return group.create_dataset(name, data=log_values.astype("f4"), chunks=chunks)

            if not empty:
                variation = np.linspace(-0.4, 0.4, wavelength_count)
                p, t = np.indices((3, 3))
                table(mol, "CO2", -25 + 0.4 * p[..., None] + 0.25 * t[..., None] + variation)
                binary = -46 + np.array([[0.], [0.8]]) + variation
                cia = table(con, "N2-N2", binary)
                cia.attrs.update(primary_species="N2", secondary_species="N2",
                                 continuum_type="binary",
                                 opacity_unit="cm5")
                xs = table(con, "N2-xs", -27 + np.array([[0.], [0.6]]) - variation)
                xs.attrs.update(continuum_type="cross_section", primary_species="N2",
                                opacity_unit="cm2/molecule")
        return path

    return write
