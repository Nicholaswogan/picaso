from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from picaso.experimental import (
    Atmosphere, M_EARTH_CGS, Planet, R_EARTH_CGS, R_SUN_CGS, Radtran, Star, Surface, interface,
)


CASES = {
    "transmission": ("rprs2", "transit_depth"),
    "thermal": ("thermal", "thermal"),
    "reflected": ("albedo", "albedo"),
}


@pytest.fixture
def opacity_file(tmp_path):
    path = tmp_path / "opacities.h5"
    with h5py.File(path, "w") as file:
        header = file.create_group("header")
        header["opacity_type"] = "molecular+continuum"
        header["storage_format"] = "log10_float32"
        header["wavelength"] = [0.4, 0.5, 0.7, 1.0]
        header["pressure"] = [0.01, 1.0]
        header["temperature"] = [1400.0, 2900.0]
        header["continuum_temperatures"] = [1400.0, 2900.0]
        header["molecular_names"] = [b"H2"]
        header["continuum_names"] = np.array([], dtype="S4")
        header["molecular_unit"] = "cm2/molecule"
        header["continuum_unit"] = ""
        file.create_group("continuum")
        dataset = file.create_dataset("molecular/H2", data=np.full((2, 2, 4), -27.5, dtype=np.float32))
        dataset.attrs["encoding"] = "log10_float32"
    return path


def assert_independent(first, second, original):
    for field, saved in original.items():
        np.testing.assert_array_equal(first[field], saved)
        assert not np.shares_memory(first[field], second[field]), field


@pytest.mark.parametrize("calculation", CASES)
def test_direct_spectrum_owns_arrays(opacity_file, calculation):
    direct_key, _ = CASES[calculation]
    rad = Radtran(opacity_file)
    wavelength = rad.opacities.wavelength
    pressure = np.geomspace(0.01, 1.0, 5)
    star = Star(1.0, wavelength=wavelength, spectrum=np.ones(wavelength.size))
    fields = ["wavelength_um", "bin_edges", direct_key]
    if calculation != "transmission":
        fields.append("fpfs")

    def run(offset):
        temperature = np.linspace(1500.0, 2500.0, 5) + 300 * offset
        atmosphere = Atmosphere(["H2"], pressure, temperature, np.ones((1, 5)))
        return rad.spectrum(
            atmosphere, Planet(10.0 + offset, 100.0, 1.0), star=star,
            surface=Surface(hard_surface=True, reflectance=0.2 + 0.4 * offset),
            calculation=calculation, nwavelengths_per_chunk=2,
        )

    first = run(0)
    original = {field: getattr(first, field).copy() for field in fields}
    scratch = rad._get_result(calculation)
    second = run(1)

    assert np.any(getattr(second, direct_key) != original[direct_key])
    assert_independent(
        {field: getattr(first, field) for field in fields},
        {field: getattr(second, field) for field in fields},
        original,
    )
    for field in fields:
        scratch_array = getattr(rad._get_result(calculation), field)
        assert np.shares_memory(scratch_array, getattr(scratch, field))
        assert not np.shares_memory(scratch_array, getattr(second, field))


@pytest.mark.parametrize("calculation", CASES)
def test_bundle_spectrum_owns_arrays(opacity_file, monkeypatch, calculation):
    _, adapter_key = CASES[calculation]
    reference = Path(__file__).resolve().parents[3] / "reference"
    monkeypatch.setenv("picaso_refdata", str(reference))
    monkeypatch.setenv("PYSYN_CDBS", str(reference / "stellar_grids"))
    from picaso import justdoit

    opacity = interface.opannection(filename_db=opacity_file, nwavelengths_per_chunk=2)
    bundle = justdoit.inputs()
    bundle.phase_angle()
    bundle.approx(raman="none")
    bundle.inputs["star"].update(
        radius=R_SUN_CGS, semi_major=1.495978707e13,
        wno=opacity.wno, flux=np.ones(opacity.wno.size),
    )

    def run(offset):
        bundle.atmosphere(df=pd.DataFrame({
            "pressure": np.geomspace(0.01, 1.0, 5),
            "temperature": np.linspace(1500.0, 2500.0, 5) + 300 * offset,
            "H2": np.ones(5),
        }))
        bundle.inputs["planet"].update(radius=(10.0 + offset) * R_EARTH_CGS, mass=100.0 * M_EARTH_CGS)
        bundle.surface_reflect(0.2 + 0.4 * offset, opacity.wno)
        return interface.picaso(
            bundle, opacity, dimension="1d", calculation=calculation,
            full_output=False, plot_opacity=False, as_dict=True,
        )

    first = run(0)
    fields = {"wavenumber", adapter_key}
    if calculation != "transmission":
        fields.add(f"fpfs_{calculation}")
    assert {key for key, value in first.items() if isinstance(value, np.ndarray)} == fields
    original = {field: first[field].copy() for field in fields}
    second = run(1)

    assert np.any(second[adapter_key] != original[adapter_key])
    assert_independent(first, second, original)
    assert not np.shares_memory(first["wavenumber"], opacity.wno)
