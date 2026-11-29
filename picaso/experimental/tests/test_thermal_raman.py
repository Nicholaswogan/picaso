import h5py
import numpy as np

from picaso.experimental import Atmosphere, Planet, Radtran


def test_thermal_spectrum_is_invariant_to_raman_mode(tmp_path):
    path = tmp_path / "opacities.h5"
    with h5py.File(path, "w") as file:
        header = file.create_group("header")
        header["opacity_type"] = "molecular+continuum"
        header["storage_format"] = "log10_float32"
        header["wavelength"] = [0.4, 0.5, 0.7, 1.0]
        header["pressure"] = [0.01, 1.0]
        header["temperature"] = [1400.0, 2600.0]
        header["continuum_temperatures"] = [1400.0, 2600.0]
        header["molecular_names"] = [b"H2"]
        header["continuum_names"] = np.array([], dtype="S4")
        header["molecular_unit"] = "cm2/molecule"
        header["continuum_unit"] = ""
        file.create_group("continuum")
        dataset = file.create_dataset("molecular/H2", data=np.full((2, 2, 4), -27.5, dtype=np.float32))
        dataset.attrs["encoding"] = "log10_float32"

    atmosphere = Atmosphere(
        ["H2"],
        np.geomspace(0.01, 1.0, 5),
        np.linspace(1500.0, 2500.0, 5),
        np.ones((1, 5)),
    )
    planet = Planet(radius=10.0, mass=100.0)

    with_raman = Radtran(path, settings_kwargs={"raman": 1})
    without_raman = Radtran(path, settings_kwargs={"raman": 2})
    actual = with_raman.spectrum(atmosphere, planet, calculation="thermal", nwavelengths_per_chunk=2)
    expected = without_raman.spectrum(atmosphere, planet, calculation="thermal", nwavelengths_per_chunk=2)

    assert np.all(with_raman.opacities_result.tauray > 0.0)
    assert np.any(with_raman.opacities_result.w0 != with_raman.opacities_result.w0_no_raman)
    assert np.all(np.isfinite(expected.thermal) & (expected.thermal > 0.0))
    np.testing.assert_array_equal(actual.thermal, expected.thermal)
