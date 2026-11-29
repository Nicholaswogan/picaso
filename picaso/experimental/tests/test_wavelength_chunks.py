import h5py
import numpy as np
import pytest

from picaso.experimental import Atmosphere, Planet, Radtran, Star


@pytest.mark.parametrize("correlated_k", [True, False], ids=["correlated-k", "resampled"])
def test_transit_chunking_respects_selected_wavelength_grid(tmp_path, correlated_k):
    path = tmp_path / "opacities.h5"
    wavelength = np.arange(1.0, 7.0)
    log_opacity = np.broadcast_to(np.linspace(-32.0, -26.0, wavelength.size), (2, 2, wavelength.size))
    with h5py.File(path, "w") as file:
        header = file.create_group("header")
        header["opacity_type"] = "correlated-k" if correlated_k else "molecular+continuum"
        header["storage_format"] = "log10_float32"
        header["wavelength"] = wavelength
        header["pressure"] = [0.01, 1.0]
        header["temperature"] = [200.0, 400.0]
        header["continuum_temperatures"] = [200.0, 400.0]
        header["molecular_names"] = [b"N2"]
        header["continuum_names"] = np.array([], dtype="S4")
        header["molecular_unit"] = "cm2/molecule"
        header["continuum_unit"] = ""
        file.create_group("continuum")
        if correlated_k:
            header["bin_edges"] = np.column_stack((wavelength - 0.5, wavelength + 0.5))
            header["g_points"] = [0.5]
            header["g_weights"] = [1.0]
            log_opacity = log_opacity[..., None]
        dataset = file.create_dataset("molecular/N2", data=log_opacity.astype(np.float32))
        dataset.attrs["encoding"] = "log10_float32"

    pressure = np.geomspace(0.01, 1.0, 5)
    atmosphere = Atmosphere(["N2"], pressure, np.full(5, 280.0), np.ones((1, 5)))
    planet = Planet(1.0, 1.0)
    star = Star(1.0)

    def spectrum(radtran, chunk_width):
        return radtran.spectrum(
            atmosphere,
            planet,
            star=star,
            calculation="transmission",
            nwavelengths_per_chunk=chunk_width,
            exclude_mol={"N2": ["rayleigh"]},
        )

    all_wavelengths = spectrum(Radtran(path), None).rprs2.copy()
    radtran = Radtran(path, wavelength_range=(2.0, 5.0))
    expected = spectrum(radtran, None).rprs2.copy()
    assert np.all(np.diff(expected) > 0.0)
    np.testing.assert_array_equal(expected, all_wavelengths[1:5])

    actual = spectrum(radtran, 2)
    np.testing.assert_array_equal(actual.wavelength_um, wavelength[1:5])
    np.testing.assert_array_equal(actual.rprs2, expected)
    assert radtran.nwavelengths_per_chunk == (4 if correlated_k else 2)
    assert radtran.nwavelength_chunks == (1 if correlated_k else 2)
