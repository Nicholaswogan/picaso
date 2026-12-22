import numpy as np
import pytest

pytest.importorskip("jax")

from picaso.rayleigh import Rayleigh
from picaso.experimental_jax import Atmosphere, Planet, Radtran, Star
from picaso.experimental_jax.rayleigh import cross_sections


@pytest.mark.parametrize("dtype, rtol", [(np.float64, 2e-8), (np.float32, 7e-5)])
def test_rayleigh_species_match_core(dtype, rtol):
    boundaries = np.array([0.095, 0.10, 0.11, 0.16, 0.2540, 0.2753, 0.325, 0.360,
                           0.46816, 0.4801, 0.633, 2.0576, 2.0586, 17.60])
    wavelength = np.concatenate((np.geomspace(0.03, 50.0, 1000),
                                 boundaries * (1 - 1e-6), boundaries, boundaries * (1 + 1e-6)))
    core = Rayleigh(1e4 / wavelength)
    # Use the exact input at piecewise boundaries despite the wavenumber round trip.
    core.wavelength = wavelength
    cutoffs = {"H2": 0.095, "CO2": 0.10, "O2": 0.11, "NH3": 0.16}
    # N2O has a fit in core but is absent from its active scatterer list.
    species = (*core.rayleigh_molecules, "N2O", "unknown")
    expected = np.zeros((len(species), wavelength.size))
    for name, row in zip(core.rayleigh_molecules, expected):
        # Below each UV cutoff JAX holds the oscillator fit fixed and
        # retains the wavelength^-4 prefactor. Core extrapolates the fit.
        if name in cutoffs:
            fit_wave = np.maximum(wavelength, cutoffs[name])
            sigma = Rayleigh(1e4 / fit_wave).compute_sigma(name) * (fit_wave / wavelength)**4
        else:
            sigma = core.compute_sigma(name)
        row[:] = sigma / 6.02214086e23  # cm²/mol to cm²/molecule

    actual = cross_sections(np.append(wavelength, np.inf).astype(dtype), species)
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual[:, :-1], expected, rtol=rtol, atol=0)
    np.testing.assert_array_equal(actual[:, -1], 0)
    if dtype == np.float32:
        # UV oscillator fits and the tiny H2O refractivity near 17.60 μm
        # are less well-conditioned than the main transmission band.
        main_band = (wavelength >= 0.2) & (wavelength <= 15.)
        np.testing.assert_allclose(actual[:, :-1][:, main_band], expected[:, main_band],
                                   rtol=2e-6, atol=0)


def test_rayleigh_only_streaming_matches_resident(opacity_file, atmosphere):
    args = opacity_file(empty=True), ["N2", "CO2"], [28., 44.]
    resident = Radtran(*args, opacity_mode="resident")
    streamed = Radtran(*args, opacity_mode="streamed")
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1., 1.), Star(1.)
    _, expected = resident.transmission_spectrum(profile, planet, star=star, tile_size=3)
    _, actual = streamed.transmission_spectrum(profile, planet, star=star, tile_size=3)
    _, clear = resident.transmission_spectrum(profile, planet, star=star, tile_size=3, exclude_mol=dict.fromkeys(resident.species, "rayleigh"))

    assert np.all(actual > clear)
    assert np.all(np.diff(actual) < 0)
    np.testing.assert_allclose(actual, expected, rtol=2e-13)
