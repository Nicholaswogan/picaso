import numpy as np
import pytest

pytest.importorskip("jax")

from picaso import experimental as numba_rt
from picaso.experimental_jax import Atmosphere, Clouds, Planet, Radtran, Star


@pytest.fixture
def matched_atmosphere(atmosphere):
    # Numba interpolates in kelvin. Isolate transfer and geometry at a
    # shared temperature knot for molecular and continuum absorption.
    # Refine the coarse layers so Numba's midpoint density times thickness
    # converges toward the hydrostatic continuum columns used by core and JAX.
    pressure, _, mixing = atmosphere
    levels = np.arange(pressure.size)
    fine = np.linspace(0, levels[-1], 4 * levels[-1] + 1)
    return (np.exp(np.interp(fine, levels, np.log(pressure))), np.full_like(fine, 180.),
            np.array([np.interp(fine, levels, row) for row in mixing]))


@pytest.mark.parametrize("mode", ["resident", "streamed"])
@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
@pytest.mark.parametrize("reference", [0.03, 1.0])
def test_transit_matches_experimental(numba_reference, opacity_file, matched_atmosphere, storage, reference, mode):
    filename = opacity_file(storage)
    pressure, temperature, mixing = matched_atmosphere
    species = ["N2", "CO2"]
    weights = np.array([28.0, 44.0])
    planet = numba_rt.Planet(1.1, 1.3)
    star = numba_rt.Star(0.95)
    interval = (0.75, 2.0)
    expected_model = numba_reference(opacity_file(storage, numba=True), wavelength_range=interval)
    try:
        expected = expected_model.spectrum(
            numba_rt.Atmosphere(species, pressure, temperature, mixing.copy(),
                                 species_mu=weights, reference_pressure=reference),
            planet, star=star, calculation="transmission", nwavelengths_per_chunk=4,
        )
    finally:
        expected_model.opacities.close()

    model = Radtran(filename, species, weights, wavelength_range=interval, opacity_mode=mode)
    wavelength, depth = model.transmission_spectrum(
        Atmosphere(pressure, temperature, mixing, reference_pressure=reference),
        Planet(radius=1.1, mass=1.3), star=Star(radius=0.95),
        tile_size=4,
    )
    np.testing.assert_array_equal(wavelength, expected.wavelength_um)
    # Allow for the Numba Euler step and JAX reciprocal-radius integration.
    np.testing.assert_allclose(depth, expected.rprs2, rtol=0, atol=2e-9)


@pytest.mark.parametrize("fraction,scale", [(None, None), (0.4, 0.), (0.4, 0.35)])
def test_cloudy_transit_matches_experimental(numba_reference, opacity_file, matched_atmosphere, fraction, scale):
    filename = opacity_file("log10_uint16")
    pressure, temperature, mixing = matched_atmosphere
    species = ["N2", "CO2"]
    weights = np.array([28.0, 44.0])
    wave = np.array([0.8, 1.2, 1.9])
    layers = np.sqrt(pressure[:-1] * pressure[1:])
    opd = np.linspace(0.001, 0.05, layers.size * wave.size).reshape(layers.size, wave.size)
    w0, g0 = np.full_like(opd, 0.8), np.full_like(opd, 0.6)
    patch = {} if fraction is None else dict(do_holes=True, fhole=fraction, fthin_cld=scale)
    legacy = numba_reference(opacity_file("log10_uint16", numba=True))
    try:
        expected = legacy.spectrum(
            numba_rt.Atmosphere(species, pressure, temperature, mixing.copy(), species_mu=weights),
            numba_rt.Planet(1.1, 1.3), star=numba_rt.Star(0.95),
            clouds=numba_rt.Clouds(wave, layers, opd.T.copy(), w0.T.copy(), g0.T.copy(), **patch),
            calculation="transmission", nwavelengths_per_chunk=3,
        )
    finally:
        legacy.opacities.close()

    model = Radtran(filename, species, weights)
    clouds = Clouds(wave, layers, opd, w0, g0, hole_fraction=fraction, hole_opacity_scale=scale)
    wavelength, depth = model.transmission_spectrum(
        Atmosphere(*matched_atmosphere), Planet(1.1, 1.3), star=Star(0.95), clouds=clouds, tile_size=3,
    )
    np.testing.assert_array_equal(wavelength, expected.wavelength_um)
    # Allow for the different radius integration schemes.
    np.testing.assert_allclose(depth, expected.rprs2, rtol=0, atol=2.1e-9)
