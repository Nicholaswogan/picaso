import numpy as np
import pytest

pytest.importorskip("jax")

from picaso import experimental as numba_rt
from picaso.experimental_jax import Radtran


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
@pytest.mark.parametrize("reference", [0.03, 1.0])
def test_resident_transit_matches_experimental(opacity_file, atmosphere, storage, reference):
    filename = opacity_file(storage)
    pressure, temperature, mixing = atmosphere
    species = ["N2", "CO2"]
    weights = np.array([28.0, 44.0])
    planet = numba_rt.Planet(1.1, 1.3)
    star = numba_rt.Star(0.95)
    interval = (0.75, 2.0)
    expected_model = numba_rt.Radtran(filename, wavelength_range=interval)
    try:
        expected = expected_model.spectrum(
            numba_rt.Atmosphere(species, pressure, temperature, mixing.copy(),
                                 species_mu=weights, reference_pressure=reference),
            planet, star=star, calculation="transmission", nwavelengths_per_chunk=4,
        )
    finally:
        expected_model.opacities.close()

    model = Radtran(filename, species, weights, tile_size=4, wavelength_range=interval)
    wavelength, depth = model.spectrum(
        pressure, temperature, mixing, planet_radius_cm=planet.radius * numba_rt.R_EARTH_CGS,
        planet_mass_g=planet.mass * numba_rt.M_EARTH_CGS, star_radius_cm=star.radius,
        reference_pressure_bar=reference,
    )
    np.testing.assert_array_equal(wavelength, expected.wavelength_um)
    np.testing.assert_allclose(depth, expected.rprs2, rtol=3e-12)
