import numpy as np
import pytest

jax = pytest.importorskip("jax")

from picaso import disco, fluxes
from picaso.opacity_hdf5 import OpacityFile
from picaso.rayleigh import Rayleigh
from picaso.experimental_jax import Atmosphere, Clouds, Planet, Radtran, Star, Surface
from picaso.experimental_jax.atmosphere import PreparedAtmosphere, prepare_atmosphere
from picaso.experimental_jax.thermal import solve_thermal_tile
from picaso.experimental_jax.transmission import prepare_geometry, solve_tile


def _core_annulus_widths(radius):
    # Core weights each tangent by 2*r*dz. Match the exact annulus areas.
    r = np.asarray(radius)
    return np.r_[0., -np.diff(r**2) / (2 * r[1:])]


def test_transit_kernel_matches_core_at_matched_geometry_and_opacity():
    z = np.array([9., 8.8, 8.5, 8.2]) * 1e8
    pressure = np.array([1e3, 1e4, 1e5])
    temperature = np.array([230., 255., 280.])
    mu = np.full(3, 28.0)
    column = np.array([2., 3., 4.]) * 1e3
    star = 7e10
    kb, amu = 1.380649e-16, 1.66053906660e-24
    density = pressure / (kb * temperature)
    # Vertical optical depth shaped (layer, wavelength), as both solvers expect.
    # Use more wavelengths than layers so an axis swap cannot pass.
    vertical_tau = np.array([[0., 0., 0.], [0.2, 0.5, 2.], [0.3, 0.1, 0.01], [1., 0.05, 0.3]]).T
    expected = fluxes.get_transit_1d(
        z, _core_annulus_widths(z), z.size, vertical_tau.shape[1], star, mu, kb, amu,
        pressure, temperature, column, vertical_tau,
    )
    atmosphere = PreparedAtmosphere(z, -np.diff(z), pressure, temperature,
                                    density, mu, column, np.ones((1, 3)), density, density,
                                    (column / (mu * amu))[None])
    actual = jax.jit(lambda tau: solve_tile(tau, prepare_geometry(atmosphere, star)))(vertical_tau)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def _core_thermal_flux(wavelength, pressure, temperature, tau, albedo, asymmetry, reflectance, hard_surface):
    # Match the JAX solver's five-point, azimuthally symmetric disk quadrature.
    gangle, gweight, tangle, tweight = disco.get_angles_1d(5)
    _, viewing_cosine, *_ = disco.compute_disco(gangle.size, tangle.size, gangle, tangle, 0.0)
    wavenumber = 1e4 / wavelength
    upward, _ = fluxes.get_thermal_1d(
        pressure.size, wavenumber, wavelength.size, gangle.size, tangle.size,
        temperature, tau, albedo, asymmetry, pressure * 1e6, viewing_cosine,
        reflectance, hard_surface, np.zeros_like(wavenumber),
        integrated_energy=False,
    )
    return disco.compress_thermal(wavelength.size, upward, gweight, tweight)


@pytest.mark.parametrize("hard_surface", [False, True], ids=["deep_atmosphere", "hard_surface"])
def test_thermal_kernel_matches_core_at_top_of_atmosphere(hard_surface):
    wavelength = np.array([0.8, 1.0, 1.7, 2.4, 4.0])
    pressure = np.array([0.01, 0.05, 0.2, 0.8])  # bar
    temperature = np.array([630.0, 700.0, 770.0, 910.0])
    tau = np.array([[0.03, 0.4, 2.0, 8.0, 45.0],
                    [0.4, 0.1, 2.0, 4.0, 6.0],
                    [0.6, 1.0, 0.5, 7.0, 10.0]])
    albedo = np.array([[0.001, 0.5, 0.93, 0.15, 0.07],
                       [0.01, 0.6, 0.85, 0.4, 0.2],
                       [0.03, 0.4, 0.55, 0.2, 0.1]])
    asymmetry = np.array([[0.1, 0.7, 0.25, 0.65, 0.35],
                          [0.0, 0.55, 0.45, 0.8, 0.25],
                          [0.2, 0.6, 0.3, 0.4, 0.15]])
    reflectance = np.linspace(0.05, 0.55, wavelength.size) if hard_surface else np.zeros_like(wavelength)

    expected = _core_thermal_flux(wavelength, pressure, temperature, tau, albedo, asymmetry,
                                  reflectance, hard_surface)
    actual = jax.jit(solve_thermal_tile, static_argnames="hard_surface")(
        wavelength, pressure, temperature, tau, albedo, asymmetry, reflectance, hard_surface,
    )
    assert np.all(expected > 0.0)
    np.testing.assert_allclose(actual, expected, rtol=2e-11)


@pytest.mark.parametrize("patchy", [False, True])
def test_cloud_thermal_spectrum_matches_core(opacity_file, atmosphere, patchy):
    # Isolate the cloud so both solvers see the same optical properties.
    model = Radtran(opacity_file(empty=True), ["N2", "CO2"])
    pressure, temperature, _ = atmosphere
    wave = np.asarray(model.wavelength)
    layers = np.sqrt(pressure[:-1] * pressure[1:])
    tau = np.linspace(0.02, 0.8, layers.size * wave.size).reshape(layers.size, wave.size)
    albedo = np.full_like(tau, 0.65)
    asymmetry = np.full_like(tau, 0.55)
    clouds = Clouds(wave, layers, tau, albedo, asymmetry)
    surface = Surface(True, 0.37) if patchy else Surface()
    reflectance = np.full_like(wave, surface.reflectance)

    def core(depth):
        return _core_thermal_flux(wave, pressure, temperature, depth, albedo, asymmetry,
                                  reflectance, surface.hard_surface)

    expected = core(tau)
    if patchy:
        clouds = clouds._replace(hole_fraction=0.4, hole_opacity_scale=0.2)
        expected = 0.6 * expected + 0.4 * core(0.2 * tau)

    actual = model.thermal_spectrum(
        Atmosphere(*atmosphere), Planet(1.1, 1.3), surface=surface, clouds=clouds,
        exclude_mol=dict.fromkeys(model.species, "rayleigh"), tile_size=3,
    )
    assert actual.fpfs is None
    np.testing.assert_array_equal(actual.wavelength, wave)
    np.testing.assert_allclose(actual.flux, expected, rtol=2e-11)


def test_thermal_mixed_scattering_uses_first_moment(opacity_file, atmosphere):
    model = Radtran(opacity_file(empty=True), ["N2", "CO2"], [28., 44.], opacity_mode="resident")
    pressure, temperature, mixing = atmosphere
    wave = np.asarray(model.wavelength)
    column = prepare_atmosphere(pressure, temperature, mixing, np.array([28., 44.]),
                                6.3781e8, 5.972167867791379e27, 1.)
    ray = np.asarray(column.species_column).T @ np.asarray(model._tables.rayleigh)
    depth = ray * np.linspace(0.1, 3., wave.size)
    clouds = Clouds(wave, np.sqrt(pressure[:-1] * pressure[1:]), depth,
                    np.full_like(ray, 0.8), np.full_like(ray, 0.65))
    # Supply core Toon with the mixture's first moment. Rayleigh contributes
    # to the scattering depth but has zero first moment.
    scattering = 0.99999 * ray + 0.8 * depth
    tau = ray + depth
    expected = _core_thermal_flux(wave, pressure, temperature, tau, scattering / tau,
                                  0.65 * 0.8 * depth / scattering, np.zeros_like(wave), False)
    actual = model.thermal_spectrum(Atmosphere(*atmosphere), Planet(1., 1.), clouds=clouds)
    np.testing.assert_allclose(actual.flux, expected, rtol=2e-10)


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
@pytest.mark.parametrize("mode", ["resident", "streamed"])
@pytest.mark.parametrize("reference", [0.03, 1.0])
def test_transit_matches_core_with_interpolated_opacities(opacity_file, atmosphere, storage, mode, reference):
    path = opacity_file(storage)
    pressure, temperature, mixing = atmosphere
    weights = np.array([28., 44.])
    model = Radtran(path, ["N2", "CO2"], weights, opacity_mode=mode)
    result = model.transmission_spectrum(
        Atmosphere(*atmosphere, reference_pressure=reference), Planet(1., 1.), star=Star(1.), tile_size=3,
    )

    # Hold the geometry fixed and independently interpolate and sum the
    # line, binary and single-absorber terms in core's wavenumber order.
    column = prepare_atmosphere(pressure, temperature, mixing, weights, 6.3781e8, 5.972167867791379e27, reference)
    t = np.asarray(column.layer_temperature)
    p = np.asarray(column.layer_pressure) * 1e-6
    with OpacityFile(path) as core:
        np.testing.assert_array_equal(result.wavelength, core.wave[::-1])
        lines = core.lookup("molecular", ["CO2"], t, p)
        continuum = core.lookup("continuum", ["N2N2", "N2-xs"], t)
        rayleigh = Rayleigh(1e4 / core.wave)
    # Independently integrate P/(kT) with Simpson's rule, linear in 1/T.
    n = pressure * 1e6 / (1.380649e-16 * temperature)
    mid = (pressure[:-1] + pressure[1:]) * 1e6 * (1 / temperature[:-1] + 1 / temperature[1:]) / (4 * 1.380649e-16)
    x = 0.5 * (mixing[0, :-1] + mixing[0, 1:])
    n2 = (x * (n[:-1] + 4 * mid + n[1:]) / 6)[:, None]
    tau = lines["CO2"] * np.asarray(column.species_column[1])[:, None]
    tau += (continuum["N2-xs"] + n2 * continuum["N2N2"]) * np.asarray(column.species_column[0])[:, None]
    for species, amount in zip(model.species, np.asarray(column.species_column)):
        tau += amount[:, None] * (rayleigh.compute_sigma(species) / 6.02214086e23)
    # Both drivers use the outer level's P/T for the chord density.
    expected = fluxes.get_transit_1d(
        np.asarray(column.radius), _core_annulus_widths(column.radius), pressure.size, tau.shape[1],
        6.957e10, np.asarray(column.layer_mubar), 1.380649e-16, 1.66053906660e-24,
        pressure[:-1] * 1e6, temperature[:-1], np.asarray(column.column_mass), tau,
    )
    np.testing.assert_allclose(result.transit_depth, expected[::-1], rtol=2e-13)


def test_native_defaults(opacity_file, atmosphere):
    """Pin the 1D defaults independently of the optional PICASO adapter."""
    from picaso.experimental_jax import ReflectedSettings

    model = Radtran(opacity_file(), ["N2", "CO2"])
    planet, star = Planet(1., 1.), Star(1.)
    default = Atmosphere(*atmosphere)
    explicit = Atmosphere(*atmosphere, reference_pressure=1.)
    surface = Surface(hard_surface=False, reflectance=0.)
    settings = ReflectedSettings(single_phase="TTHG_ray", multi_phase="N=2",
                                 toon_coefficients="quadrature", delta_eddington=True,
                                 frac_a=1., frac_b=-1., frac_c=2., constant_back=-.5,
                                 constant_forward=1., raman="none")
    assert ReflectedSettings() == settings
    for solver, required, options in (
        (model.transmission_spectrum, dict(star=star), {}),
        (model.thermal_spectrum, {}, dict(surface=surface)),
        (model.reflected_spectrum, {}, dict(surface=surface, phase=None, settings=settings)),
    ):
        actual = solver(default, planet, **required)
        expected = solver(explicit, planet, **required, clouds=None, exclude_mol=None, **options)
        np.testing.assert_array_equal(actual[1], expected[1])
