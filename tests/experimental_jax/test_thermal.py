import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso import experimental as numba_rt
from picaso.experimental_jax import Atmosphere, Clouds, Planet, Radtran, Star, StellarSpectrum, Surface
from picaso.experimental_jax.thermal import solve_thermal_tile


def _planck(wavelength, temperature):
    h, c, k = 6.62607004e-27, 2.99792458e10, 1.38064852e-16
    wavelength_cm = wavelength * 1e-4
    return 2.0 * h * c**2 / wavelength_cm**5 / np.expm1(h * c / (k * wavelength_cm * temperature))


@pytest.mark.parametrize("hard_surface", [False, True])
def test_thermal_kernel_matches_numba(hard_surface):
    wavelength = np.array([0.8, 1., 1.7, 2., 3.])
    temperature = np.array([630., 700., 770., 910.])
    pressure = np.array([0.01, 0.05, 0.2, 0.8])
    tau = np.array([[0.03, 0.4, 2., 25., 45.], [0.4, 0.1, 2., 4., 22.], [0.6, 1., 0.5, 13., 20.]])
    albedo = np.broadcast_to(np.array([0., 0.5, 0.93, 0.15, 0.07]), tau.shape)
    asymmetry = np.broadcast_to(np.array([0.1, 0.7, 0.25, 0.65, 0.35]), tau.shape)
    reflectance = np.linspace(0., 0.55, wavelength.size) if hard_surface else np.zeros_like(wavelength)
    phase = numba_rt.RadtranPhase()
    solver = numba_rt.fluxes.get_thermal_1d_w
    workspace = numba_rt.fluxes.ThermalWorkspace(pressure.size)
    expected = np.array([
        solver(workspace, pressure.size, phase.gweight.size, phase.tweight.size,
               phase.gweight, phase.tweight, wave, tau[:, i], albedo[:, i], asymmetry[:, i],
               temperature, pressure, phase.ubar1, reflectance[i], hard_surface)
        for i, wave in enumerate(wavelength)
    ])
    actual = jax.jit(solve_thermal_tile, static_argnames="hard_surface")(
        wavelength, pressure, temperature, tau, albedo, asymmetry, reflectance, hard_surface,
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-6)


@pytest.mark.parametrize("mode", ["resident", "streamed"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_transparent_thermal_surface_and_stellar_ratio(opacity_file, atmosphere, mode, precision):
    rt = Radtran(opacity_file(empty=True), ["N2", "CO2"],
                 opacity_mode=mode, precision=precision)
    profile = Atmosphere(*atmosphere)
    wave = np.asarray(rt.wavelength, dtype=np.float64)
    surface = Surface(True, [0.2, 0.6], [0.65, 1.6])
    star = Star(0.8)
    stellar = StellarSpectrum([0.75, 1.75], [1e12, 3e12])
    result = rt.thermal_spectrum(
        profile, Planet(1., 1.), surface=surface, star=star, stellar_spectrum=stellar,
        tile_size=3, exclude_mol=dict.fromkeys(rt.species, "rayleigh"),
    )
    reflectance = np.interp(wave, surface.wavelength, surface.reflectance)
    expected = np.pi * _planck(wave, profile.temperatures[-1]) * (1.0 - reflectance)
    ratio = expected / np.interp(wave, stellar.wavelength, stellar.flux) * (6.3781e8 / (0.8 * 6.957e10))**2
    rtol = 1e-5 if precision == "float32" else 2e-12
    np.testing.assert_allclose(result.flux, expected, rtol=rtol)
    np.testing.assert_allclose(result.fpfs, ratio, rtol=rtol)
    np.testing.assert_array_equal(result.wavelength, rt.wavelength)
    assert result.flux.dtype == result.fpfs.dtype == np.dtype(precision)


@pytest.fixture
def thermal_cloud(atmosphere):
    pressure = np.sqrt(atmosphere[0][:-1] * atmosphere[0][1:])
    opd = np.arange(1., 13.).reshape(4, 3) * 0.02
    return Clouds(np.array([0.85, 1.1, 1.55]), pressure, opd,
                  np.full_like(opd, 0.65), np.full_like(opd, 0.55))


@pytest.mark.parametrize("patchy", [False, True])
def test_thermal_with_cloud_matches_experimental(numba_reference, opacity_file, atmosphere, thermal_cloud, patchy):
    filename = opacity_file("log10_uint16")
    pressure, temperature, mixing = atmosphere
    species, weights = ["N2", "CO2"], np.array([28., 44.])
    planet = Planet(1.1, 1.3)
    clouds = thermal_cloud
    surface = None if not patchy else Surface(hard_surface=True, reflectance=0.37)
    # Match the optical model. The legacy driver assigns the cloud g0 to
    # the entire scattering field, including Rayleigh.
    exclude = {name: "rayleigh" for name in species}
    legacy_options = {}
    if patchy:
        clouds = clouds._replace(hole_fraction=0.4, hole_opacity_scale=0.2)
        legacy_options = dict(do_holes=True, fhole=0.4, fthin_cld=0.2)
    reference = numba_reference(filename)
    try:
        expected = reference.spectrum(
            numba_rt.Atmosphere(species, pressure, temperature, mixing.copy(), species_mu=weights),
            numba_rt.Planet(planet.radius, planet.mass),
            clouds=numba_rt.Clouds(clouds.wavelength, clouds.pressure, clouds.opd.T.copy(),
                                   clouds.w0.T.copy(), clouds.g0.T.copy(), **legacy_options),
            surface=None if surface is None else numba_rt.Surface(True, surface.reflectance),
            calculation="thermal", nwavelengths_per_chunk=3, exclude_mol=exclude,
        )
    finally:
        reference.opacities.close()

    rt = Radtran(filename, species, weights)
    actual = rt.thermal_spectrum(Atmosphere(*atmosphere), planet, surface=surface, clouds=clouds,
                                 exclude_mol=exclude, tile_size=3)
    assert actual.fpfs is None
    np.testing.assert_array_equal(actual.wavelength, expected.wavelength_um)
    # The solvers use different hydrostatic integration.
    np.testing.assert_allclose(actual.flux, expected.thermal, rtol=3e-3)


def test_patchy_thermal_batches_and_differentiates(opacity_file, atmosphere, thermal_cloud):
    filename = opacity_file("log10_uint16")
    options = dict(wavelength_range=(0.75, 2.0))
    model = Radtran(filename, ["N2", "CO2"], **options)
    streamed = Radtran(filename, ["N2", "CO2"], opacity_mode="streamed", **options)
    profile, planet = Atmosphere(*atmosphere), Planet(1., 1.)
    cloud = thermal_cloud._replace(hole_fraction=0.35, hole_opacity_scale=0.25)

    def spectrum(temperature, surface, clouds=cloud, tile_size=3):
        return model.thermal_spectrum(profile._replace(temperatures=temperature), planet,
                                      surface=surface, clouds=clouds, tile_size=tile_size).flux

    surface = Surface(True, 0.2)
    temperatures = jnp.stack((profile.temperatures, profile.temperatures + 5.0))
    actual = jax.jit(jax.vmap(spectrum, in_axes=(0, None)))(temperatures, surface)
    expected = np.stack([spectrum(t, surface) for t in temperatures])
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    streamed_flux = streamed.thermal_spectrum(profile, planet, surface=surface, clouds=cloud, tile_size=3).flux
    np.testing.assert_allclose(actual[0], streamed_flux, rtol=1e-12)

    uniform = thermal_cloud
    thin = uniform._replace(opd=uniform.opd * cloud.hole_opacity_scale)
    area_average = 0.65 * spectrum(temperatures[0], surface, uniform) + 0.35 * spectrum(
        temperatures[0], surface, thin,
    )
    np.testing.assert_allclose(actual[0], area_average, rtol=1e-12)

    clear = spectrum(temperatures[0], surface, None)
    no_cloud = uniform._replace(opd=np.zeros_like(uniform.opd))
    np.testing.assert_array_equal(spectrum(temperatures[0], surface, no_cloud), clear)
    almost_clear = uniform._replace(opd=1e-12 * uniform.opd)
    np.testing.assert_allclose(spectrum(temperatures[0], surface, almost_clear), clear, rtol=1e-9)

    def objective(temperature, reflectance, tile_size=3):
        return spectrum(temperature, Surface(True, reflectance), tile_size=tile_size).sum()

    temperature = temperatures[0]
    direction = jnp.array([0.3, -0.2, 0.1, 0.5, 1.0])
    gradient = jax.jit(jax.grad(objective, argnums=(0, 1)), static_argnums=(2,))
    grad_t, grad_s = gradient(temperature, 0.2, 3)
    width = model.wavelength.size
    np.testing.assert_allclose(spectrum(temperature, surface, tile_size=width), actual[0], rtol=1e-12)
    single_t, single_s = gradient(temperature, 0.2, width)
    np.testing.assert_allclose(single_t, grad_t, rtol=1e-11)
    np.testing.assert_allclose(single_s, grad_s, rtol=1e-11)
    step = 1e-4
    numerical = (
        objective(temperature + step * direction, 0.2 + step)
        - objective(temperature - step * direction, 0.2 - step)
    ) / (2.0 * step)
    assert np.isfinite(grad_t).all() and np.isfinite(grad_s)
    np.testing.assert_allclose(grad_t @ direction + grad_s, numerical, rtol=1e-6)
