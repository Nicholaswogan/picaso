import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso import disco
from picaso.experimental_jax import Atmosphere, Clouds, Planet, Radtran, Star, StellarSpectrum, Surface
from picaso.experimental_jax.thermal import solve_thermal_tile


def _planck(wavelength, temperature):
    h, c, k = 6.62607004e-27, 2.99792458e10, 1.38064852e-16
    wavelength_cm = wavelength * 1e-4
    return 2.0 * h * c**2 / wavelength_cm**5 / np.expm1(h * c / (k * wavelength_cm * temperature))


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_absorbing_layer_top_flux_and_temperature_gradient(precision):
    # A black surface at the lower level emits B_bottom. With a linear
    # Planck source in optical depth, the exact emergent intensity is
    # B_top + (B_bottom - B_top) * (1 - exp(-tau/mu)) / (tau/mu).
    wavelength = np.array([5., 10., 15., 20.])
    tau = np.array([0.01, 1., 3., 45.])
    nodes, weights, _, _ = disco.get_angles_1d(5)
    path = tau / np.sqrt(1. - nodes[:, None]**2)
    bottom_weight = -np.expm1(-path) / path

    def exact(top):
        b_top = _planck(wavelength, top)
        intensity = b_top + (_planck(wavelength, 700.) - b_top) * bottom_weight
        return 2 * np.pi * (weights @ intensity)

    wave = jnp.asarray(wavelength, dtype=precision)
    depth = jnp.asarray(tau[None, :], dtype=precision)
    zeros = jnp.zeros_like(depth)

    def flux(top):
        temperature = jnp.array([top, 700.], dtype=precision)
        return solve_thermal_tile(
            wave, jnp.array([0.01, 0.1], dtype=precision), temperature,
            depth, zeros, zeros, zeros[0], hard_surface=True,
        )

    top = jnp.asarray(600., dtype=precision)
    actual, derivative = jax.jvp(flux, (top,), (jnp.ones_like(top),))
    rtol = 2e-5 if precision == "float32" else 2e-12
    np.testing.assert_allclose(actual, exact(600.), rtol=rtol)
    step = 0.01
    numerical = (exact(600. + step) - exact(600. - step)) / (2 * step)
    np.testing.assert_allclose(derivative, numerical, rtol=max(rtol, 1e-8))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_thin_scattering_layer_converges_to_transparent_limit(precision):
    # A finite temperature jump across a tenuous layer makes dB/dtau huge.
    # It must not perturb the underlying flux or its optical depth derivative.
    dtype = jnp.dtype(precision)
    pressure = jnp.array([1e-6, 1e-4, 0.1, 1.], dtype)
    temperature = jnp.array([210., 240., 270., 290.], dtype)
    albedo = jnp.array([[0.9], [0.3], [0.6]], dtype)

    def flux(scale, top):
        depth = jnp.array([top, 0.1, 0.7], dtype)[:, None] * scale
        return solve_thermal_tile(jnp.array([9.], dtype), pressure, temperature, depth,
                                  albedo, 0.5 * albedo, jnp.array([0.1], dtype), True)[0]

    evaluate = jax.jit(jax.value_and_grad(flux))
    scale = jnp.array(1., dtype)
    transparent = evaluate(scale, jnp.array(0., dtype))
    assert transparent[0] > 0 and transparent[1] < 0
    for depth in (1e-10, 1e-16):
        thin = evaluate(scale, jnp.array(depth, dtype))
        np.testing.assert_allclose(thin, transparent, rtol=1e-5 if precision == "float32" else 1e-9)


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


def test_patchy_thermal_batches_and_differentiates(opacity_file, atmosphere, thermal_cloud):
    filename = opacity_file("log10_uint16")
    options = dict(wavelength_range=(0.75, 2.0))
    model = Radtran(filename, ["N2", "CO2"], opacity_mode="resident", **options)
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


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_isothermal_absorption_preserves_blackbody_flux(precision):
    # With a black lower boundary at the same temperature, emission exactly
    # replaces absorbed radiation at every wavelength, even for thick layers.
    wave = jnp.array([3., 8., 20.], dtype=precision)
    pressure = jnp.array([0.001, 0.1, 0.3, 1.], dtype=precision)
    depth = jnp.array([[0., 0.3, 50.], [1e-6, 2., 3.], [0.01, 1., 0.]], dtype=precision)
    zeros = jnp.zeros_like(depth)

    def flux(scale):
        return solve_thermal_tile(wave, pressure, jnp.full_like(pressure, 700.), depth * scale,
                                  zeros, zeros, zeros[0], hard_surface=True)

    scale = jnp.asarray(1., dtype=precision)
    actual, derivative = jax.jvp(flux, (scale,), (scale,))
    expected = np.pi * _planck(np.asarray(wave, float), 700.)
    tolerance = 1e-5 if precision == "float32" else 2e-13
    np.testing.assert_allclose(actual, expected, rtol=tolerance)
    np.testing.assert_allclose(derivative / expected, 0., atol=tolerance)
