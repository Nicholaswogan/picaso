import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Atmosphere, Clouds, Planet, Radtran, Star


@pytest.fixture
def clouds(atmosphere):
    levels = atmosphere[0]
    pressure = np.sqrt(levels[:-1] * levels[1:])
    opd = np.arange(1., 13.).reshape(4, 3) * 0.002
    return Clouds(np.array([0.85, 1.1, 1.55]), pressure, opd)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_clouds_interpolate_on_partial_tiles(opacity_file, atmosphere, clouds, mode, precision):
    model = Radtran(opacity_file("log10_uint16"), ["N2", "CO2"],
                    wavelength_range=(0.75, 1.75), opacity_mode=mode, precision=precision)
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.0, 1.0), Star(1.0)

    def depth(cloud=None):
        return model.transmission_spectrum(profile, planet, star=star, clouds=cloud, tile_size=2)[1]

    wavelength = np.asarray(model.wavelength)
    interpolated = np.stack([np.interp(wavelength, clouds.wavelength, row) for row in clouds.opd])
    expected = depth(clouds._replace(wavelength=wavelength, opd=interpolated))
    actual = depth(clouds)
    assert actual.dtype == np.dtype(precision)
    np.testing.assert_allclose(actual, expected, rtol=2e-7 if precision == "float32" else 2e-13)
    assert np.all(actual > depth())
    np.testing.assert_array_equal(depth(clouds._replace(opd=np.zeros_like(clouds.opd))), depth())

    gray = clouds._replace(wavelength=[1.0], opd=clouds.opd[:, :1])
    constant = clouds._replace(opd=np.repeat(gray.opd, clouds.wavelength.size, axis=1))
    np.testing.assert_allclose(depth(gray), depth(constant),
                               rtol=2e-7 if precision == "float32" else 2e-13)


def test_clouds_batch_and_gradients(opacity_file, atmosphere, clouds):
    model = Radtran(opacity_file(), ["N2", "CO2"])
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.0, 1.0), Star(1.0)

    def depth(temperature, cloud):
        return model.transmission_spectrum(profile._replace(temperatures=temperature), planet,
                              star=star, clouds=cloud, tile_size=3)[1]

    temperatures = jnp.stack([profile.temperatures, profile.temperatures + 10])
    layers = jnp.stack([clouds.pressure, clouds.pressure])
    opds = jnp.stack([clouds.opd, 2 * clouds.opd])
    batched_clouds = clouds._replace(pressure=layers, opd=opds)
    axes = Clouds(None, 0, 0)
    actual = jax.jit(jax.vmap(depth, in_axes=(0, axes)))(temperatures, batched_clouds)
    expected = [depth(t, clouds._replace(opd=o)) for t, o in zip(temperatures, opds)]
    np.testing.assert_allclose(actual, np.stack(expected), rtol=2e-13)

    shared = jax.jit(jax.vmap(depth, in_axes=(0, None)))(temperatures, clouds)
    np.testing.assert_allclose(shared, np.stack([depth(t, clouds) for t in temperatures]), rtol=2e-13)

    def objective(opd):
        return depth(temperatures[0], clouds._replace(opd=opd)).sum()

    grad = jax.jit(jax.grad(objective))(clouds.opd)
    step = 1e-6
    numerical = (objective(clouds.opd + step) - objective(clouds.opd - step)) / (2 * step)
    assert np.all(grad > 0)
    np.testing.assert_allclose(grad.sum(), numerical, rtol=1e-7)


@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_patchy_clouds_mix_column_depths(opacity_file, atmosphere, clouds, mode):
    model = Radtran(opacity_file("log10_uint16"), ["N2", "CO2"], opacity_mode=mode)
    profile = Atmosphere(*atmosphere)

    def depth(cloud=None):
        return model.transmission_spectrum(profile, Planet(1.0, 1.0), star=Star(1.0), clouds=cloud, tile_size=3)[1]

    clear, cloudy = depth(), depth(clouds)
    thin = depth(clouds._replace(opd=0.2 * clouds.opd))
    assert np.all((clear < thin) & (thin < cloudy))
    patch = clouds._replace(hole_fraction=0.4)
    np.testing.assert_allclose(depth(patch), 0.6 * cloudy + 0.4 * clear, rtol=2e-13)
    np.testing.assert_allclose(depth(patch._replace(hole_opacity_scale=0.2)),
                               0.6 * cloudy + 0.4 * thin, rtol=2e-13)
    # The patchy and uniform paths can round differently when compiled separately.
    np.testing.assert_array_max_ulp(depth(patch._replace(hole_fraction=0.0)), cloudy, maxulp=1)
    np.testing.assert_allclose(depth(patch._replace(hole_fraction=1.0)), clear, rtol=2e-13)
    np.testing.assert_allclose(depth(patch._replace(hole_opacity_scale=1.0)), cloudy, rtol=2e-13)


def test_patchy_cloud_parameters_batch_and_differentiate(opacity_file, atmosphere, clouds):
    model = Radtran(opacity_file(), ["N2", "CO2"])
    profile = Atmosphere(*atmosphere)

    def depth(fraction, scale):
        cloud = clouds._replace(hole_fraction=fraction, hole_opacity_scale=scale)
        return model.transmission_spectrum(profile, Planet(1.0, 1.0), star=Star(1.0), clouds=cloud, tile_size=3)[1]

    fractions, scales = jnp.array([0.2, 0.7]), jnp.array([0.25, 0.55])
    actual = jax.jit(jax.vmap(depth))(fractions, scales)
    np.testing.assert_allclose(actual, np.stack([depth(f, s) for f, s in zip(fractions, scales)]),
                               rtol=2e-13)

    def objective(fraction, scale):
        return depth(fraction, scale).sum()

    fraction, scale = 0.4, 0.3
    d_fraction, d_scale = jax.jit(jax.grad(objective, argnums=(0, 1)))(fraction, scale)
    expected_fraction = (depth(1., scale) - depth(0., scale)).sum()
    np.testing.assert_allclose(d_fraction, expected_fraction, rtol=1e-11)
    step = 1e-5
    numerical = (objective(fraction, scale + step) - objective(fraction, scale - step)) / (2 * step)
    assert d_scale > 0
    np.testing.assert_allclose(d_scale, numerical, rtol=1e-7)


def test_cloud_input_validation(opacity_file, atmosphere, clouds):
    model = Radtran(opacity_file(), ["N2", "CO2"])
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.0, 1.0), Star(1.0)
    for invalid, message in (
        (clouds._replace(wavelength=clouds.wavelength[::-1]), "strictly increasing"),
        (clouds._replace(pressure=clouds.pressure * 1.02), "must match the atmospheric layer"),
        (clouds._replace(pressure=profile.pressures), "one entry per atmospheric layer"),
        (clouds._replace(opd=clouds.opd.T), "cloud opd must have shape"),
        (clouds._replace(opd=-clouds.opd), "cloud opd must be finite and within"),
        (clouds._replace(w0=np.zeros_like(clouds.opd) + 1.01), "cloud w0 must be finite and within"),
        (clouds._replace(g0=clouds.opd.T), "cloud g0 must have shape"),
        (clouds._replace(hole_fraction=np.nan), "hole_fraction must be finite"),
        (clouds._replace(hole_fraction=1.1), "hole_fraction must be finite"),
        (clouds._replace(hole_fraction=[0.4]), "must be scalars"),
        (clouds._replace(hole_opacity_scale=0.2), "requires hole_fraction"),
        (clouds._replace(hole_fraction=0.4, hole_opacity_scale=-0.1), "hole_opacity_scale must be finite"),
    ):
        with pytest.raises(ValueError, match=message):
            model.transmission_spectrum(profile, planet, star=star, clouds=invalid)
