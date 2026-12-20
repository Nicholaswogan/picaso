import numpy as np
import pytest

jax = pytest.importorskip("jax")

from picaso.experimental_jax import Atmosphere, Clouds, Phase, Planet, Radtran, Star, Surface


@pytest.fixture(scope="module")
def gpu():
    try:
        devices = jax.devices("gpu")
    except RuntimeError as exc:
        pytest.skip(f"JAX GPU backend unavailable: {exc}")
    return devices[0]


@pytest.mark.parametrize("precision,tile_size", [("float64", 3), ("float32", "recommended")])
def test_resident_gpu_transit(gpu, precision, tile_size, opacity_file, atmosphere):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28., 44.])
    reference = Radtran(*args)
    model = Radtran(*args, device="gpu", precision=precision)
    assert model.device == gpu
    assert model._resolve_tile_size("recommended") == model.wavelength.size
    assert all(table.device == gpu for table in model._tables)
    assert model._tables.molecular.dtype == model._tables.continuum.dtype == np.uint16

    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.2, 1.6), Star(0.95)
    cpu_wavelength, cpu_depth = reference.transmission_spectrum(profile, planet, star=star, tile_size=3)
    cpu_profile = jax.device_put(profile, reference.device)
    wavelength, depth = model.transmission_spectrum(cpu_profile, planet, star=star, tile_size=tile_size)
    assert wavelength.device == depth.device == gpu
    assert wavelength.dtype == depth.dtype == np.dtype(precision)
    np.testing.assert_array_equal(wavelength, np.asarray(cpu_wavelength).astype(precision))
    spectrum_tolerance = 1e-9 if precision == "float32" else 1e-14
    np.testing.assert_allclose(depth, cpu_depth, atol=spectrum_tolerance, rtol=0)

    profiles = profile._replace(temperatures=np.stack((profile.temperatures, profile.temperatures + 10)))
    axes = Atmosphere(None, 0, None, None)

    def spectra(batch):
        return model.transmission_spectrum(batch, planet, star=star, tile_size=tile_size)[1]

    actual = jax.jit(jax.vmap(spectra, in_axes=(axes,)))(profiles)
    assert actual.device == gpu
    expected = np.stack([
        reference.transmission_spectrum(profile._replace(temperatures=t), planet, star=star, tile_size=3)[1]
        for t in profiles.temperatures
    ])
    assert np.max(np.abs(expected[0] - expected[1])) > spectrum_tolerance
    np.testing.assert_allclose(actual, expected, atol=spectrum_tolerance, rtol=0)

    def gradient(rt, width):
        def mean_depth(t):
            result = rt.transmission_spectrum(
                profile._replace(temperatures=t), planet, star=star, tile_size=width,
            )
            return result.transit_depth.mean() * 1e6

        return jax.jit(jax.grad(mean_depth))(jax.device_put(profile.temperatures, rt.device))

    actual_grad, expected_grad = gradient(model, tile_size), gradient(reference, 3)
    assert actual_grad.device == gpu
    assert np.isfinite(actual_grad).all() and np.any(np.asarray(expected_grad) != 0)
    gradient_tolerance = 3e-4 if precision == "float32" else 1e-10
    np.testing.assert_allclose(actual_grad, expected_grad, atol=1e-9, rtol=gradient_tolerance)


def test_recommended_gpu_tile_caps_the_width_on_a_large_grid(gpu, opacity_file, atmosphere):
    size = 16385
    filename = opacity_file("log10_uint16", wavelength_count=size)
    model = Radtran(filename, ["N2", "CO2"], device="gpu", precision="float32")
    assert model._resolve_tile_size("recommended") == 16384
    assert model._resolve_tile_size(size) == size

    inputs = Atmosphere(*atmosphere), Planet(1.2, 1.6)
    options = dict(star=Star(0.95))
    default = model.transmission_spectrum(*inputs, **options).transit_depth
    full = model.transmission_spectrum(*inputs, **options, tile_size=size).transit_depth
    assert default.device == gpu and default.shape == (size,)
    np.testing.assert_allclose(default, full, rtol=5e-6)


def test_gpu_requires_resident_opacities(opacity_file):
    with pytest.raises(ValueError, match="GPU execution requires resident opacities"):
        Radtran(opacity_file(), ["N2", "CO2"], [28., 44.], device="gpu", opacity_mode="streamed")


def test_gpu_thermal_batch_matches_cpu(opacity_file, atmosphere, gpu):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28.0, 44.0])
    cpu = Radtran(*args)
    model = Radtran(*args, device="gpu", precision="float32")
    profile, planet = Atmosphere(*atmosphere), Planet(1.1, 1.2)
    levels = profile.pressures
    opd = np.full((levels.size - 1, 2), 0.03)
    cloud = Clouds(np.array([0.65, 1.7]), np.sqrt(levels[:-1] * levels[1:]), opd,
                   np.full_like(opd, 0.7), np.full_like(opd, 0.5),
                   hole_fraction=0.4, hole_opacity_scale=0.3)
    surface = Surface(True, np.array([0.2, 0.35]), np.array([0.65, 1.7]))

    def spectrum(rt, temperature):
        return rt.thermal_spectrum(
            profile._replace(temperatures=temperature), planet,
            surface=surface, clouds=cloud, tile_size=3 if rt is cpu else "recommended",
        ).flux

    temperatures = np.stack((profile.temperatures, profile.temperatures + 20))
    actual = jax.jit(jax.vmap(lambda t: spectrum(model, t)))(jax.device_put(temperatures, gpu))
    expected = np.stack([spectrum(cpu, t) for t in temperatures])
    assert actual.device == gpu and actual.dtype == np.dtype("float32")
    np.testing.assert_allclose(actual, expected, rtol=5e-5)


@pytest.mark.parametrize("angle_group", [1, 4, 64])
def test_gpu_reflected_batch_matches_cpu(opacity_file, atmosphere, gpu, angle_group):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28.0, 44.0])
    cpu = Radtran(*args, opacity_mode="streamed")
    model = Radtran(*args, device="gpu", precision="float32")
    profile, planet = Atmosphere(*atmosphere), Planet(1.1, 1.2)
    surface = Surface(True, 0.3)
    levels = profile.pressures
    opd = np.full((levels.size - 1, 2), 0.03)
    cloud = Clouds(np.array([0.65, 1.7]), np.sqrt(levels[:-1] * levels[1:]), opd,
                   np.full_like(opd, 0.7), np.full_like(opd, 0.5))

    # Ten retained rays leave two padded rays with a cap of four.
    def spectrum(rt, angle):
        return rt.reflected_spectrum(
            profile, planet, phase=Phase(angle, 5, 3),
            surface=surface, clouds=cloud, tile_size=3,
            angle_group=1 if rt is cpu else angle_group,
        ).albedo

    angles = np.array([0.0, 0.8])
    actual = jax.jit(jax.vmap(lambda angle: spectrum(model, angle)))(jax.device_put(angles, gpu))
    expected = np.stack([spectrum(cpu, angle) for angle in angles])
    assert actual.device == gpu and actual.dtype == np.dtype("float32")
    np.testing.assert_allclose(actual, expected, rtol=1e-4)

    objective = jax.jit(jax.grad(lambda angle: spectrum(model, angle).sum()))
    angle = jax.device_put(np.float32(0.8), gpu)
    gradient = objective(angle)
    step = 1e-5
    reference = (spectrum(cpu, 0.8 + step).sum() - spectrum(cpu, 0.8 - step).sum()) / (2 * step)
    assert gradient.device == gpu and np.isfinite(gradient)
    np.testing.assert_allclose(gradient, reference, rtol=5e-4)
