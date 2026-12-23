import h5py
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


@pytest.mark.parametrize("lines", [9, 19])
def test_unbatched_line_only_gradients(gpu, opacity_file, lines):
    # Nine fully unrolled lines triggered an illegal CUDA access in the
    # unbatched abundance gradient. Also check two groups plus a remainder.
    names = "CO2 N2 H2O O2 O3 CH4 CO H2 NH3 Ar He SO2 NO NO2 C2H6 HCN H2S C2H2 HCl N2O".split()
    path = opacity_file("log10_uint16", wavelength_count=1024)
    with h5py.File(path, "r+") as file:
        for name in names[1:lines]:
            file.copy("molecular/CO2", "molecular/" + name)
        del file["continuum"]
        file.create_group("continuum")
        for key, values in (("molecular_names", names[:lines]), ("continuum_names", [])):
            del file["header/" + key]
            file.create_dataset("header/" + key, data=values, dtype=h5py.string_dtype())

    jax.config.update("jax_enable_x64", False)
    model = Radtran(path, names, np.linspace(20., 40., 20), device="gpu")

    def loss(t, x):
        profile = Atmosphere(np.geomspace(1e-6, 1., 61), t, jax.numpy.broadcast_to(x[:, None], (20, 61)))
        depth = model.transmission_spectrum(profile, Planet(1., 1.), star=Star(1.), tile_size=512)[1]
        return jax.numpy.mean(depth**2)

    t = np.linspace(215., 305., 61, dtype=np.float32)
    x = np.linspace(0.1, 1., 20, dtype=np.float32)
    grad = jax.value_and_grad(loss, argnums=(0, 1))
    actual = jax.jit(grad)(t, x)
    expected = jax.jit(jax.vmap(grad))(t[None, :], x[None, :])
    for value, batch in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert value.device == gpu and np.isfinite(value).all() and np.any(value != 0)
        np.testing.assert_allclose(value, batch[0], atol=1e-5 * np.max(np.abs(batch)), rtol=0)


@pytest.mark.parametrize("precision,tile_size", [("float64", 3), ("float32", "recommended")], indirect=["precision"])
def test_resident_gpu_transit(gpu, precision, tile_size, opacity_file, atmosphere, x64):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28., 44.])
    model = Radtran(*args, device="gpu")
    assert model.device == gpu
    assert model._resolve_tile_size("recommended") == model.wavelength.size
    assert all(table.device == gpu for table in model._tables)
    assert model._tables.molecular.dtype == model._tables.continuum.dtype == np.uint16

    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.2, 1.6), Star(0.95)
    # Keep the CPU reference in double precision for both GPU modes.
    with x64(True):
        reference = Radtran(*args)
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
    with x64(True):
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

    actual_grad = gradient(model, tile_size)
    with x64(True):
        expected_grad = gradient(reference, 3)
    assert actual_grad.device == gpu
    assert np.isfinite(actual_grad).all() and np.any(np.asarray(expected_grad) != 0)
    gradient_tolerance = 3e-4 if precision == "float32" else 1e-10
    np.testing.assert_allclose(actual_grad, expected_grad, atol=1e-9, rtol=gradient_tolerance)


def test_recommended_gpu_tile_caps_the_width_on_a_large_grid(gpu, opacity_file, atmosphere):
    size = 16385
    filename = opacity_file("log10_uint16", wavelength_count=size)
    jax.config.update("jax_enable_x64", False)
    model = Radtran(filename, ["N2", "CO2"], device="gpu")
    assert model._resolve_tile_size("recommended") == 16384
    assert model._resolve_tile_size(size) == size

    inputs = Atmosphere(*atmosphere), Planet(1.2, 1.6)
    options = dict(star=Star(0.95))
    default = model.transmission_spectrum(*inputs, **options).transit_depth
    full = model.transmission_spectrum(*inputs, **options, tile_size=size).transit_depth
    assert default.device == gpu and default.shape == (size,)
    np.testing.assert_allclose(default, full, rtol=5e-6)


@pytest.mark.parametrize("mode", ["streamed", "streamed_cached"])
def test_gpu_requires_resident_opacities(opacity_file, mode):
    with pytest.raises(ValueError, match="GPU execution requires resident opacities"):
        Radtran(opacity_file(), ["N2", "CO2"], [28., 44.], device="gpu", opacity_mode=mode)


def test_gpu_thermal_batch_matches_cpu(opacity_file, atmosphere, gpu, x64):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28.0, 44.0])
    cpu = Radtran(*args)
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
    with x64(False):
        model = Radtran(*args, device="gpu")
        actual = jax.jit(jax.vmap(lambda t: spectrum(model, t)))(jax.device_put(temperatures, gpu))
    expected = np.stack([spectrum(cpu, t) for t in temperatures])
    assert actual.device == gpu and actual.dtype == np.dtype("float32")
    np.testing.assert_allclose(actual, expected, rtol=5e-5)


@pytest.mark.parametrize("angle_group", [1, 4, 64])
def test_gpu_reflected_batch_matches_cpu(opacity_file, atmosphere, gpu, angle_group, x64):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28.0, 44.0])
    cpu = Radtran(*args, opacity_mode="streamed")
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
    with x64(False):
        model = Radtran(*args, device="gpu")
        actual = jax.jit(jax.vmap(lambda angle: spectrum(model, angle)))(jax.device_put(angles, gpu))
        objective = jax.jit(jax.grad(lambda angle: spectrum(model, angle).sum()))
        angle = jax.device_put(np.float32(0.8), gpu)
        gradient = objective(angle)
    expected = np.stack([spectrum(cpu, angle) for angle in angles])
    assert actual.device == gpu and actual.dtype == np.dtype("float32")
    np.testing.assert_allclose(actual, expected, rtol=1e-4)

    step = 1e-5
    reference = (spectrum(cpu, 0.8 + step).sum() - spectrum(cpu, 0.8 - step).sum()) / (2 * step)
    assert gradient.device == gpu and np.isfinite(gradient)
    np.testing.assert_allclose(gradient, reference, rtol=5e-4)
