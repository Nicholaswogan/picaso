from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso import disco, fluxes
from picaso.experimental_jax import Atmosphere, Clouds, Phase, Planet, Radtran, ReflectedSettings, Surface
from picaso.experimental_jax.geometry import ReflectedGeometry, reflected_geometry
from picaso.experimental_jax.reflected import _diffuse_phase, reflected_optics, solve_reflected_tile


@pytest.fixture(scope="module")
def optical_inputs():
    gas = np.array([[0.02, 0.04, 0.2, 0.8],
                    [0.07, 0.2, 0.4, 0.6],
                    [0.2, 0.8, 0.6, 1.5]])
    rayleigh = np.array([[0.13, 0.05, 0.01, 0.001],
                         [0.17, 0.08, 0.03, 0.005],
                         [0.42, 0.2, 0.07, 0.015]])
    opd = np.array([[0.03, 0.12, 0.2, 0.1],
                    [0.07, 0.4, 0.8, 0.6],
                    [0.6, 1.0, 0.9, 0.4]])
    w0 = np.array([[0.7, 0.6, 0.8, 0.4],
                   [0.9, 0.9, 0.5, 0.6],
                   [0.9, 0.8, 0.6, 0.9]])
    g0 = np.array([[0.65, 0.2, 0.7, 0.5],
                   [0.25, 0.5, 0.25, 0.2],
                   [0.45, 0.3, 0.45, 0.1]])
    return gas, rayleigh, opd, w0, g0


@jax.jit
def _jax_albedo(gas, rayleigh, opd, w0, g0, reflectance, phase, settings):
    optics = reflected_optics(gas, rayleigh, opd, w0, g0, settings.delta_eddington)
    return solve_reflected_tile(*optics, reflectance, reflected_geometry(phase, gas.dtype), settings)


@pytest.mark.parametrize("toon", ["quadrature", "eddington"])
@pytest.mark.parametrize("single", ["cahoy", "OTHG", "TTHG", "TTHG_ray"])
@pytest.mark.parametrize("multi", ["N=2", "N=1"])
@pytest.mark.parametrize("correction", [False, True])
def test_reflected_toon_option_matrix_matches_core(optical_inputs, toon, single, multi, correction):
    gas, rayleigh, opd, cloud_w0, g0 = optical_inputs
    nwave = gas.shape[-1]
    reflectance = np.linspace(0.05, 0.45, nwave)
    wno = 1e4 / np.array([0.55, 0.7, 1.0, 1.8])
    dtau = gas + rayleigh + opd
    w0 = (rayleigh * .99999 + opd * cloud_w0) / dtau
    fcloud = opd * cloud_w0 / (rayleigh + opd * cloud_w0)
    fray = rayleigh / (rayleigh + opd * cloud_w0)

    def cumulative(depth):
        return np.pad(np.cumsum(depth, axis=0), ((1, 0), (0, 0)))

    # Supply core Toon with Eq. 12 optics, computed independently of reflected_optics.
    g_mix = fcloud * g0
    f = g_mix**2 if correction else np.zeros_like(g0)
    corrected_depth = dtau * (1.0 - w0 * f)
    corrected_w0 = w0 * (1.0 - f) / (1.0 - w0 * f)
    # Core multiplies the supplied asymmetry by fcloud in the diffuse terms.
    corrected_g = (g_mix - f) / (1.0 - f) / fcloud
    settings = ReflectedSettings(single, multi, toon, correction)
    gauss, gweight, cheby, tweight = disco.get_angles_3d(3, 2)
    for angle in (0.0, 0.85):
        incident, viewing, cos_phase, *_ = disco.compute_disco(3, 2, gauss, cheby, angle)
        flux, _ = fluxes.get_reflected_1d(
            dtau.shape[0] + 1, wno, nwave, 3, 2, corrected_depth, cumulative(corrected_depth),
            corrected_w0, corrected_g, .5 * fray, fcloud, fray, dtau, cumulative(dtau), w0, g0,
            reflectance, incident, viewing, cos_phase, np.ones(nwave),
            ["cahoy", "OTHG", "TTHG", "TTHG_ray"].index(single), ["N=2", "N=1"].index(multi),
            settings.frac_a, settings.frac_b, settings.frac_c, settings.constant_back,
            settings.constant_forward, get_toa_intensity=1, get_lvl_flux=0,
            toon_coefficients=["quadrature", "eddington"].index(toon),
        )
        expected = disco.compress_disco(nwave, cos_phase, flux, gweight, tweight, np.ones(nwave))
        actual = _jax_albedo(*optical_inputs, reflectance, Phase(angle, 3, 2), settings)
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-14)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_delta_eddington_uses_mixture_asymmetry(dtype):
    # Clouds supply 1/4 of scattering. With g_cloud = 0.8, Eq. 12 removes
    # 4% of total scattering and leaves a diffuse first moment of 1/6.
    gas = jnp.array([[0.5]], dtype=dtype)
    original, diffuse, fraction, _ = reflected_optics(
        gas, 0.375, 0.25, 0.5, 0.8, True, raman_factor=1.0,
    )
    rtol = 1e-6 if dtype == jnp.float32 else 1e-14
    np.testing.assert_allclose(original.asymmetry, 0.8, rtol=rtol)
    np.testing.assert_allclose(diffuse.dtau, 1.125 - 0.04 * 0.5, rtol=rtol)
    np.testing.assert_allclose(diffuse.albedo, 0.48 / 1.105, rtol=rtol)
    np.testing.assert_allclose(fraction * diffuse.asymmetry, 1 / 6, rtol=rtol)


def test_reflected_diffuse_correction_preserves_thin_cloud_limit(optical_inputs):
    gas, rayleigh, opd, w0, g0 = optical_inputs
    settings, phase = ReflectedSettings(), Phase(0.6, 3, 2)
    reflectance = np.full(gas.shape[-1], 0.2)
    clear = _jax_albedo(gas, rayleigh, np.zeros_like(opd), w0, g0, reflectance, phase, settings)
    thin = _jax_albedo(gas, rayleigh, 1e-12 * opd, w0, g0, reflectance, phase, settings)
    np.testing.assert_allclose(thin, clear, rtol=1e-9)

    # With cloud scattering alone the correction reduces to core's formula.
    original, diffuse, _, _ = reflected_optics(gas, np.zeros_like(rayleigh), opd, w0, g0, True)
    forward = g0**2
    scale = 1.0 - original.albedo * forward
    np.testing.assert_allclose(diffuse.dtau, original.dtau * scale, rtol=1e-14)
    np.testing.assert_allclose(diffuse.albedo, original.albedo * (1.0 - forward) / scale, rtol=1e-14)
    np.testing.assert_allclose(diffuse.asymmetry, g0 / (1.0 + g0), rtol=1e-14)


def test_isotropic_diffuse_phase_function(optical_inputs):
    # An isotropic phase function has unit value in both directions.
    plus, minus = _diffuse_phase(jnp.array([-.5, .2, .9]), jnp.array([.1, .7, 1.0]), .42, "isotropic")
    assert plus == minus == 1.0
    gas, rayleigh, opd, w0, g0 = optical_inputs
    inputs = gas, rayleigh, opd, w0, np.zeros_like(g0), np.full(gas.shape[-1], 0.2), Phase(0.6, 3, 2)
    actual = _jax_albedo(*inputs, ReflectedSettings(multi_phase="isotropic"))
    # With zero cloud asymmetry the dipole term vanishes, reducing N=1 to isotropic.
    expected = _jax_albedo(*inputs, ReflectedSettings(multi_phase="N=1"))
    assert np.all(actual > 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("mode", ["resident", "streamed"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_reflected_transparent_lambert_surface_and_ratio(opacity_file, atmosphere, mode, precision):
    rt = Radtran(opacity_file(empty=True), ["N2", "CO2"], opacity_mode=mode, precision=precision)
    planet = Planet(1.1, 1.2)
    surface = Surface(True, [0.1, 0.6], [0.6, 1.7])
    exclude = dict.fromkeys(rt.species, "rayleigh")
    result = rt.reflected_spectrum(
        Atmosphere(*atmosphere), planet, surface=surface, orbital_distance=0.8, tile_size=3, exclude_mol=exclude,
    )
    wavelength = np.asarray(result.wavelength)
    reflectance = np.interp(wavelength, surface.wavelength, surface.reflectance)
    geometry = reflected_geometry(None, wavelength.dtype)
    integrated = np.sum(np.asarray(geometry.incident) * np.asarray(geometry.weights))
    tolerance = 2e-6 if precision == "float32" else 2e-13
    np.testing.assert_allclose(result.albedo, reflectance * integrated, rtol=tolerance)
    np.testing.assert_allclose(result.albedo, reflectance * 2.0 / 3.0, rtol=5e-3)
    np.testing.assert_allclose(result.fpfs, result.albedo * (1.1 * 6.3781e8 / (0.8 * 1.495978707e13))**2,
                               rtol=tolerance)
    assert result.albedo.dtype == result.fpfs.dtype == np.dtype(precision)
    black = rt.reflected_spectrum(
        Atmosphere(*atmosphere), planet, phase=Phase(np.pi, 4, 3), surface=surface, tile_size=3, exclude_mol=exclude,
    )
    np.testing.assert_array_equal(black.albedo, 0.0)
    assert black.fpfs is None


def test_reflected_direct_beam_resonance_has_finite_gradient():
    gas = jnp.array([[0.4]])
    rayleigh = jnp.array([[0.1]])
    optics = reflected_optics(gas, rayleigh, 0.0, 0.0, 0.0, False)
    lam = np.sqrt(3.0 * (1.0 - float(optics[0].albedo[0, 0])))
    resonant = 1.0 / lam
    settings = ReflectedSettings(delta_eddington=False)

    def objective(incident):
        geometry = ReflectedGeometry(jnp.array([incident]), jnp.array([0.6]), jnp.array([1.0]),
                                     jnp.array(0.5))
        return solve_reflected_tile(*optics, 0.3, geometry, settings)[0]

    value, derivative = jax.jit(jax.value_and_grad(objective))(resonant)
    step = 1e-5
    expected = (objective(resonant + step) - objective(resonant - step)) / (2 * step)
    assert np.isfinite(value) and value > 0.0
    np.testing.assert_allclose(derivative, expected, rtol=2e-6)


@pytest.mark.parametrize("nt", [2, 3, 8])
def test_reflected_geometry_matches_core_before_and_after_new_phase(nt):
    gauss, gweight, cheby, tweight = disco.get_angles_3d(4, nt)
    for angle in (0., 0.84, 1.7, 3.4, 5.9):
        inc, view, cos_phase, *_ = disco.compute_disco(4, nt, gauss, cheby, angle)
        phase = Phase(angle, 4, nt)
        geom = reflected_geometry(phase, np.float64, fold_latitudes=False)
        np.testing.assert_allclose(geom.incident, inc.ravel(), atol=2e-14)
        np.testing.assert_allclose(geom.viewing, view.ravel(), atol=2e-14)
        np.testing.assert_allclose(geom.cos_phase, cos_phase, atol=2e-14)
        np.testing.assert_allclose(geom.weights, (np.outer(gweight, tweight) * (1 + cos_phase) / (2 * np.pi)).ravel(),
                                   atol=2e-14)
        folded = reflected_geometry(phase, np.float64)
        count = (nt + 1) // 2
        weights = np.asarray(geom.weights).reshape(4, nt)
        expected = weights[:, :count].copy()
        expected[:, :nt // 2] += weights[:, count:][:, ::-1]
        np.testing.assert_allclose(folded.weights, expected.ravel(), rtol=2e-14)
        np.testing.assert_allclose(folded.incident, inc[:, :count].ravel(), atol=2e-14)
        np.testing.assert_allclose(folded.viewing, view[:, :count].ravel(), atol=2e-14)


@pytest.mark.parametrize("nt", [3, 8])
def test_reflected_spectrum_and_gradients_match_full_grid(optical_inputs, nt):
    gas, rayleigh, opd, w0, g0 = map(jnp.asarray, optical_inputs)
    settings = ReflectedSettings()

    def evaluate(fold):
        def objective(angle, cloud_depth):
            geometry = reflected_geometry(Phase(angle, 8, nt), gas.dtype, fold_latitudes=fold)
            optics = reflected_optics(gas, rayleigh, cloud_depth, w0, g0, settings.delta_eddington)
            spectrum = solve_reflected_tile(*optics, 0.3, geometry, settings, angle_group=4)
            return spectrum.sum(), spectrum

        angles = jnp.array([0., 0.8, 2.8, 3.6, 5.9])
        solve = jax.value_and_grad(objective, argnums=(0, 1), has_aux=True)
        (_, spectra), (phase_grad, cloud_grad) = jax.jit(jax.vmap(solve, in_axes=(0, None)))(angles, opd)
        return spectra, phase_grad, cloud_grad

    for actual, expected in zip(evaluate(True), evaluate(False)):
        assert np.isfinite(actual).all() and np.any(expected != 0)
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-13)


def test_reflected_patchy_streaming_batching_and_gradients(opacity_file, atmosphere):
    file = opacity_file("log10_uint16")
    models = [Radtran(file, ["N2", "CO2"], opacity_mode=mode)
              for mode in ("resident", "streamed")]
    profile, planet = Atmosphere(*atmosphere), Planet(1.0, 1.0)
    layers = np.sqrt(profile.pressures[:-1] * profile.pressures[1:])
    opd = np.arange(1.0, 13.0).reshape(4, 3) * 0.02
    cloud = Clouds(np.array([0.7, 1.1, 1.55]), layers, opd,
                   np.full_like(opd, .78), np.full_like(opd, .45))
    patchy = cloud._replace(hole_fraction=.35, hole_opacity_scale=.2)
    surface = Surface(True, .2)
    phase = Phase(.7, 5, 3)

    def albedo(model, clouds, angle=phase, angle_group=1):
        return model.reflected_spectrum(
            profile, planet, surface=surface, clouds=clouds, phase=angle, tile_size=3, angle_group=angle_group,
        ).albedo

    resident, streamed = models
    actual = albedo(resident, patchy)
    np.testing.assert_allclose(actual, albedo(streamed, patchy), rtol=2e-12)
    # The cap of four pads the final group of the ten retained rays.
    np.testing.assert_allclose(actual, albedo(streamed, patchy, angle_group=4), rtol=2e-12)
    thin = cloud._replace(opd=cloud.opd * .2)
    np.testing.assert_allclose(actual, .65 * albedo(resident, cloud) + .35 * albedo(resident, thin), rtol=2e-12)

    def spectrum(angle, forward):
        result = resident.reflected_spectrum(profile, planet, surface=surface, clouds=patchy,
                                            phase=replace(phase, angle=angle),
                                            settings=ReflectedSettings(constant_forward=forward), tile_size=3)
        return result.albedo

    angles = jnp.array([.7, .91])
    actual = jax.jit(jax.vmap(spectrum, in_axes=(0, None)))(angles, 1.0)
    np.testing.assert_allclose(actual, np.stack([albedo(resident, patchy, replace(phase, angle=a))
                                                for a in angles]), rtol=2e-12)
    objective = lambda angle, forward: spectrum(angle, forward).sum()
    derivative = jax.jit(jax.grad(objective, argnums=(0, 1)))(.7, .9)
    h = 1e-5
    expected = (objective(.7 + h, .9 - h) - objective(.7 - h, .9 + h)) / (2 * h)
    assert np.isfinite(derivative).all()
    np.testing.assert_allclose(derivative[0] - derivative[1], expected, rtol=2e-6)


@pytest.mark.parametrize("angle_group, error", [(0, ValueError), (-1, ValueError),
                                                (2.5, TypeError), (True, TypeError)])
def test_reflected_angle_group_requires_a_positive_integer(opacity_file, atmosphere, angle_group, error):
    model = Radtran(opacity_file(), ["N2", "CO2"])
    with pytest.raises(error):
        model.reflected_spectrum(Atmosphere(*atmosphere), Planet(1.0, 1.0), angle_group=angle_group)


def test_pollack_optics_matches_core_lookup(optical_inputs):
    from picaso.experimental_jax.raman import pollack_factor

    reference = Path(__file__).resolve().parents[2] / "reference/opacities/raman_fortran.txt"
    grid, values = np.loadtxt(reference).T
    gas, rayleigh, cloud, w0, asymmetry = optical_inputs
    wave = jnp.array([0.28, 0.42235, 0.53505, 1.1])
    expected = np.minimum(np.interp(np.asarray(wave), grid, values), 0.99999)
    factor = jax.jit(pollack_factor)(wave)
    np.testing.assert_allclose(factor, expected, rtol=1e-14)
    dense_wave = np.linspace(0.25, 1.1, 2048)
    dense_expected = np.minimum(np.interp(dense_wave, grid, values), 0.99999)
    np.testing.assert_allclose(jax.jit(pollack_factor)(dense_wave), dense_expected, rtol=1e-14)

    original, diffuse, cloud_fraction, _ = reflected_optics(gas, rayleigh, cloud, w0, asymmetry, True, factor)
    depth = gas + rayleigh + cloud
    albedo = (expected * rayleigh + cloud * w0) / depth
    correction = (cloud_fraction * asymmetry)**2
    np.testing.assert_allclose(original.dtau, depth, rtol=1e-14)
    np.testing.assert_allclose(original.albedo, albedo, rtol=1e-14)
    np.testing.assert_allclose(diffuse.dtau, depth * (1 - albedo * correction), rtol=1e-14)


def test_pollack_reflected_spectrum_tiles_batch_and_differentiate(opacity_file, atmosphere):
    args = opacity_file(empty=True), ["H2"]
    resident = Radtran(*args, opacity_mode="resident")
    streamed = Radtran(*args, opacity_mode="streamed")
    pressure, temperature, _ = atmosphere
    planet, surface = Planet(1., 1.), Surface(True, 0.25)
    layers = np.sqrt(pressure[:-1] * pressure[1:])
    w0 = np.full((layers.size, 2), 0.8)
    settings = ReflectedSettings(raman="pollack")

    def spectrum(model, scale, tile_size, settings):
        profile = Atmosphere(pressure, temperature, np.ones((1, pressure.size)))
        clouds = Clouds([0.5, 2.0], layers, scale * w0, w0, 0.5 * w0, hole_fraction=0.4)
        return model.reflected_spectrum(profile, planet, settings=settings, surface=surface,
                                        clouds=clouds, tile_size=tile_size).albedo

    def candidate(scale):
        return spectrum(streamed, scale, 3, settings)

    def reference(scale):
        return spectrum(resident, scale, 7, settings)

    expected = reference(0.2)
    elastic = spectrum(resident, 0.2, 7, ReflectedSettings())
    assert expected[0] < elastic[0]
    # The separate JIT paths can round differently where Pollack is inactive.
    np.testing.assert_allclose(expected[1:], elastic[1:], rtol=1e-14, atol=0)
    np.testing.assert_allclose(candidate(0.2), expected, rtol=2e-12)
    scales = jnp.array([0.2, 0.4])
    np.testing.assert_allclose(jax.jit(jax.vmap(candidate))(scales),
                               jax.vmap(reference)(scales), rtol=2e-12)
    grad = jax.jit(jax.grad(lambda scale: candidate(scale).sum()))(0.2)
    expected_grad = jax.grad(lambda scale: reference(scale).sum())(0.2)
    assert np.isfinite(grad) and abs(expected_grad) > 0
    np.testing.assert_allclose(grad, expected_grad, rtol=2e-11)


def test_lambert_phase_curve_and_derivative():
    # The disk integral of a transparent atmosphere over a unit Lambert
    # surface has a closed form at every phase, independent of quadrature.
    zeros = jnp.zeros((1, 1))
    optics = reflected_optics(zeros, zeros, zeros, zeros, zeros, False)

    def albedo(angle):
        geometry = reflected_geometry(Phase(angle, 24, 24), zeros.dtype)
        return solve_reflected_tile(*optics, jnp.ones(1), geometry, ReflectedSettings(), angle_group=24)[0]

    angles = np.array([0.4, np.pi / 2, 2.6, 2 * np.pi - 0.4])
    values, slopes = jax.jit(jax.vmap(jax.value_and_grad(albedo)))(jnp.asarray(angles))
    alpha = np.minimum(angles, 2 * np.pi - angles)
    factor = 2 / (3 * np.pi)
    expected = factor * (np.sin(alpha) + (np.pi - alpha) * np.cos(alpha))
    derivative = -factor * (np.pi - alpha) * np.sin(angles)
    # Allow for finite angular resolution near the limb and terminator.
    np.testing.assert_allclose(values, expected, rtol=5e-5)
    np.testing.assert_allclose(slopes, derivative, rtol=5e-5)


def test_phase_integrated_energy_above_lambert_surface():
    # In pure absorption the incident and emergent hemispheres each
    # contribute one factor of 2 integral_0^1 mu exp(-tau/mu) dmu.
    depth = jnp.array([[0., 0., 0.2, 1.]])
    reflectance = jnp.array([1., 0.4, 0.7, 1.])
    optics = reflected_optics(depth, jnp.zeros_like(depth), 0., 0., 0., False)

    def albedo(angle):
        geometry = reflected_geometry(Phase(angle, 16, 16), depth.dtype)
        return solve_reflected_tile(*optics, reflectance, geometry, ReflectedSettings(), angle_group=16)

    # Integrate over cos(phase) to recover the fraction of incident power reflected.
    cos_phase, weights = np.polynomial.legendre.leggauss(24)
    curve = jax.jit(jax.vmap(albedo))(jnp.arccos(cos_phase))
    reflected = 2 * weights @ np.asarray(curve)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    mu = (nodes[:, None] + 1) / 2
    transmission = weights @ (mu * np.exp(-np.asarray(depth) / mu))
    np.testing.assert_allclose(reflected, reflectance * transmission**2, rtol=1e-4)
