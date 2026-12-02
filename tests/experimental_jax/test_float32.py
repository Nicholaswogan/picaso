import h5py
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Atmosphere, Planet, Radtran, Star
from picaso.experimental_jax.transmission import prepare_atmosphere, prepare_geometry


def test_float32_resident_spectrum_and_gradients(opacity_file, atmosphere):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28.0, 44.0])
    model32 = Radtran(*args, precision="float32", tile_size=3)
    model64 = Radtran(*args, tile_size=3)
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.2, 1.6), Star(0.95)

    def spectrum(model, profile, planet, star):
        return model.transmission_spectrum(profile, planet, star=star)[1]

    depth32 = jax.jit(lambda a, p, s: spectrum(model32, a, p, s))(profile, planet, star)
    depth64 = spectrum(model64, profile, planet, star)
    assert depth32.dtype == jnp.float32
    np.testing.assert_allclose(depth32, depth64, atol=1e-9, rtol=0)

    def gradient(model, dtype):
        inputs = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=dtype), (profile, planet, star))

        def mean_depth(a, p, s):
            return spectrum(model, a, p, s).mean() * 1e6

        return jax.jit(jax.grad(mean_depth, argnums=(0, 1, 2)))(*inputs)

    grad32 = gradient(model32, jnp.float32)
    grad64 = gradient(model64, jnp.float64)
    # Temperature, abundances, planet parameters and stellar radius are
    # retrieval parameters. The pressure grid and anchor remain fixed here.
    for approx, reference in zip(
        (grad32[0].temperatures, grad32[0].mixing_ratios, *grad32[1], *grad32[2]),
        (grad64[0].temperatures, grad64[0].mixing_ratios, *grad64[1], *grad64[2]),
    ):
        assert np.isfinite(approx).all()
        np.testing.assert_allclose(approx, reference, rtol=3e-4, atol=1e-7)


def test_float32_cia_combines_exponents_before_exp(opacity_file):
    filename = opacity_file()
    with h5py.File(filename, "r+") as file:
        file["continuum/N2-N2"][:] = -11.0
        file["continuum/N2-xs"][:] = -200.0

    pressure = np.geomspace(1e-3, 1e3, 30)
    temperature = np.full_like(pressure, 300.0)
    profile = Atmosphere(pressure, temperature, np.ones((1, pressure.size)), reference_pressure=1e3)
    inputs = (profile, Planet(1., 1.))
    models = [Radtran(filename, ["N2"], [28.0], include_rayleigh=False, precision=precision)
              for precision in ("float32", "float64")]
    fp32, fp64 = [model.transmission_spectrum(*inputs, star=Star(1.))[1] for model in models]

    # The CIA coefficient in cm^5 underflows in float32, and the squared
    # number density overflows. The combined opacity still has a signal.
    surface = (6.3781e8 / 6.957e10)**2
    assert np.all(fp64 - surface > 1e-8)
    np.testing.assert_allclose(fp32, fp64, atol=1e-9, rtol=0)


def test_float32_cia_preserves_trace_species_contribution(opacity_file):
    filename = opacity_file()
    with h5py.File(filename, "r+") as file:
        del file["molecular/CO2"]
        del file["continuum/N2-xs"]
        cia = file["continuum/N2-N2"]
        cia.attrs.update(primary_species="H2", secondary_species="O2")
        cia[:] = 32.0

    pressure = np.geomspace(0.9, 1.0, 6)
    mixing = np.broadcast_to(np.array([1., 1e-20, 1e-20])[:, None], (3, pressure.size))
    profile = Atmosphere(pressure, np.full_like(pressure, 300.), mixing)
    args = filename, ["N2", "H2", "O2"]
    models = [Radtran(*args, include_rayleigh=False, precision=precision)
              for precision in ("float32", "float64")]
    fp32, fp64 = [model.transmission_spectrum(profile, Planet(1., 1.), star=Star(1.))[1] for model in models]

    # The trace abundances underflow if multiplied first in float32.
    # The synthetic cross section makes their combined CIA term measurable.
    surface = (6.3781e8 / 6.957e10)**2
    assert np.all(fp64 - surface > 1e-9)
    np.testing.assert_allclose(fp32, fp64, atol=1e-10, rtol=0)


def test_float32_preserves_sub_ulp_layer_thickness():
    pressures = 1.0 + np.arange(6) * 2**-17
    temperature = np.full_like(pressures, 200.)
    mixing = np.ones((1, pressures.size))

    def geometry(dtype):
        inputs = (pressures, temperature, mixing, [28.], 6.3781e8, 5.972167867791379e27, pressures[-1])
        prepared = prepare_atmosphere(*(jnp.asarray(x, dtype=dtype) for x in inputs))
        return prepared.layer_dz, prepare_geometry(prepared, jnp.asarray(6.957e10, dtype=dtype))

    dz32, (chords32, annuli32, _) = geometry(jnp.float32)
    dz64, (chords64, annuli64, _) = geometry(jnp.float64)
    assert np.max(dz64) < np.spacing(np.float32(6.3781e8))
    assert np.all(dz32 > 0)
    for x, y in ((dz32, dz64), (chords32, chords64), (annuli32, annuli64)):
        np.testing.assert_allclose(x, y, rtol=3e-5, atol=0)


@pytest.mark.parametrize("reference", [1e-6, 0.012, 1.0])
@pytest.mark.parametrize("dtype, tolerance", [(np.float32, 1e-6), (np.float64, 2e-14)])
def test_isothermal_hydrostatic_radii(reference, dtype, tolerance):
    pressure = np.geomspace(1e-6, 1., 61).astype(dtype)
    radius, mass, temperature, mu = 2.55e9, 3.6e28, 800., 2.3
    prepared = jax.jit(prepare_atmosphere)(*(jnp.asarray(x, dtype=dtype) for x in (
        pressure, np.full(pressure.size, temperature), np.ones((1, pressure.size)),
        [mu], radius, mass, reference,
    )))
    anchor = np.searchsorted(pressure, dtype(reference))
    pressure = pressure.astype(np.float64)
    coefficient = 1.380649e-16 * temperature / (6.67430e-8 * mass * mu * 1.66053906660e-24)
    inverse_radius = 1 / radius + coefficient * np.log(pressure / pressure[anchor])
    expected_thickness = coefficient * np.log(pressure[1:] / pressure[:-1])
    expected_thickness /= inverse_radius[:-1] * inverse_radius[1:]
    np.testing.assert_allclose(prepared.radius, 1 / inverse_radius, rtol=tolerance)
    np.testing.assert_allclose(prepared.layer_dz, expected_thickness, rtol=tolerance)


def test_transit_with_no_finite_hydrostatic_solution(opacity_file):
    model = Radtran(opacity_file(empty=True), ["N2"], [28.], include_rayleigh=False)
    pressure = np.geomspace(1e-6, 1., 61)
    profile = Atmosphere(pressure, np.full_like(pressure, 1500.), np.ones((1, pressure.size)))
    _, depth = model.transmission_spectrum(profile, Planet(4., 0.1), star=Star(1.))
    assert np.isnan(depth).all()


def test_float32_optically_thick_transit_has_finite_gradient(opacity_file, atmosphere):
    filename = opacity_file()
    with h5py.File(filename, "r+") as file:
        file["molecular/CO2"][:] = -10.0

    profile = Atmosphere(*atmosphere)
    args = (filename, ["N2", "CO2"], [28.0, 44.0])
    model32 = Radtran(*args, precision="float32", include_rayleigh=False)
    model64 = Radtran(*args, include_rayleigh=False)
    planet, star = Planet(1., 1.), Star(1.)

    def mean_depth(t):
        depth = model32.transmission_spectrum(profile._replace(temperatures=t), planet, star=star)[1]
        return depth.mean()

    value, gradient = jax.jit(jax.value_and_grad(mean_depth))(jnp.asarray(profile.temperatures, jnp.float32))
    expected = model64.transmission_spectrum(profile, planet, star=star)[1].mean()
    assert value > (6.3781e8 / 6.957e10)**2
    assert np.isfinite(gradient).all()
    np.testing.assert_allclose(value, expected, atol=1e-9, rtol=0)
