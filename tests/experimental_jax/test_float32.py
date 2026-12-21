import h5py
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Atmosphere, Planet, Radtran, Star
from picaso.experimental_jax.transmission import prepare_atmosphere, prepare_geometry


def test_float32_resident_spectrum_and_gradients(opacity_file, atmosphere):
    args = (opacity_file("log10_uint16"), ["N2", "CO2"], [28.0, 44.0])
    model32 = Radtran(*args, precision="float32")
    model64 = Radtran(*args)
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1.2, 1.6), Star(0.95)

    def spectrum(model, profile, planet, star):
        return model.transmission_spectrum(profile, planet, star=star, tile_size=3)[1]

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
        file["continuum/N2-N2"][:] = -50.0
        file["continuum/N2-xs"][:] = -200.0

    pressure = np.geomspace(1e-3, 1e3, 30)
    temperature = np.full_like(pressure, 300.0)
    profile = Atmosphere(pressure, temperature, np.ones((1, pressure.size)), reference_pressure=1e3)
    inputs = (profile, Planet(1., 1.))
    models = [Radtran(filename, ["N2"], [28.0], precision=precision)
              for precision in ("float32", "float64")]
    fp32, fp64 = [
        model.transmission_spectrum(*inputs, star=Star(1.), exclude_mol={"N2": "rayleigh"}).transit_depth
        for model in models
    ]

    # The CIA coefficient in cm^5 underflows in float32, and the squared
    # number density overflows. The combined opacity still has a signal.
    surface = (6.3781e8 / 6.957e10)**2
    assert np.all(fp64 - surface > 1e-8)
    np.testing.assert_allclose(fp32, fp64, atol=1e-9, rtol=0)


def test_float32_cia_preserves_trace_species_contribution(opacity_file):
    filename = opacity_file()
    with h5py.File(filename, "r+") as file:
        file["continuum/N2-xs"][:] = -200.0
        cia = file["continuum/N2-N2"]
        cia.attrs.update(primary_species="H2", secondary_species="O2")
        cia[:] = -7.0

    pressure = np.geomspace(0.9, 1.0, 6)
    mixing = np.broadcast_to(np.array([1., 1e-20, 1e-20])[:, None], (3, pressure.size))
    profile = Atmosphere(pressure, np.full_like(pressure, 300.), mixing)
    args = filename, ["N2", "H2", "O2"]
    models = [Radtran(*args, precision=precision)
              for precision in ("float32", "float64")]
    fp32, fp64 = [
        model.transmission_spectrum(
            profile, Planet(1., 1.), star=Star(1.), exclude_mol=dict.fromkeys(model.species, "rayleigh"),
        ).transit_depth
        for model in models
    ]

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
def test_isothermal_hydrostatic_structure(reference, dtype, tolerance):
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
    # Both boundary gravities contribute even when the radius integration
    # stops at that level. Use the analytic isothermal radii as a reference.
    gravity = 6.67430e-8 * mass * inverse_radius**2
    expected_column = np.diff(pressure) * 1e6 / (0.5 * (gravity[:-1] + gravity[1:]))
    np.testing.assert_allclose(prepared.column_mass, expected_column, rtol=tolerance)


def test_thin_atmosphere_column_mass_is_independent_of_radius_anchor():
    # For this isothermal column gravity varies by less than 3 ppm.
    # Specify the same physical atmosphere at each of its three levels.
    pressure = np.array([0.999, 0.9995, 1.0])
    radius, mass, temperature, mu = 6.3781e8, 5.972167867791379e27, 250., 28.
    gm = 6.67430e-8 * mass
    coefficient = 1.380649e-16 * temperature / (gm * mu * 1.66053906660e-24)
    radii = 1 / (1 / radius + coefficient * np.log(pressure / pressure[-1]))
    expected = np.diff(pressure) * 1e6 / (gm / radius**2)
    columns = []
    for reference, r in zip(pressure, radii):
        prepared = prepare_atmosphere(
            jnp.asarray(pressure), jnp.full(3, temperature), jnp.ones((1, 3)),
            jnp.array([mu]), r, mass, reference,
        )
        np.testing.assert_allclose(prepared.column_mass, expected, rtol=3e-6)
        columns.append(prepared.column_mass)
    np.testing.assert_allclose(columns[0], columns[1], rtol=2e-14)
    np.testing.assert_allclose(columns[0], columns[2], rtol=2e-14)


def test_transit_with_no_finite_hydrostatic_solution(opacity_file):
    model = Radtran(opacity_file(empty=True), ["N2"], [28.])
    pressure = np.geomspace(1e-6, 1., 61)
    profile = Atmosphere(pressure, np.full_like(pressure, 1500.), np.ones((1, pressure.size)))
    _, depth = model.transmission_spectrum(profile, Planet(4., 0.1), star=Star(1.), exclude_mol={"N2": "rayleigh"})
    assert np.isnan(depth).all()


def test_float32_optically_thick_transit_has_finite_gradient(opacity_file, atmosphere):
    filename = opacity_file()
    with h5py.File(filename, "r+") as file:
        file["molecular/CO2"][:] = -10.0

    profile = Atmosphere(*atmosphere)
    args = (filename, ["N2", "CO2"], [28.0, 44.0])
    model32 = Radtran(*args, precision="float32")
    model64 = Radtran(*args)
    planet, star = Planet(1., 1.), Star(1.)

    exclude = dict.fromkeys(model32.species, "rayleigh")

    def mean_depth(t):
        depth = model32.transmission_spectrum(
            profile._replace(temperatures=t), planet, star=star, exclude_mol=exclude,
        ).transit_depth
        return depth.mean()

    value, gradient = jax.jit(jax.value_and_grad(mean_depth))(jnp.asarray(profile.temperatures, jnp.float32))
    expected = model64.transmission_spectrum(profile, planet, star=star, exclude_mol=exclude).transit_depth.mean()
    assert value > (6.3781e8 / 6.957e10)**2
    assert np.isfinite(gradient).all()
    np.testing.assert_allclose(value, expected, atol=1e-9, rtol=0)


def test_layer_quotients_have_finite_float32_gradients_for_vanishing_depth():
    from picaso.experimental_jax.reflected import _positive_mode
    from picaso.experimental_jax.toon import layer_ratio

    tau = jnp.asarray([1e-30, 1e-20, 0.0, 1e-3, 40.0], dtype=jnp.float32)
    scattering = jnp.asarray([0.0, 1e-21, 0.0, 5e-4, 10.0], dtype=jnp.float32)
    # A unit cotangent on each quotient, including the zero-scattering and zero-depth limits.
    d_scattering, d_tau = jax.grad(lambda s, t: layer_ratio(s, t).sum(), argnums=(0, 1))(scattering, tau)
    reference = np.where(tau > 0, 1 / np.where(tau > 0, tau.astype(float), 1), 0)
    np.testing.assert_allclose(d_scattering, reference, rtol=1e-6)
    np.testing.assert_allclose(d_tau, -reference * np.asarray(layer_ratio(scattering, tau)), rtol=1e-6)

    eigenvalue, viewing = jnp.float32(1.7), jnp.float32(0.8)
    d_mode = jax.grad(lambda t: _positive_mode(t, eigenvalue, viewing).sum())(tau)
    assert np.isfinite(d_mode).all()
    np.testing.assert_allclose(d_mode[:3], 1 / viewing, rtol=1e-6)


@pytest.mark.parametrize("kind", ["reflected", "thermal"])
def test_float32_partial_tile_gradients_match_float64(opacity_file, atmosphere, kind):
    from picaso.experimental_jax import Surface

    # Seven wavelengths in tiles of four leave a short final tile. Use negligible
    # gas opacity to exercise very thin layers, including in that final tile.
    filename = opacity_file("log10_uint16")
    with h5py.File(filename, "r+") as file:
        for name in ("molecular/CO2", "continuum/N2-N2", "continuum/N2-xs"):
            low = -99.0 if name == "continuum/N2-N2" else -60.0
            file[name].attrs.update(log10_min=low, log10_max=low + 2.0)
    args = (filename, ["N2", "CO2"], [28.0, 44.0])
    profile, planet = Atmosphere(*atmosphere), Planet(1.2, 1.6)

    def gradient(precision):
        model = Radtran(*args, precision=precision)
        dtype = jnp.dtype(precision)
        cast = lambda x: jnp.asarray(x, dtype=dtype)

        def total(temperature, mixing):
            inputs = Atmosphere(cast(profile.pressures), temperature, mixing), planet
            if kind == "reflected":
                return model.reflected_spectrum(*inputs, surface=Surface(True, 0.25), tile_size=4).albedo.sum()
            return model.thermal_spectrum(*inputs, tile_size=4).flux.sum()

        return jax.jit(jax.grad(total, argnums=(0, 1)))(cast(profile.temperatures), cast(profile.mixing_ratios))

    for approx, reference in zip(gradient("float32"), gradient("float64")):
        assert np.isfinite(approx).all()
        np.testing.assert_allclose(approx, reference, rtol=1e-3, atol=1e-5 * np.abs(reference).max())
