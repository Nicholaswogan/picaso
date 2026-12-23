import gc

import h5py
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.elements import ELEMENTS
from picaso.experimental_jax import Atmosphere, Planet, Radtran, Star, TransmissionSpectrum, opacities


def _spectrum(model, pressure, temperature, mixing, **options):
    return model.transmission_spectrum(
        Atmosphere(pressure, temperature, mixing), Planet(1.0, 1.0), star=Star(1.0), **options,
    ).transit_depth


@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_transparent_atmosphere_returns_surface_depth(opacity_file, atmosphere, mode):
    model = Radtran(opacity_file(empty=True), ["N2", "CO2"], [28., 44.],
                    opacity_mode=mode)
    result = model.spectrum(
        Atmosphere(*atmosphere), Planet(1.0, 1.0), star=Star(1.0),
        tile_size=3, exclude_mol=dict.fromkeys(model.species, "rayleigh"),
    )
    assert Radtran.spectrum is Radtran.transmission_spectrum
    assert isinstance(result, TransmissionSpectrum)
    wavelength, depth = result
    assert wavelength is result.wavelength and depth is result.transit_depth
    assert depth.dtype == jnp.float64
    np.testing.assert_allclose(depth, np.full(7, (6.3781e8 / 6.957e10)**2), rtol=1e-14)


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
def test_tiles_batch_and_gradients_through_spectrum(opacity_file, atmosphere, storage):
    filename = opacity_file(storage)
    model = Radtran(filename, ["N2", "CO2"], [28., 44.])
    exclude = dict.fromkeys(model.species, "rayleigh")
    pressure, temperature, mixing = atmosphere
    inputs = Atmosphere(pressure, temperature, mixing)
    planet, star = Planet(1.0, 1.0), Star(1.0)

    def spectra(profile):
        return model.transmission_spectrum(profile, planet, star=star, tile_size=3, exclude_mol=exclude)[1]

    temps = jnp.stack([temperature, temperature + 5])
    axes = Atmosphere(None, 0, None, None)
    actual = jax.jit(jax.vmap(spectra, in_axes=(axes,)))(inputs._replace(temperatures=temps))
    expected = np.stack([
        _spectrum(model, pressure, t, mixing, tile_size=7, exclude_mol=exclude) for t in temps
    ])
    np.testing.assert_allclose(actual, expected, rtol=2e-13)
    compiled = jax.jit(lambda profile: model.transmission_spectrum(
        profile, planet, star=star, tile_size=3, exclude_mol=exclude,
    ))(inputs)
    assert isinstance(compiled, TransmissionSpectrum)
    np.testing.assert_allclose(compiled.transit_depth, expected[0], rtol=2e-13)

    def objective(profile, body, host_star):
        return model.transmission_spectrum(profile, body, star=host_star, tile_size=3, exclude_mol=exclude)[1].sum()

    profile_grad, planet_grad, star_grad = jax.jit(jax.grad(objective, argnums=(0, 1, 2)))(
        inputs, planet, star,
    )
    direction = jnp.linspace(-0.5, 1.0, temperature.size)
    step = 1e-2
    warmer = inputs._replace(temperatures=temperature + step * direction)
    cooler = inputs._replace(temperatures=temperature - step * direction)
    numerical = (objective(warmer, planet, star) - objective(cooler, planet, star)) / (2 * step)
    assert np.isfinite(profile_grad.temperatures).all() and abs(numerical) > 0
    np.testing.assert_allclose(profile_grad.temperatures @ direction, numerical, rtol=1e-7, atol=1e-13)
    # Perturb the CO2 abundance before the solver normalizes each level.
    # This exercises both absorption and the composition-dependent scale height.
    step = 1e-5

    def abundance(scale):
        profile = inputs._replace(mixing_ratios=mixing * np.array([[1.], [scale]]))
        return objective(profile, planet, star)

    numerical = (abundance(1 + step) - abundance(1 - step)) / (2 * step)
    np.testing.assert_allclose(profile_grad.mixing_ratios[1] @ mixing[1], numerical, rtol=1e-6)
    for field in ("radius", "mass"):
        plus = planet._replace(**{field: getattr(planet, field) + step})
        minus = planet._replace(**{field: getattr(planet, field) - step})
        numerical = (objective(inputs, plus, star) - objective(inputs, minus, star)) / (2 * step)
        np.testing.assert_allclose(getattr(planet_grad, field), numerical, rtol=1e-7)
    assert planet_grad.radius > 0 and planet_grad.mass < 0
    np.testing.assert_allclose(star_grad.radius, -2 * objective(inputs, planet, star) / star.radius,
                               rtol=1e-13)


def test_species_loops_match_full_grid_and_gradients(opacity_file, atmosphere):
    # Give both loops multiple distinct tables. The tiled calculation
    # has two dynamic slices and one shorter, statically positioned tail.
    filename = opacity_file("log10_uint16")
    with h5py.File(filename, "r+") as file:
        file.copy("molecular/CO2", "molecular/N2")
        del file["header/molecular_names"]
        file["header/molecular_names"] = ["CO2", "N2"]
        nitrogen = file["molecular/N2"]
        nitrogen[:] = nitrogen[...][..., ::-1]
        nitrogen.attrs["log10_min"] -= 2.
        nitrogen.attrs["log10_max"] -= 2.

    pressure, temperature, mixing = atmosphere

    def evaluate(unroll, width):
        model = Radtran(filename, ["N2", "CO2"], opacity_mode="resident", cpu_opacity_unroll=unroll)

        def objective(t, x):
            depth = _spectrum(model, pressure, t, x, tile_size=width)
            return jnp.mean(depth**2), depth

        (_, spectrum), gradients = jax.jit(jax.value_and_grad(
            objective, argnums=(0, 1), has_aux=True,
        ))(temperature, mixing)
        return spectrum, *gradients

    for actual, reference in zip(evaluate(1, 3), evaluate("full", 7)):
        assert np.isfinite(actual).all() and np.any(reference != 0)
        np.testing.assert_allclose(actual, reference, rtol=2e-11, atol=1e-24)


def test_spectrum_requires_mixing_ratio_rows_in_solver_species_order(opacity_file, atmosphere):
    model = Radtran(opacity_file(), ["N2", "CO2"], [28., 44.])
    pressure, temperature, mixing = atmosphere
    assert model.species == ("N2", "CO2")
    with pytest.raises(ValueError, match="mixing_ratios"):
        model.transmission_spectrum(Atmosphere(pressure, temperature, mixing[:1]), Planet(1., 1.), star=Star(1.))


@pytest.mark.parametrize("weight_args", [(), (None,)])
def test_radtran_infers_isotope_weights_in_species_order(opacity_file, atmosphere, weight_args):
    filename = opacity_file()
    species = ["13C_16O2", "N2"]
    expected_weights = [
        ELEMENTS["C"].isotopes[13].mass + 2 * ELEMENTS["O"].isotopes[16].mass,
        2 * ELEMENTS["N"].isotopes[14].mass,
    ]
    inferred = Radtran(filename, iter(species), *weight_args)
    explicit = Radtran(filename, species, expected_weights)
    assert inferred.species == tuple(species)
    np.testing.assert_array_equal(inferred._species_mu, expected_weights)
    np.testing.assert_array_equal(_spectrum(inferred, *atmosphere), _spectrum(explicit, *atmosphere))


def test_explicit_weights_allow_custom_species(opacity_file):
    filename = opacity_file(empty=True)
    with pytest.raises(ValueError, match="Pass molecular_weights explicitly"):
        Radtran(filename, ["Xx"])
    model = Radtran(filename, ["Xx"], molecular_weights=[23.5])
    np.testing.assert_array_equal(model._species_mu, [23.5])
    with pytest.raises(ValueError, match="finite positive molecular weight"):
        Radtran(filename, ["Xx"], molecular_weights=[np.nan])


@pytest.mark.parametrize("mode", ["resident", "streamed"])
@pytest.mark.parametrize("kind, dataset", [("line", "molecular/CO2"),
                                          ("continuum", "continuum/N2-N2")])
def test_exclude_mol_matches_removing_opacity(opacity_file, atmosphere, mode, kind, dataset):
    filename = opacity_file("log10_uint16")
    with h5py.File(filename, "r+") as file:
        # CO2 is only the secondary partner of the CIA term.
        file["continuum/N2-N2"].attrs["secondary_species"] = "CO2"
    args = filename, ["N2", "CO2"]
    options = dict(opacity_mode=mode)
    model = Radtran(*args, **options)
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1., 1.), Star(1.)
    _, unmasked = model.transmission_spectrum(profile, planet, star=star, tile_size=3)
    _, masked = model.transmission_spectrum(profile, planet, star=star, exclude_mol={"CO2": [kind]}, tile_size=3)
    with h5py.File(filename, "r+") as file:
        del file[dataset]
        group = dataset.split("/")[0]
        del file[f"header/{group}_names"]
        file.create_dataset(f"header/{group}_names", data=list(file[group]), dtype=h5py.string_dtype())
    reference = Radtran(*args, **options)
    _, expected = reference.transmission_spectrum(profile, planet, star=star, tile_size=3)
    assert np.any(unmasked > masked)
    np.testing.assert_allclose(masked, expected, rtol=2e-13)


def test_exclude_rayleigh_and_all_opacity_with_jit(opacity_file, atmosphere):
    args = opacity_file(), ["N2", "CO2"]
    model = Radtran(*args)
    profile = Atmosphere(*atmosphere)
    planet, star = Planet(1., 1.), Star(1.)

    @jax.jit
    def depth(profile):
        return model.transmission_spectrum(profile, planet, star=star,
                              exclude_mol={"N2": "rayleigh", "CO2": "rayleigh"})[1]

    eager = model.transmission_spectrum(
        profile, planet, star=star, exclude_mol=dict.fromkeys(model.species, "rayleigh"),
    )
    np.testing.assert_allclose(depth(profile), eager.transit_depth, rtol=2e-13)
    assert np.any(model.transmission_spectrum(profile, planet, star=star).transit_depth > depth(profile))
    _, single = model.transmission_spectrum(profile, planet, star=star, exclude_mol="CO2")
    _, by_type = model.transmission_spectrum(profile, planet, star=star, exclude_mol={"CO2": "all"})
    np.testing.assert_array_equal(single, by_type)
    for exclusion in (["N2", "CO2"], {"N2": "all", "CO2": "all"}):
        _, clear = model.transmission_spectrum(profile, planet, star=star, exclude_mol=exclusion)
        np.testing.assert_allclose(clear, (6.3781e8 / 6.957e10)**2, rtol=1e-14)
    with pytest.raises(ValueError, match="opacity types"):
        model.transmission_spectrum(profile, planet, star=star, exclude_mol={"CO2": "invalid"})


@pytest.mark.parametrize("storage", ["log10_float32", "log10_uint16"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_streamed_spectrum_matches_resident(opacity_file, atmosphere, storage, precision):
    filename = opacity_file(storage)
    args = (filename, ["N2", "CO2"], [28., 44.])
    # Five wavelengths, starting inside the file and ending in a partial tile.
    kwargs = dict(wavelength_range=(0.75, 1.75), precision=precision)
    resident = Radtran(*args, opacity_mode="resident", **kwargs)
    streamed = Radtran(*args, **kwargs, opacity_mode="streamed")
    expected = _spectrum(resident, *atmosphere, tile_size=2)
    actual = _spectrum(streamed, *atmosphere, tile_size=2)

    np.testing.assert_array_equal(streamed.wavelength, resident.wavelength)
    assert streamed.wavelength.dtype == actual.dtype == expected.dtype == np.dtype(precision)
    assert actual.shape == (5,)
    rtol = 2e-7 if precision == "float32" else 2e-13
    np.testing.assert_allclose(actual, expected, rtol=rtol)

    pressure, temperature, mixing = atmosphere
    updated = _spectrum(streamed, pressure, temperature + 10, mixing, tile_size=2)
    expected_updated = _spectrum(resident, pressure, temperature + 10, mixing, tile_size=2)
    np.testing.assert_allclose(updated, expected_updated, rtol=rtol)
    np.testing.assert_allclose(actual, expected, rtol=rtol)


def test_cached_streaming_reuses_datasets_and_releases_on_exit(opacity_file, atmosphere, monkeypatch):
    path = opacity_file(wavelength_chunk=3)
    pressure, temperature, mixing = atmosphere
    args = path, ["N2", "CO2"]

    def evaluator(model):
        def objective(t):
            return _spectrum(model, pressure, t, mixing, tile_size=3).sum()

        return jax.jit(jax.value_and_grad(objective))

    expected = evaluator(Radtran(*args, opacity_mode="streamed"))(temperature)
    model = Radtran(*args, opacity_mode="streamed_cached")
    opens = 0
    original = model._source.open

    def record():
        nonlocal opens
        opens += 1
        return original()

    monkeypatch.setattr(model._source, "open", record)
    evaluate = evaluator(model)
    with pytest.raises(RuntimeError, match="stop"), model as active:
        assert active is model
        for _ in range(2):
            actual = jax.block_until_ready(evaluate(temperature))
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
        assert opens == 0
        raise RuntimeError("stop")
    with h5py.File(path, "r+"):
        pass
    model.close()
    jax.block_until_ready(evaluate(temperature))
    assert opens > 0


def test_cached_streaming_releases_handles_when_model_is_dropped(opacity_file, atmosphere):
    path = opacity_file()
    model = Radtran(path, ["N2", "CO2"], opacity_mode="streamed_cached")
    jax.block_until_ready(_spectrum(model, *atmosphere))
    # Keep the callback source alive, as a JAX compilation cache can do.
    source = model._source
    assert source._datasets
    del model
    gc.collect()
    assert source._datasets is None
    with h5py.File(path, "r+"):
        pass


def test_streamed_buffers_use_fixed_row_bounds(opacity_file, atmosphere, monkeypatch):
    # Three layers need at most twelve molecular rows on this 5 x 3 grid.
    path = opacity_file()
    with h5py.File(path, "r+") as file:
        table = file["molecular/CO2"][:]
        del file["header/pressure"], file["molecular/CO2"]
        file["header/pressure"] = np.geomspace(0.001, 1.5, 5)
        file["molecular/CO2"] = np.concatenate((table, table[:2]))
    model = Radtran(path, ["N2", "CO2"], opacity_mode="streamed")
    shapes = []
    read = model._source.read_packed

    def record(file, start, tables, rows):
        shapes.append(tables.molecular.shape)
        return read(file, start, tables, rows)

    monkeypatch.setattr(model._source, "read_packed", record)
    pressure, temperature, mixing = atmosphere
    depth = _spectrum(model, pressure[:4], temperature[:4], mixing[:, :4], tile_size=4)
    assert np.isfinite(depth).all()
    assert shapes == [(1, 12, 4)] * 2


@pytest.mark.parametrize("storage, dtype", [("log10_float32", np.float32), ("log10_uint16", np.uint16)])
def test_streamed_reads_only_contributing_rows(opacity_file, atmosphere, monkeypatch, storage, dtype):
    reads = []
    read = opacities._read_packed_tables

    def record(file, tables, out, rows, start, count):
        assert out.dtype == dtype
        reads.append((tuple(rows), start, count))
        return read(file, tables, out, rows, start, count)

    monkeypatch.setattr(opacities, "_read_packed_tables", record)
    args = (opacity_file(storage), ["N2", "CO2"], [28., 44.])
    resident = Radtran(*args, opacity_mode="resident")
    streamed = Radtran(*args, opacity_mode="streamed")
    assert resident._tables.molecular.dtype == resident._tables.continuum.dtype == dtype
    pressure, temperature, mixing = atmosphere
    # Preserve both brackets even when one has zero weight.
    hot = np.full_like(temperature, 400.0)
    np.testing.assert_allclose(_spectrum(streamed, pressure, hot, mixing, tile_size=3),
                               _spectrum(resident, pressure, hot, mixing, tile_size=3), rtol=2e-13)
    assert reads == [
        ((1, 2, 4, 5, 7, 8), 0, 3), ((0, 1), 0, 3),
        ((1, 2, 4, 5, 7, 8), 3, 3), ((0, 1), 3, 3),
        ((1, 2, 4, 5, 7, 8), 6, 1), ((0, 1), 6, 1),
    ]


@pytest.mark.parametrize("storage, precision", [("log10_uint16", "float32"), ("log10_float32", "float64")])
def test_streamed_autodiff_matches_resident(opacity_file, atmosphere, storage, precision):
    from picaso.experimental_jax import Clouds

    filename = opacity_file(storage)
    args = filename, ["N2", "CO2"]
    options = dict(wavelength_range=(0.75, 1.75), precision=precision)
    resident = Radtran(*args, opacity_mode="resident", **options)
    streamed = Radtran(*args, **options, opacity_mode="streamed")
    pressure, temperature, mixing = atmosphere
    cloud_grid = np.array([0.75, 1.5])
    layer_pressure = np.sqrt(pressure[:-1] * pressure[1:])
    depth = np.broadcast_to([0.02, 0.1], (layer_pressure.size, cloud_grid.size))
    theta = jnp.zeros(4, dtype=precision)

    def spectrum(model, theta):
        warming, abundance, radius, cloud_scale = theta
        fraction = mixing[1] * jnp.exp(abundance)
        profile = Atmosphere(pressure, temperature + warming, jnp.stack((1 - fraction, fraction)))
        clouds = Clouds(cloud_grid, layer_pressure, depth * jnp.exp(cloud_scale), hole_fraction=0.3)
        return model.transmission_spectrum(
            profile, Planet(1.1 + radius, 1.2), star=Star(0.95), clouds=clouds,
            tile_size=2, exclude_mol={"CO2": "rayleigh"},
        ).transit_depth

    resident_spectrum = lambda p: spectrum(resident, p)
    streamed_spectrum = lambda p: spectrum(streamed, p)
    rtol = 3e-5 if precision == "float32" else 2e-12
    atol = 1e-14 if precision == "float32" else 1e-18
    expected = resident_spectrum(theta)
    assert expected.shape == (5,)
    np.testing.assert_allclose(spectrum(streamed, theta), expected, rtol=rtol)
    np.testing.assert_allclose(jax.jit(streamed_spectrum)(theta), expected, rtol=rtol)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(streamed_spectrum))(theta),
                               jax.jacfwd(resident_spectrum)(theta), rtol=rtol, atol=atol)

    weights = jnp.linspace(1.0, 2.0, expected.size, dtype=precision)
    loss = lambda predict, p: jnp.sum((weights * predict(p) * 1e6)**2)
    actual = jax.jit(jax.grad(lambda p: loss(streamed_spectrum, p)))(theta)
    expected_grad = jax.grad(lambda p: loss(resident_spectrum, p))(theta)
    assert np.isfinite(actual).all()
    assert np.all(np.asarray(expected_grad) != 0)
    np.testing.assert_allclose(actual, expected_grad, rtol=rtol, atol=atol)


def test_streamed_autodiff_reads_distinct_brackets_at_a_knot(opacity_file, atmosphere, monkeypatch):
    args = opacity_file("log10_uint16"), ["N2", "CO2"]
    streamed = Radtran(*args, opacity_mode="streamed")
    resident = Radtran(*args, opacity_mode="resident")
    pressure, _, mixing = atmosphere
    reads = set()
    read = streamed._source.read_packed

    def record(file, start, out, rows):
        reads.add((start, tuple(rows[0]), tuple(rows[1])))
        return read(file, start, out, rows)

    monkeypatch.setattr(streamed._source, "read_packed", record)

    def objective(model, temperature):
        depth = _spectrum(model, pressure, jnp.full(pressure.shape, temperature), mixing,
                          tile_size=3)
        return jnp.sum((depth * 1e6)**2)

    temperatures = jnp.array([230., 275.])
    transformed = jax.jit(jax.vmap(jax.value_and_grad(lambda t: objective(streamed, t))))
    expected = jax.vmap(jax.value_and_grad(lambda t: objective(resident, t)))(temperatures)
    np.testing.assert_allclose(transformed(temperatures), expected, rtol=2e-12)
    # At 275 K the right-hand bracket contributes to the derivative despite zero forward weight.
    assert reads == {(start, rows, (0, 1)) for start in (0, 3, 6)
                     for rows in ((0, 1, 3, 4, 6, 7), (1, 2, 4, 5, 7, 8))}


def test_streamed_transforms_reuse_compilation_across_row_counts(opacity_file, atmosphere, monkeypatch, caplog):
    model = Radtran(opacity_file("log10_uint16"), ["N2", "CO2"], opacity_mode="streamed")
    pressure, _, mixing = atmosphere
    row_counts = set()
    read = model._source.read_packed

    def record(file, start, out, rows):
        row_counts.add(len(rows[0]))
        return read(file, start, out, rows)

    monkeypatch.setattr(model._source, "read_packed", record)
    profiles = tuple(map(jnp.asarray, (np.full(pressure.shape, 230.), [180., 220., 275., 330., 370.])))

    def spectrum(temperature):
        return _spectrum(model, pressure, temperature, mixing, tile_size=3)

    operations = (spectrum, jax.jit(jax.jacfwd(spectrum)),
                  jax.jit(jax.grad(lambda t: jnp.sum(spectrum(t)**2))))
    for operation in operations:
        row_counts.clear()
        caplog.clear()
        with jax.log_compiles(True):
            first = jax.block_until_ready(operation(profiles[0]))
        assert any(message.startswith("Compiling ") for message in caplog.messages)
        first_counts = row_counts.copy()
        row_counts.clear()
        caplog.clear()
        with jax.log_compiles(True):
            second = jax.block_until_ready(operation(profiles[1]))
        assert first_counts and row_counts and first_counts != row_counts
        assert not [message for message in caplog.messages if message.startswith("Compiling ")]
        assert np.isfinite(first).all() and np.isfinite(second).all()


@pytest.mark.parametrize("chunk, streamed_width", [(None, 5), (3, 3), ((3, 4), 5), ((3, None), 5)])
def test_recommended_cpu_tiles(opacity_file, atmosphere, chunk, streamed_width):
    args = (opacity_file("log10_uint16", wavelength_chunk=chunk), ["N2", "CO2"], [28., 44.])
    options = dict(wavelength_range=(0.75, 1.75))
    resident = Radtran(*args, opacity_mode="resident", **options)
    streamed = Radtran(*args, **options, opacity_mode="streamed")

    assert resident._resolve_tile_size("recommended") == 5
    assert streamed._resolve_tile_size("recommended") == streamed_width
    np.testing.assert_allclose(_spectrum(streamed, *atmosphere), _spectrum(resident, *atmosphere), rtol=2e-13)


@pytest.mark.parametrize("chunk, streamed_width", [(None, 4096), (5000, 5000)])
def test_recommended_cpu_tile_width_on_a_large_grid(opacity_file, chunk, streamed_width):
    filename = opacity_file(wavelength_chunk=chunk, wavelength_count=5001)
    args = (filename, ["N2", "CO2"], [28., 44.])
    default = Radtran(*args)
    assert default._source is not None and default._source._datasets is None
    assert default._resolve_tile_size("recommended") == streamed_width
    assert Radtran(*args, opacity_mode="resident")._resolve_tile_size("recommended") == 4096
    for mode in ("streamed", "streamed_cached"):
        with Radtran(*args, opacity_mode=mode) as model:
            assert model._resolve_tile_size("recommended") == streamed_width


@pytest.mark.parametrize("mode", ["resident", "streamed"])
@pytest.mark.parametrize("options, expected", [
    ({}, 1),
    ({"cpu_opacity_unroll": 2}, 2),
    ({"cpu_opacity_unroll": 99}, 3),
    ({"cpu_opacity_unroll": "full"}, 3),
])
def test_cpu_opacity_unroll(opacity_file, atmosphere, mode, options, expected, monkeypatch):
    from picaso.experimental_jax import transmission

    filename = opacity_file()
    with h5py.File(filename, "r+") as file:
        file.copy("continuum/N2-xs", "continuum/N2-xs-second")
        del file["header/continuum_names"]
        file["header/continuum_names"] = list(file["continuum"])
    model = Radtran(filename, ["N2", "CO2"], opacity_mode=mode, **options)
    assert model._opacity_unroll == expected
    if mode == "resident":
        return

    used = []
    tile = transmission.transit_tile

    def record_unroll(tables, axes, prepared, start, width, encoding, opacity_unroll, *args):
        used.append(opacity_unroll)
        return tile(tables, axes, prepared, start, width, encoding, opacity_unroll, *args)

    monkeypatch.setattr(transmission, "transit_tile", record_unroll)
    _spectrum(model, *atmosphere, tile_size=3, exclude_mol=dict.fromkeys(model.species, "rayleigh"))
    assert used and set(used) == {expected}


@pytest.mark.parametrize("unroll, error", [(0, ValueError), (-1, ValueError), ("auto", ValueError),
                                          (1.5, TypeError), (True, TypeError)])
def test_cpu_opacity_unroll_requires_positive_integer_or_full(opacity_file, unroll, error):
    with pytest.raises(error):
        Radtran(opacity_file(), ["N2", "CO2"], cpu_opacity_unroll=unroll)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_opaque_shells_block_their_projected_disks(dtype):
    from picaso.experimental_jax.transmission import prepare_atmosphere, prepare_geometry, solve_tile

    # Use an uneven grid so copying a neighboring shell's width is detectable.
    pressure = np.array([0.001, 0.01, 0.011, 1.])
    star, radius, mass, mu, temperature = 6.957e10, 6.3781e8, 5.972167867791379e27, 28., 300.
    coefficient = 1.380649e-16 * temperature / (6.67430e-8 * mass * mu * 1.66053906660e-24)
    radii = 1 / (1 / radius + coefficient * np.log(pressure / pressure[-1]))
    # Each wavelength has one opaque shell, except the last which is clear.
    tau = 1e6 * jnp.eye(3, 4, dtype=dtype)
    for anchor in (0, 1, -1):
        inputs = (pressure, np.full(4, temperature), np.ones((1, 4)), [mu],
                  radii[anchor], mass, pressure[anchor])
        column = prepare_atmosphere(*(jnp.asarray(x, dtype=dtype) for x in inputs))
        geometry = prepare_geometry(column, jnp.asarray(star, dtype=dtype))
        depth = solve_tile(tau, geometry)
        np.testing.assert_allclose(depth, (radii / star)**2, rtol=1e-6 if dtype == jnp.float32 else 2e-14)


def test_species_requires_sequence_of_names(opacity_file):
    path = opacity_file()
    with pytest.raises(TypeError, match="sequence of species"):
        Radtran(path, "CO")
    for invalid in ([""], ["  "], [1]):
        with pytest.raises(ValueError, match="species names"):
            Radtran(path, invalid)


@pytest.mark.parametrize("mode", ["streamed", "streamed_cached", "resident"])
def test_selected_opacity_tables(opacity_file, mode):
    path = opacity_file()
    with Radtran(path, ["He", "CO2", "N2"], opacity_mode=mode) as model:
        assert model.molecular_species == ("CO2",)
        assert model.continuum_processes == ("N2-N2", "N2-xs")
    with Radtran(path, ["He"], opacity_mode=mode) as model:
        assert model.molecular_species == ()
        assert model.continuum_processes == ()


def test_host_input_validation(opacity_file, atmosphere):
    model = Radtran(opacity_file(), ["N2", "CO2"])
    p, t, x = atmosphere
    column = Atmosphere(*atmosphere)
    planet, star = Planet(1., 1.), Star(1.)
    empty = x.copy()
    empty[:, 0] = 0.
    for bad, message in (
        (column._replace(pressures=p[::-1]), "strictly increasing"),
        (column._replace(pressures=[0., *p[1:]]), "pressures"),
        (column._replace(temperatures=t * np.nan), "temperatures"),
        (column._replace(temperatures=-t), "temperatures"),
        (column._replace(mixing_ratios=-x), "mixing ratios"),
        (column._replace(mixing_ratios=empty), "mixing ratios"),
        (column._replace(reference_pressure=0.), "reference pressure"),
    ):
        with pytest.raises(ValueError, match=message):
            model.transmission_spectrum(bad, planet, star=star)
    with pytest.raises(ValueError, match="planet mass"):
        model.thermal_spectrum(column, Planet(1., 0.))
    with pytest.raises(ValueError, match="planet radius"):
        model.reflected_spectrum(column, Planet(np.inf, 1.))
    with pytest.raises(ValueError, match="stellar radius"):
        model.transmission_spectrum(column, planet, star=Star(-1.))
