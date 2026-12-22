import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax import Atmosphere, Clouds, Phase, Planet, Radtran, Surface


@pytest.mark.parametrize("mode", ["thermal", "reflected"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_streamed_scattering_autodiff_reuses_compilation(opacity_file, atmosphere, monkeypatch, caplog,
                                                        mode, precision):
    args = opacity_file("log10_uint16"), ["N2", "CO2"]
    streamed = Radtran(*args, opacity_mode="streamed", precision=precision)
    resident = Radtran(*args, opacity_mode="resident", precision=precision)
    pressure, _, mixing = atmosphere
    cloud_wave = np.array([0.65, 1.7])
    layers = np.sqrt(pressure[:-1] * pressure[1:])
    depth = np.full((layers.size, cloud_wave.size), 0.06)
    reads = set()
    read = streamed._source.read_packed

    def record(file, start, out, rows):
        reads.add(len(rows[0]))
        return read(file, start, out, rows)

    monkeypatch.setattr(streamed._source, "read_packed", record)

    def spectrum(model, parameters):
        profiles = parameters[:-3]
        cloud_scale, reflectance, phase = parameters[-3:]
        column = Atmosphere(pressure, profiles, mixing)
        clouds = Clouds(cloud_wave, layers, depth * cloud_scale, np.full_like(depth, 0.7),
                        np.full_like(depth, 0.5), hole_fraction=0.3)
        surface = Surface(True, reflectance)
        if mode == "thermal":
            return model.thermal_spectrum(
                column, Planet(1., 1.), clouds=clouds, surface=surface, tile_size=3,
            ).flux
        return model.reflected_spectrum(
            column, Planet(1., 1.), clouds=clouds, surface=surface, tile_size=3,
            phase=Phase(phase, 3, 2), angle_group=2,
        ).albedo

    def operations(model):
        predict = lambda p: spectrum(model, p)
        return predict, jax.jit(jax.jacfwd(predict)), jax.jit(jax.grad(lambda p: predict(p).mean()))

    inputs = tuple(jnp.asarray(profile + [1., 0.25, 0.7], dtype=precision) for profile in
                   ([230.] * 5, [180., 220., 275., 330., 370.]))
    rtol = 2e-4 if precision == "float32" else 3e-11
    for operation, reference in zip(operations(streamed), operations(resident)):
        expected = [reference(parameters) for parameters in inputs]
        reads.clear()
        caplog.clear()
        with jax.log_compiles(True):
            first = jax.block_until_ready(operation(inputs[0]))
        assert any(message.startswith("Compiling ") for message in caplog.messages)
        first_reads = reads.copy()
        reads.clear()
        caplog.clear()
        with jax.log_compiles(True):
            second = jax.block_until_ready(operation(inputs[1]))
        assert first_reads and reads and first_reads != reads
        assert not [message for message in caplog.messages if message.startswith("Compiling ")]
        for actual, target in zip((first, second), expected):
            assert np.isfinite(actual).all()
            atol = rtol * 0.01 * np.max(np.abs(target))
            np.testing.assert_allclose(actual, target, rtol=rtol, atol=atol)
