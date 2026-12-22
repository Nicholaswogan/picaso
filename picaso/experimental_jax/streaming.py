"""Fixed-shape host opacity reads for differentiable CPU spectra."""

from inspect import signature

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from .opacities import OpacityTables
from .opacity_kernels import OpacityTile
from .rayleigh import cross_sections

# JAX 0.4.26 used sequential batching by default for pure callbacks.
_CALLBACK_BATCHING = (
    {"vmap_method": "sequential"} if "vmap_method" in signature(jax.pure_callback).parameters else {}
)


def stream_tiles(source, species, axes, wavelength, interpolation, tile_size, evaluate):
    """Read only the selected rows and recompute each tile in reverse mode."""
    wavelengths = jnp.pad(wavelength, (0, -wavelength.size % tile_size), constant_values=jnp.inf)
    starts = jnp.arange(wavelengths.size // tile_size) * tile_size
    row_counts = (axes.pressure_log10.size * axes.temperature.size, axes.continuum_temperature.size)
    selected, packed = [], []
    for interp, row_count in zip(interpolation, row_counts):
        if interp is None:
            selected.append(jnp.empty(0, dtype=jnp.int32))
            packed.append(None)
        else:
            rows, *weights = interp
            # Preserve both brackets even at zero or unit weight. A bracket
            # absent from the forward value can still affect its derivative.
            rows = rows.astype(jnp.int32)
            indices, inverse = jnp.unique(
                rows, return_inverse=True, size=min(rows.size, row_count), fill_value=-1,
            )
            selected.append(indices)
            packed.append((inverse.reshape(rows.shape), *weights))
    shapes = source.packed_shapes(tile_size, selected)
    result_spec = OpacityTables(*(jax.ShapeDtypeStruct(shape, source.opacity_dtype) for shape in shapes))

    def read_tile(start, *rows):
        # Only integer offsets and row IDs cross the callback boundary.
        tables = OpacityTables(*(np.zeros(shape, dtype=source.opacity_dtype) for shape in shapes))
        rows = tuple(np.asarray(row) for row in rows)
        used = tuple(row[row >= 0] for row in rows)
        with source.open_tile() as file:
            source.read_packed(file, int(start), tables, used)
        return tables

    @jax.checkpoint
    def compute(start):
        # Including the read in the checkpoint lets the backward pass reread
        # each tile instead of retaining the opacity arrays from the forward pass.
        gas = jax.pure_callback(read_tile, result_spec, start, *selected, **_CALLBACK_BATCHING)
        wave = lax.dynamic_slice_in_dim(wavelengths, start, tile_size)
        tables = OpacityTile(*gas, cross_sections(wave, species))
        return evaluate(tables, tuple(packed), start)

    return lax.map(compute, starts).reshape(-1)[:wavelength.size]
