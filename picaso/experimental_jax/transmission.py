"""Tiled JAX transmission geometry and radiative transfer."""

from functools import partial
from inspect import signature

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from .atmosphere import _AMU, _R_EARTH_CGS, prepare_atmosphere
from .opacity_kernels import (
    OpacityTile, accumulate_gas_tau, interpolate_tile, map_wavelength_tiles, prepare_interpolation,
    rayleigh_tau, spectral_brackets,
)
from .rayleigh import cross_sections

# JAX 0.4.26 used sequential batching by default for pure callbacks.
_CALLBACK_BATCHING = (
    {"vmap_method": "sequential"} if "vmap_method" in signature(jax.pure_callback).parameters else {}
)


def prepare_geometry(atmosphere, star_radius):
    scaled = atmosphere.radius.dtype == jnp.float32
    radius_unit = _R_EARTH_CGS if scaled else 1.0
    z = atmosphere.radius / radius_unit
    star_radius = star_radius / radius_unit
    tangent = z[1:, None]
    index = jnp.arange(z.size - 1)
    outer = z[:-1][None, :]
    inner = z[1:][None, :]
    # Mask before sqrt so the derivative never evaluates a tangent or invalid chord.
    reaches = index[None, :] <= index[:, None]
    crosses = index[None, :] < index[:, None]
    if scaled:
        # Sum thicknesses to each tangent and rationalize the difference of roots.
        thickness = atmosphere.layer_dz / radius_unit
        radial_difference = jnp.cumsum(jnp.where(reaches, thickness, 0.0)[:, ::-1], axis=1)[:, ::-1]
        inner_difference = jnp.pad(radial_difference[:, 1:], ((0, 0), (0, 1)))
        outer_length = jnp.sqrt(jnp.where(reaches, radial_difference * (outer + tangent), 1.0))
        inner_length = jnp.sqrt(jnp.where(crosses, inner_difference * (inner + tangent), 1.0))
        length_sum = outer_length + jnp.where(crosses, inner_length, 0.0)
        chord = jnp.where(reaches, thickness * (outer + inner) / length_sum, 0.0)
    else:
        outer_length = jnp.sqrt(jnp.where(reaches, (outer - tangent) * (outer + tangent), 1.0))
        inner_length = jnp.sqrt(jnp.where(crosses, (inner - tangent) * (inner + tangent), 1.0))
        chord = jnp.where(reaches, outer_length - jnp.where(crosses, inner_length, 0.0), 0.0)
    scale = (2.0 * _AMU * radius_unit) * atmosphere.layer_mubar * atmosphere.chord_density / atmosphere.column_mass
    annuli = 2.0 * z[1:] * (atmosphere.level_dz[1:] / radius_unit) / star_radius**2
    return chord * scale, annuli, (z[-1] / star_radius)**2


def solve_tile(vertical_tau, geometry):
    """Return transit depths for one tile, with vertical tau shaped (layer, wavelength)."""
    chord, annuli, surface_depth = geometry
    return surface_depth + annuli @ (-jnp.expm1(-(chord @ vertical_tau)))


@jax.jit
def prepare_spectrum(axes, species_mu, pressure, temperature, mixing,
                     radius, mass, star_radius, reference):
    atmosphere = prepare_atmosphere(pressure, temperature, mixing, species_mu,
                                    radius, mass, reference)
    return atmosphere, prepare_geometry(atmosphere, star_radius), prepare_interpolation(axes, atmosphere)


@partial(jax.jit, static_argnames=("width", "opacity_unroll"))
def transit_tile(tables, axes, prepared, start, width, encoding=None, opacity_unroll=1, mask=None,
                 cloud=None, cloud_start=0):
    atmosphere, geometry, interpolation = prepared
    rayleigh = rayleigh_tau(tables, atmosphere, start, width, mask)
    tau = accumulate_gas_tau(rayleigh, tables, axes, atmosphere, interpolation, start, width, encoding,
                             opacity_unroll, mask)
    if cloud is None:
        return solve_tile(tau, geometry)
    opd, brackets, patch = cloud
    opd = interpolate_tile(opd, brackets, cloud_start, width)
    cloudy = solve_tile(tau + opd, geometry)
    if patch is None:
        return cloudy
    fraction, scale = patch
    hole = solve_tile(tau if scale is None else tau + scale * opd, geometry)
    return (1.0 - fraction) * cloudy + fraction * hole


@partial(jax.jit, static_argnames=("tile_size", "opacity_unroll"))
def resident_spectrum(tables, axes, species_mu, wavelength, pressure, temperature,
                      mixing, radius, mass, star_radius, reference, tile_size, encoding,
                      opacity_unroll=1, mask=None, cloud=None):
    prepared = prepare_spectrum(axes, species_mu, pressure, temperature, mixing,
                                radius, mass, star_radius, reference)
    cloud_opacity = None
    if cloud is not None:
        grid, opd, patch = cloud
        cloud_opacity = opd, spectral_brackets(grid, wavelength, tile_size), patch

    @partial(jax.checkpoint, static_argnums=(1,))
    def compute(start, width):
        return transit_tile(tables, axes, prepared, start, width, encoding, opacity_unroll, mask,
                            cloud_opacity, start)

    return map_wavelength_tiles(compute, wavelength.size, tile_size)


@partial(jax.jit, static_argnames=("source", "species", "tile_size", "opacity_unroll"))
def differentiable_streamed_spectrum(source, species, axes, species_mu, wavelength, inputs,
                                     tile_size, encoding, opacity_unroll, mask, cloud):
    """Read fixed-shape opacity tiles from a read-only file inside the JAX loop."""
    atmosphere, geometry, interpolation = prepare_spectrum(axes, species_mu, *inputs)
    wavelengths = jnp.pad(wavelength, (0, -wavelength.size % tile_size), constant_values=jnp.inf)
    starts = jnp.arange(wavelengths.size // tile_size) * tile_size
    cloud_opacity = None
    if cloud is not None:
        grid, opd, patch = cloud
        cloud_opacity = opd, spectral_brackets(grid, wavelength, tile_size), patch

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
    prepared = atmosphere, geometry, tuple(packed)
    dtype = np.dtype(wavelength.dtype)
    layout = source.allocate_packed(tile_size, selected)
    result_spec = jax.tree_util.tree_map(
        lambda table: jax.ShapeDtypeStruct(table.shape, dtype if table.dtype.kind == "f" else table.dtype),
        layout,
    )

    def read_tile(start, *rows):
        # Only integer offsets and row IDs cross the callback boundary.
        rows = tuple(np.asarray(row) for row in rows)
        tables = source.allocate_packed(tile_size, rows)
        used = tuple(row[row >= 0] for row in rows)
        with source.open() as file:
            source.read_packed(file, int(start), tables, used)
        return jax.tree_util.tree_map(
            lambda table, spec: table.astype(spec.dtype, copy=False), tables, result_spec,
        )

    @jax.checkpoint
    def compute(start):
        # Including the read in the checkpoint lets the backward pass reread
        # each tile instead of retaining the opacity arrays from the forward pass.
        gas = jax.pure_callback(read_tile, result_spec, start, *selected, **_CALLBACK_BATCHING)
        wave = lax.dynamic_slice_in_dim(wavelengths, start, tile_size)
        tables = OpacityTile(*gas, cross_sections(wave, species))
        return transit_tile(tables, axes, prepared, 0, tile_size, encoding,
                            opacity_unroll, mask, cloud_opacity, start)

    return lax.map(compute, starts).reshape(-1)[:wavelength.size]
