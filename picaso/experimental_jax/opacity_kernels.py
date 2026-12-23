"""Shared JAX interpolation and vertical optical depths for a wavelength tile."""

from functools import partial
from math import log
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from .atmosphere import prepare_atmosphere

_LOG10 = log(10.0)


class OpacityTile(NamedTuple):
    molecular: jax.Array
    continuum: jax.Array
    rayleigh: jax.Array


def map_wavelength_tiles(compute, wavelength_count, tile_size):
    """Map full-width resident tiles and evaluate an unpadded tail if needed."""
    full_tiles, tail = divmod(wavelength_count, tile_size)
    starts = jnp.arange(full_tiles) * tile_size
    spectrum = lax.map(lambda start: compute(start, tile_size), starts).reshape(-1)
    if tail:
        spectrum = jnp.concatenate((spectrum, compute(full_tiles * tile_size, tail)))
    return spectrum


def _bracket(grid, values, *, inverse=False):
    if grid.size == 1:
        index = jnp.zeros(values.shape, dtype=jnp.int32)
        return index, index, jnp.zeros_like(values)
    right = jnp.clip(jnp.searchsorted(grid, values, side="right"), 1, grid.size - 1)
    left = right - 1
    low, high = grid[left], grid[right]
    # Use the selected interval's full derivative at a knot. jnp.clip
    # would halve it at equality. Outside the table the slope is zero.
    x = jnp.where(values < low, low, jnp.where(values > high, high, values))
    weight = (x - low) / (high - low)
    if inverse:
        # (1/x - 1/low) / (1/high - 1/low), avoiding reciprocal differences.
        weight = weight * (high / x)
    return left, right, weight


class _WavenumberGrid(NamedTuple):
    """Mark a PICASO cloud grid in cm^-1 for interpolation inside each tile."""

    values: jax.Array


@partial(jax.jit, static_argnames=("width",))
def spectral_brackets(grid, wavelength, width):
    if isinstance(grid, _WavenumberGrid):
        grid = grid.values
        wavelength = 1.e4 / wavelength
    if grid.size == 1:
        return None
    # The last RT tile can extend beyond the selected wavelength grid.
    padded = jnp.pad(wavelength, (0, -wavelength.size % width), mode="edge")
    return _bracket(grid, padded)


def interpolate_tile(values, brackets, start, width):
    if brackets is None:
        return values
    left, right, weight = (lax.dynamic_slice_in_dim(array, start, width) for array in brackets)
    return (1.0 - weight) * values[..., left] + weight * values[..., right]


def prepare_interpolation(axes, atmosphere):
    molecular, continuum = None, None
    if axes.molecular_species.size:
        p0, p1, wp = _bracket(axes.pressure_log10, jnp.log10(atmosphere.layer_pressure * 1e-6))
        t0, t1, wt = _bracket(axes.temperature, atmosphere.layer_temperature, inverse=True)
        rows = (jnp.stack((p0, p1))[:, None, :] * axes.temperature.size
                + jnp.stack((t0, t1))[None, :, :])
        molecular = rows, wp, wt
    if axes.continuum_primary.size:
        t0, t1, wt = _bracket(axes.continuum_temperature, atmosphere.layer_temperature, inverse=True)
        continuum = jnp.stack((t0, t1)), wt
    return molecular, continuum


def _log_interpolated(values, encoding, index):
    if encoding is None:
        return _LOG10 * values
    # Affine decoding commutes with interpolation, and the coefficients give ln(opacity).
    scale, offset = encoding[index]
    return values * scale + offset


def rayleigh_tau(tables, atmosphere, start, width, mask=None):
    rayleigh = lax.dynamic_slice_in_dim(tables.rayleigh, start, width, axis=-1)
    rayleigh_columns = atmosphere.species_column
    if mask is not None:
        rayleigh_columns = jnp.where(mask.rayleigh[:, None], rayleigh_columns, 0.0)
    return rayleigh_columns.T @ rayleigh


def _species_tile(table, index, start, width):
    # Slice both axes at once. Indexing the species first can make reverse
    # mode save a full spectrum for every iteration of the species loop.
    grid = table.shape[1:-1]
    offsets = (index,) + (0,) * len(grid) + (start,)
    return lax.dynamic_slice(table, offsets, (1, *grid, width))[0]


def _accumulate_species(count, add, tau, unroll):
    # For repeated groups, recompute each contribution in reverse mode
    # instead of saving interpolation intermediates for every species.
    # Leave a single unrolled group and any remainder free to fuse.
    if count // unroll > 1:
        add = jax.checkpoint(add, prevent_cse=False)
    return lax.fori_loop(0, count, add, tau, unroll=min(unroll, count))


def accumulate_gas_tau(tau, tables, axes, atmosphere, interpolation, start, width, encoding,
                       opacity_unroll=1, mask=None):
    """Accumulate absorption into a vertical optical depth tile (layer, wavelength).

    Keeping wavelength as the minor axis makes table reads, ``exp``, and the
    accumulation into tau contiguous along wavelength.
    """
    molecular_interp, continuum_interp = interpolation
    molecular_encoding, continuum_encoding = (None, None) if encoding is None else encoding
    factors = atmosphere.opacity_factors

    def add_molecular(i, tau):
        rows, wp, wt = molecular_interp
        table = _species_tile(tables.molecular, i, start, width)
        table = table.reshape(-1, width)
        at_t0 = (1.0 - wp[:, None]) * table[rows[0, 0]] + wp[:, None] * table[rows[1, 0]]
        at_t1 = (1.0 - wp[:, None]) * table[rows[0, 1]] + wp[:, None] * table[rows[1, 1]]
        log_sigma = _log_interpolated(
            (1.0 - wt[:, None]) * at_t0 + wt[:, None] * at_t1, molecular_encoding, i,
        )
        if mask is not None:
            log_sigma = jnp.where(mask.line[axes.molecular_species[i]], log_sigma, -jnp.inf)
        if factors is not None:
            # Combine exponents before exp, preserving the linear abundance factor.
            log_sigma = log_sigma + factors.log_column[:, None]
        return tau + jnp.exp(log_sigma) * molecular_amounts[i, :, None]

    def add_continuum(i, tau):
        (left, right), weight = continuum_interp
        table = _species_tile(tables.continuum, i, start, width)
        log_sigma = _log_interpolated(
            (1.0 - weight[:, None]) * table[left] + weight[:, None] * table[right], continuum_encoding, i,
        )
        primary_species = axes.continuum_primary[i]
        secondary = axes.continuum_secondary[i]
        if mask is not None:
            active = mask.continuum[primary_species] & ((secondary < 0) | mask.continuum[secondary])
            log_sigma = jnp.where(active, log_sigma, -jnp.inf)
        # All processes use the primary column. H-ff and H2- use the
        # layer electron density, ordinary CIA the pressure-averaged density.
        free_free = axes.continuum_free_free[i]
        partner = jnp.where(secondary >= 0, atmosphere.layer_mixing[secondary], 1.0)
        if factors is not None:
            log_density = jnp.where(free_free, factors.log_density, factors.log_cia_density)
            log_path = factors.log_column + jnp.where(secondary >= 0, log_density, 0.0)
            primary = atmosphere.layer_mixing[primary_species]
            # Apply each abundance to the scaled opacity to avoid underflow.
            return tau + jnp.exp(log_sigma + log_path[:, None]) * primary[:, None] * partner[:, None]
        primary = atmosphere.species_column[primary_species]
        density = jnp.where(free_free, atmosphere.density, atmosphere.cia_density)
        path = primary * jnp.where(secondary >= 0, partner * density, 1.0)
        return tau + jnp.exp(log_sigma) * path[:, None]

    # Groups give XLA a chance to fuse several additions into one write of tau.
    molecular_count = tables.molecular.shape[0]
    continuum_count = tables.continuum.shape[0]
    if molecular_count:
        # Gather once so reverse mode avoids a chain of dynamic species
        # updates that can fault on CUDA when the loop is fully unrolled.
        amounts = atmosphere.layer_mixing if factors is not None else atmosphere.species_column
        molecular_amounts = amounts[axes.molecular_species]
        tau = _accumulate_species(molecular_count, add_molecular, tau, opacity_unroll)
    if continuum_count:
        tau = _accumulate_species(continuum_count, add_continuum, tau, opacity_unroll)
    return tau


@jax.jit
def prepare_column_optics(axes, species_mu, pressure, temperature, mixing, radius, mass, reference):
    atmosphere = prepare_atmosphere(pressure, temperature, mixing, species_mu, radius, mass, reference)
    return atmosphere, prepare_interpolation(axes, atmosphere)


def prepare_scattering_grids(cloud, surface, wavelength, tile_size):
    if cloud is not None:
        grid, properties, patch = cloud
        cloud = properties, spectral_brackets(grid, wavelength, tile_size), patch
    grid, reflectance = surface
    surface = reflectance, None if grid is None else spectral_brackets(grid, wavelength, tile_size)
    return cloud, surface
