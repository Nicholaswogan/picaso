"""JAX hydrostatic preparation and tiled 1D transit calculations."""

from functools import partial
from math import log
from typing import NamedTuple, Optional

import jax
from jax import lax
import jax.numpy as jnp

_KB = 1.380649e-16
_AMU = 1.66053906660e-24
_G = 6.67430e-8
_LOG10 = log(10.0)
_R_EARTH_CGS = 6.3781e8


class OpacityTile(NamedTuple):
    molecular: jax.Array
    continuum: jax.Array
    rayleigh: jax.Array


class _OpacityFactors(NamedTuple):
    mixing: jax.Array
    log_column: jax.Array
    log_density: jax.Array
    log_density_path: jax.Array


class PreparedAtmosphere(NamedTuple):
    radius: jax.Array
    level_dz: jax.Array
    layer_dz: jax.Array
    layer_pressure: jax.Array
    layer_temperature: jax.Array
    chord_density: jax.Array
    layer_mubar: jax.Array
    column_mass: jax.Array
    species_density: jax.Array
    species_column: jax.Array
    opacity_factors: Optional[_OpacityFactors] = None


def prepare_atmosphere(pressure_bar, temperature, mixing, species_mu, radius, mass, reference_bar):
    scaled = pressure_bar.dtype == jnp.float32
    pressure = pressure_bar * 1e6
    mixing = mixing / mixing.sum(axis=0)
    layer_mixing = 0.5 * (mixing[:, :-1] + mixing[:, 1:])
    mu = species_mu @ mixing
    layer_mu = species_mu @ layer_mixing
    anchor = jnp.minimum(jnp.searchsorted(pressure_bar, reference_bar), pressure.size - 1)
    index = jnp.arange(pressure.size - 1)
    radius_unit = _R_EARTH_CGS if scaled else 1.0
    gravity_scale = (_G / radius_unit**2) * mass
    log_steps = (jnp.log1p(jnp.diff(pressure_bar) / pressure_bar[:-1])
                 if scaled else jnp.log(pressure[1:] / pressure[:-1]))
    kT_over_mass = (_KB / (_AMU * radius_unit)) * temperature / mu

    # In reciprocal radius, d(1/r)/dln(P) = kT/(G M mu). Use the
    # temperature and molecular mass at the endpoint closer to the anchor.
    endpoint = jnp.where(index < anchor, kT_over_mass[1:], kT_over_mass[:-1])
    increments = (endpoint / gravity_scale) * log_steps
    integral = jnp.pad(jnp.cumsum(increments), (1, 0))
    inverse_radius = radius_unit / radius + (integral - integral[anchor])
    # A nonpositive reciprocal radius has no finite hydrostatic solution.
    inverse_radius = jnp.where(inverse_radius > 0, inverse_radius, jnp.nan)
    radii = 1.0 / inverse_radius
    # Recover thickness directly from the reciprocal increment to avoid
    # subtracting two nearly equal radii, especially in float32.
    thickness = increments / (inverse_radius[:-1] * inverse_radius[1:])
    levels = jnp.arange(pressure.size)
    # Legacy endpoint gravity and level thickness conventions for transmission.
    used = ((levels >= anchor) & (levels < pressure.size - 1)) | ((levels <= anchor) & (levels > 0))
    gravity = jnp.where(used, gravity_scale / radii**2, 0.0)
    layer_gravity = 0.5 * (gravity[:-1] + gravity[1:])
    dz = jnp.where(levels <= anchor, jnp.pad(thickness, (1, 0)), jnp.pad(thickness, (0, 1)))
    dz = dz.at[0].set(dz[1])
    dz = dz.at[-1].set(dz[-2])
    layer_pressure = (jnp.sqrt(pressure_bar[:-1]) * jnp.sqrt(pressure_bar[1:]) * 1e6
                      if scaled else jnp.sqrt(pressure[:-1] * pressure[1:]))
    layer_temperature = 0.5 * (temperature[:-1] + temperature[1:])
    density = layer_pressure / (_KB * layer_temperature)
    # Both PICASO transit drivers use the outer level's P/T along each chord.
    chord_density = pressure[:-1] / (_KB * temperature[:-1])
    column_mass = (jnp.diff(pressure_bar) * 1e6 if scaled else jnp.diff(pressure)) / layer_gravity
    layer_dz = thickness * radius_unit
    if scaled:
        log_column = jnp.log(column_mass) - jnp.log(layer_mu) - log(_AMU)
        log_density = jnp.log(density)
        factors = _OpacityFactors(layer_mixing, log_column, log_density,
                                  log_density + jnp.log(layer_dz))
        species_column = layer_mixing * ((column_mass / layer_mu) * (1.0 / _AMU))
    else:
        factors = None
        species_column = layer_mixing * column_mass / (layer_mu * _AMU)
    return PreparedAtmosphere(radii * radius_unit, dz * radius_unit, layer_dz, layer_pressure,
                              layer_temperature, chord_density, layer_mu, column_mass,
                              layer_mixing * density, species_column, factors)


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


def _bracket(grid, values):
    if grid.size == 1:
        index = jnp.zeros(values.shape, dtype=jnp.int32)
        return index, index, jnp.zeros_like(values)
    right = jnp.clip(jnp.searchsorted(grid, values, side="right"), 1, grid.size - 1)
    left = right - 1
    weight = jnp.clip((values - grid[left]) / (grid[right] - grid[left]), 0.0, 1.0)
    return left, right, weight


@partial(jax.jit, static_argnames=("width",))
def cloud_brackets(grid, wavelength, width):
    if grid.size == 1:
        return None
    # The last RT tile can extend beyond the selected wavelength grid.
    padded = jnp.pad(wavelength, (0, -wavelength.size % width), mode="edge")
    return _bracket(grid, padded)


def prepare_interpolation(axes, atmosphere):
    molecular, continuum = None, None
    if axes.molecular_species.size:
        p0, p1, wp = _bracket(axes.pressure_log10, jnp.log10(atmosphere.layer_pressure * 1e-6))
        t0, t1, wt = _bracket(axes.temperature, atmosphere.layer_temperature)
        rows = (jnp.stack((p0, p1))[:, None, :] * axes.temperature.size
                + jnp.stack((t0, t1))[None, :, :])
        molecular = rows, wp, wt
    if axes.continuum_primary.size:
        t0, t1, wt = _bracket(axes.continuum_temperature, atmosphere.layer_temperature)
        continuum = jnp.stack((t0, t1)), wt
    return molecular, continuum


def _log_interpolated(values, encoding, index):
    if encoding is None:
        return _LOG10 * values
    # Affine decoding commutes with interpolation, and the coefficients give ln(opacity).
    scale, offset = encoding[index]
    return values * scale + offset


def opacity_tile(tables, axes, atmosphere, interpolation, start, width, encoding, opacity_unroll=1,
                 mask=None):
    """Interpolate an opacity tile and form vertical depth shaped (layer, wavelength).

    Keeping wavelength as the minor axis makes table reads, ``exp``, and the
    accumulation into tau contiguous along wavelength.
    """
    molecular_interp, continuum_interp = interpolation
    molecular_encoding, continuum_encoding = (None, None) if encoding is None else encoding
    factors = atmosphere.opacity_factors
    rayleigh = lax.dynamic_slice_in_dim(tables.rayleigh, start, width, axis=-1)
    rayleigh_columns = atmosphere.species_column
    if mask is not None:
        rayleigh_columns = jnp.where(mask.rayleigh[:, None], rayleigh_columns, 0.0)
    tau = rayleigh_columns.T @ rayleigh

    def add_molecular(i, tau):
        rows, wp, wt = molecular_interp
        table = lax.dynamic_slice_in_dim(tables.molecular[i], start, width, axis=-1)
        table = table.reshape(-1, width)
        at_t0 = (1.0 - wp[:, None]) * table[rows[0, 0]] + wp[:, None] * table[rows[1, 0]]
        at_t1 = (1.0 - wp[:, None]) * table[rows[0, 1]] + wp[:, None] * table[rows[1, 1]]
        log_sigma = _log_interpolated(
            (1.0 - wt[:, None]) * at_t0 + wt[:, None] * at_t1, molecular_encoding, i,
        )
        species = axes.molecular_species[i]
        if mask is not None:
            log_sigma = jnp.where(mask.line[species], log_sigma, -jnp.inf)
        if factors is not None:
            # Combine exponents before exp, preserving the linear abundance factor.
            return tau + jnp.exp(log_sigma + factors.log_column[:, None]) * factors.mixing[species][:, None]
        return tau + jnp.exp(log_sigma) * atmosphere.species_column[species][:, None]

    def add_continuum(i, tau):
        (left, right), weight = continuum_interp
        table = lax.dynamic_slice_in_dim(tables.continuum[i], start, width, axis=-1)
        log_sigma = _log_interpolated(
            (1.0 - weight[:, None]) * table[left] + weight[:, None] * table[right], continuum_encoding, i,
        )
        primary_species = axes.continuum_primary[i]
        secondary = axes.continuum_secondary[i]
        if mask is not None:
            active = mask.continuum[primary_species] & ((secondary < 0) | mask.continuum[secondary])
            log_sigma = jnp.where(active, log_sigma, -jnp.inf)
        if factors is not None:
            log_path = factors.log_density_path + jnp.where(secondary >= 0, factors.log_density, 0.0)
            primary = factors.mixing[primary_species]
            partner = jnp.where(secondary >= 0, factors.mixing[secondary], 1.0)
            # Apply each abundance to the scaled opacity to avoid underflow.
            return tau + jnp.exp(log_sigma + log_path[:, None]) * primary[:, None] * partner[:, None]
        primary = atmosphere.species_density[primary_species]
        partner = jnp.where(secondary >= 0, atmosphere.species_density[secondary], 1.0)
        return tau + jnp.exp(log_sigma) * (primary * partner * atmosphere.layer_dz)[:, None]

    # Groups give XLA a chance to fuse several additions into one write of tau.
    molecular_count = tables.molecular.shape[0]
    continuum_count = tables.continuum.shape[0]
    if molecular_count:
        tau = lax.fori_loop(0, molecular_count, add_molecular, tau,
                            unroll=min(opacity_unroll, molecular_count))
    if continuum_count:
        tau = lax.fori_loop(0, continuum_count, add_continuum, tau,
                            unroll=min(opacity_unroll, continuum_count))
    return tau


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
    tau = opacity_tile(tables, axes, atmosphere, interpolation, start, width, encoding, opacity_unroll, mask)
    if cloud is None:
        return solve_tile(tau, geometry)
    opd, brackets, patch = cloud
    if brackets is not None:
        left, right, weight = (
            lax.dynamic_slice_in_dim(array, cloud_start, width) for array in brackets
        )
        opd = (1.0 - weight) * opd[:, left] + weight * opd[:, right]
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
    starts = jnp.arange(tables.rayleigh.shape[-1] // tile_size) * tile_size
    cloud_opacity = None
    if cloud is not None:
        grid, opd, patch = cloud
        cloud_opacity = opd, cloud_brackets(grid, wavelength, tile_size), patch

    @jax.checkpoint
    def compute(start):
        return transit_tile(tables, axes, prepared, start, tile_size, encoding, opacity_unroll, mask,
                            cloud_opacity, start)

    tiled = lax.map(compute, starts)
    return tiled.reshape(-1)[:wavelength.size]
