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


def prepare_atmosphere(pressure_bar, temperature, mixing, species_mu, radius, mass, reference_bar,
                       hydrostatic_unroll=1):
    scaled = pressure_bar.dtype == jnp.float32
    pressure = pressure_bar * 1e6
    mixing = mixing / mixing.sum(axis=0)
    layer_mixing = 0.5 * (mixing[:, :-1] + mixing[:, 1:])
    mu = species_mu @ mixing
    layer_mu = species_mu @ layer_mixing
    anchor = jnp.minimum(jnp.searchsorted(pressure_bar, reference_bar), pressure.size - 1)
    index = jnp.arange(pressure.size - 1)
    radius_unit = _R_EARTH_CGS if scaled else 1.0
    # Integrate height offsets and normalize gravity in float32.
    origin = radius / radius_unit if scaled else 0.0
    initial = jnp.zeros_like(radius) if scaled else radius
    gravity_scale = (_G / radius_unit**2) * mass
    log_steps = (jnp.log1p(jnp.diff(pressure_bar) / pressure_bar[:-1])
                 if scaled else jnp.log(pressure[1:] / pressure[:-1]))
    kT_over_mass = (_KB / (_AMU * radius_unit)) * temperature / mu

    def step(r, values):
        scale, log_step, active = values
        dz = jnp.where(active, scale * ((r + origin)**2 / gravity_scale) * log_step, 0.0)
        return r - dz, (r, dz)

    deepest_radius, (upper_r, upper_dz) = lax.scan(
        step, initial, (kT_over_mass[:-1], log_steps, index >= anchor), unroll=hydrostatic_unroll,
    )
    highest_radius, (lower_r, lower_dz) = lax.scan(
        step, initial, (kT_over_mass[1:], -log_steps, index < anchor), reverse=True,
        unroll=hydrostatic_unroll,
    )
    levels = jnp.arange(pressure.size)
    radii = jnp.where(levels < anchor, jnp.concatenate((highest_radius[None], lower_r)),
                      jnp.concatenate((upper_r, deepest_radius[None])))
    # Legacy endpoint gravity and level thickness conventions for transmission.
    used = ((levels >= anchor) & (levels < pressure.size - 1)) | ((levels <= anchor) & (levels > 0))
    radii = radii + origin
    gravity = jnp.where(used, gravity_scale / radii**2, 0.0)
    layer_gravity = 0.5 * (gravity[:-1] + gravity[1:])
    dz = jnp.where((levels <= anchor) & (levels > 0),
                   -jnp.pad(lower_dz, (1, 0)), jnp.pad(upper_dz, (0, 1)))
    dz = dz.at[0].set(dz[1])
    dz = dz.at[-1].set(dz[-2])
    layer_pressure = (jnp.sqrt(pressure_bar[:-1]) * jnp.sqrt(pressure_bar[1:]) * 1e6
                      if scaled else jnp.sqrt(pressure[:-1] * pressure[1:]))
    layer_temperature = 0.5 * (temperature[:-1] + temperature[1:])
    density = layer_pressure / (_KB * layer_temperature)
    # Both PICASO transit drivers use the outer level's P/T along each chord.
    chord_density = pressure[:-1] / (_KB * temperature[:-1])
    column_mass = (jnp.diff(pressure_bar) * 1e6 if scaled else jnp.diff(pressure)) / layer_gravity
    if scaled:
        layer_dz = jnp.where(index >= anchor, upper_dz, -lower_dz) * radius_unit
        log_column = jnp.log(column_mass) - jnp.log(layer_mu) - log(_AMU)
        log_density = jnp.log(density)
        factors = _OpacityFactors(layer_mixing, log_column, log_density,
                                  log_density + jnp.log(layer_dz))
        species_column = layer_mixing * ((column_mass / layer_mu) * (1.0 / _AMU))
    else:
        layer_dz = radii[:-1] - radii[1:]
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
    """Return transit depths for one tile, with vertical tau shaped (wavelength, layer)."""
    chord, annuli, surface_depth = geometry
    return surface_depth + (-jnp.expm1(-(vertical_tau @ chord.T))) @ annuli


def _bracket(grid, values):
    if grid.size == 1:
        index = jnp.zeros(values.shape, dtype=jnp.int32)
        return index, index, jnp.zeros_like(values)
    right = jnp.clip(jnp.searchsorted(grid, values, side="right"), 1, grid.size - 1)
    left = right - 1
    weight = jnp.clip((values - grid[left]) / (grid[right] - grid[left]), 0.0, 1.0)
    return left, right, weight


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


def opacity_tile(tables, axes, atmosphere, interpolation, start, width, encoding, opacity_unroll=1):
    """Interpolate an opacity tile and form vertical depth."""
    molecular_interp, continuum_interp = interpolation
    molecular_encoding, continuum_encoding = (None, None) if encoding is None else encoding
    factors = atmosphere.opacity_factors
    rayleigh = lax.dynamic_slice_in_dim(tables.rayleigh, start, width, axis=-1)
    tau = rayleigh.T @ atmosphere.species_column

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
        if factors is not None:
            # Combine exponents before exp, preserving the linear abundance factor.
            return tau + jnp.exp(log_sigma.T + factors.log_column) * factors.mixing[species]
        return tau + jnp.exp(log_sigma.T) * atmosphere.species_column[species]

    def add_continuum(i, tau):
        (left, right), weight = continuum_interp
        table = lax.dynamic_slice_in_dim(tables.continuum[i], start, width, axis=-1)
        log_sigma = _log_interpolated(
            (1.0 - weight[:, None]) * table[left] + weight[:, None] * table[right], continuum_encoding, i,
        )
        primary_species = axes.continuum_primary[i]
        secondary = axes.continuum_secondary[i]
        if factors is not None:
            log_path = factors.log_density_path + jnp.where(secondary >= 0, factors.log_density, 0.0)
            partner = jnp.where(secondary >= 0, factors.mixing[secondary], 1.0)
            return tau + jnp.exp(log_sigma.T + log_path) * factors.mixing[primary_species] * partner
        primary = atmosphere.species_density[primary_species]
        partner = jnp.where(secondary >= 0, atmosphere.species_density[secondary], 1.0)
        return tau + jnp.exp(log_sigma.T) * (primary * partner * atmosphere.layer_dz)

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


@partial(jax.jit, static_argnames=("hydrostatic_unroll",))
def prepare_spectrum(axes, species_mu, pressure, temperature, mixing,
                     radius, mass, star_radius, reference, hydrostatic_unroll=1):
    atmosphere = prepare_atmosphere(pressure, temperature, mixing, species_mu,
                                    radius, mass, reference, hydrostatic_unroll)
    return atmosphere, prepare_geometry(atmosphere, star_radius), prepare_interpolation(axes, atmosphere)


@partial(jax.jit, static_argnames=("width", "opacity_unroll"))
def transit_tile(tables, axes, prepared, start, width, encoding=None, opacity_unroll=1):
    atmosphere, geometry, interpolation = prepared
    tau = opacity_tile(tables, axes, atmosphere, interpolation, start, width, encoding, opacity_unroll)
    return solve_tile(tau, geometry)


@partial(jax.jit, static_argnames=("tile_size", "hydrostatic_unroll", "opacity_unroll"))
def resident_spectrum(tables, axes, species_mu, wavelength, pressure, temperature,
                      mixing, radius, mass, star_radius, reference, tile_size, encoding,
                      hydrostatic_unroll=1, opacity_unroll=1):
    prepared = prepare_spectrum(axes, species_mu, pressure, temperature, mixing,
                                radius, mass, star_radius, reference, hydrostatic_unroll)
    starts = jnp.arange(tables.rayleigh.shape[-1] // tile_size) * tile_size

    @jax.checkpoint
    def compute(start):
        return transit_tile(tables, axes, prepared, start, tile_size, encoding, opacity_unroll)

    tiled = lax.map(compute, starts)
    return tiled.reshape(-1)[:wavelength.size]
