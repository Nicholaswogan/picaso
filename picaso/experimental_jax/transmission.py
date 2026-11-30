"""JAX hydrostatic preparation and tiled 1D transit calculations."""

from functools import partial
from math import log
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

_KB = 1.380649e-16
_AMU = 1.66053906660e-24
_G = 6.67430e-8
_LOG10 = log(10.0)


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


def prepare_atmosphere(pressure_bar, temperature, mixing, species_mu, radius, mass, reference_bar):
    pressure = pressure_bar * 1e6
    mixing = mixing / mixing.sum(axis=0)
    layer_mixing = 0.5 * (mixing[:, :-1] + mixing[:, 1:])
    mu = species_mu @ mixing
    layer_mu = species_mu @ layer_mixing
    anchor = jnp.minimum(jnp.searchsorted(pressure_bar, reference_bar), pressure.size - 1)
    index = jnp.arange(pressure.size - 1)
    log_steps = jnp.log(pressure[1:] / pressure[:-1])
    kT_over_mass = (_KB / _AMU) * temperature / mu
    gm = _G * mass

    def step(r, values):
        scale, log_step, active = values
        dz = jnp.where(active, scale * (r * r / gm) * log_step, 0.0)
        return r - dz, (r, dz)

    deepest_radius, (upper_r, upper_dz) = lax.scan(
        step, radius, (kT_over_mass[:-1], log_steps, index >= anchor),
    )
    highest_radius, (lower_r, lower_dz) = lax.scan(
        step, radius, (kT_over_mass[1:], -log_steps, index < anchor), reverse=True,
    )
    levels = jnp.arange(pressure.size)
    radii = jnp.where(levels < anchor, jnp.concatenate((highest_radius[None], lower_r)),
                      jnp.concatenate((upper_r, deepest_radius[None])))
    # Legacy endpoint gravity and level thickness conventions for transmission.
    used = ((levels >= anchor) & (levels < pressure.size - 1)) | ((levels <= anchor) & (levels > 0))
    gravity = jnp.where(used, gm / radii**2, 0.0)
    layer_gravity = 0.5 * (gravity[:-1] + gravity[1:])
    dz = jnp.where((levels <= anchor) & (levels > 0),
                   -jnp.pad(lower_dz, (1, 0)), jnp.pad(upper_dz, (0, 1)))
    dz = dz.at[0].set(dz[1])
    dz = dz.at[-1].set(dz[-2])
    layer_pressure = jnp.sqrt(pressure[:-1] * pressure[1:])
    layer_temperature = 0.5 * (temperature[:-1] + temperature[1:])
    density = layer_pressure / (_KB * layer_temperature)
    # Both PICASO transit drivers use the outer level's P/T along each chord.
    chord_density = pressure[:-1] / (_KB * temperature[:-1])
    column_mass = jnp.diff(pressure) / layer_gravity
    return PreparedAtmosphere(radii, dz, radii[:-1] - radii[1:], layer_pressure,
                              layer_temperature, chord_density, layer_mu, column_mass,
                              layer_mixing * density, layer_mixing * column_mass / (layer_mu * _AMU))


def prepare_geometry(atmosphere, star_radius):
    z = atmosphere.radius
    tangent = z[1:, None]
    index = jnp.arange(z.size - 1)
    outer = z[:-1][None, :]
    inner = z[1:][None, :]
    # Mask before sqrt so the derivative never evaluates a tangent or invalid chord.
    reaches = index[None, :] <= index[:, None]
    crosses = index[None, :] < index[:, None]
    outer_length = jnp.sqrt(jnp.where(reaches, (outer - tangent) * (outer + tangent), 1.0))
    inner_length = jnp.sqrt(jnp.where(crosses, (inner - tangent) * (inner + tangent), 1.0))
    chord = jnp.where(reaches, outer_length - jnp.where(crosses, inner_length, 0.0), 0.0)
    scale = 2.0 * _AMU * atmosphere.layer_mubar * atmosphere.chord_density / atmosphere.column_mass
    return chord * scale, 2.0 * z[1:] * atmosphere.level_dz[1:] / star_radius**2, (z[-1] / star_radius)**2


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


def _exp_interpolated(values, encoding, index):
    if encoding is None:
        return jnp.exp(_LOG10 * values)
    # Affine decoding commutes with interpolation, and the coefficients give ln(opacity).
    scale, offset = encoding[index]
    return jnp.exp(values * scale + offset)


def opacity_tile(tables, axes, atmosphere, interpolation, start, width, encoding):
    """Interpolate an opacity tile in float64 and form vertical depth."""
    molecular_interp, continuum_interp = interpolation
    molecular_encoding, continuum_encoding = (None, None) if encoding is None else encoding
    rayleigh = lax.dynamic_slice_in_dim(tables.rayleigh, start, width, axis=-1)
    tau = rayleigh.T @ atmosphere.species_column

    def add_molecular(i, tau):
        rows, wp, wt = molecular_interp
        table = lax.dynamic_slice_in_dim(tables.molecular[i], start, width, axis=-1)
        table = table.reshape(-1, width)
        at_t0 = (1.0 - wp[:, None]) * table[rows[0, 0]] + wp[:, None] * table[rows[1, 0]]
        at_t1 = (1.0 - wp[:, None]) * table[rows[0, 1]] + wp[:, None] * table[rows[1, 1]]
        sigma = _exp_interpolated(
            (1.0 - wt[:, None]) * at_t0 + wt[:, None] * at_t1, molecular_encoding, i,
        )
        return tau + sigma.T * atmosphere.species_column[axes.molecular_species[i]]

    def add_continuum(i, tau):
        (left, right), weight = continuum_interp
        table = lax.dynamic_slice_in_dim(tables.continuum[i], start, width, axis=-1)
        sigma = _exp_interpolated(
            (1.0 - weight[:, None]) * table[left] + weight[:, None] * table[right], continuum_encoding, i,
        )
        primary = atmosphere.species_density[axes.continuum_primary[i]]
        secondary = axes.continuum_secondary[i]
        partner = jnp.where(secondary >= 0, atmosphere.species_density[secondary], 1.0)
        return tau + sigma.T * (primary * partner * atmosphere.layer_dz)

    if tables.molecular.shape[0]:
        tau = lax.fori_loop(0, tables.molecular.shape[0], add_molecular, tau)
    if tables.continuum.shape[0]:
        tau = lax.fori_loop(0, tables.continuum.shape[0], add_continuum, tau)
    return tau


@jax.jit
def prepare_spectrum(axes, species_mu, pressure, temperature, mixing,
                     radius, mass, star_radius, reference):
    atmosphere = prepare_atmosphere(pressure, temperature, mixing, species_mu,
                                    radius, mass, reference)
    return atmosphere, prepare_geometry(atmosphere, star_radius), prepare_interpolation(axes, atmosphere)


@partial(jax.jit, static_argnames=("width",))
def transit_tile(tables, axes, prepared, start, width, encoding=None):
    atmosphere, geometry, interpolation = prepared
    tau = opacity_tile(tables, axes, atmosphere, interpolation, start, width, encoding)
    return solve_tile(tau, geometry)


@partial(jax.jit, static_argnames=("tile_size",))
def resident_spectrum(tables, axes, species_mu, wavelength, pressure, temperature,
                      mixing, radius, mass, star_radius, reference, tile_size, encoding):
    prepared = prepare_spectrum(axes, species_mu, pressure, temperature, mixing,
                                radius, mass, star_radius, reference)
    starts = jnp.arange(tables.rayleigh.shape[-1] // tile_size) * tile_size

    @jax.checkpoint
    def compute(start):
        return transit_tile(tables, axes, prepared, start, tile_size, encoding)

    tiled = lax.map(compute, starts)
    return tiled.reshape(-1)[:wavelength.size]
