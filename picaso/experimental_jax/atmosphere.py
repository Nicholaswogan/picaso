"""Hydrostatic structure and layer properties for a single column."""

from math import log
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp

_KB = 1.380649e-16
_AMU = 1.66053906660e-24
_G = 6.67430e-8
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
    # Hydrostatic column mass needs gravity at both boundaries of every
    # layer, including levels where the radius integration terminates.
    gravity = gravity_scale / radii**2
    layer_gravity = 0.5 * (gravity[:-1] + gravity[1:])
    # Retain the transmission convention for level thickness.
    levels = jnp.arange(pressure.size)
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
