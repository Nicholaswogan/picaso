"""Tiled JAX transmission geometry and radiative transfer."""

from functools import partial

import jax
from jax import lax
import jax.numpy as jnp

from .atmosphere import _AMU, _R_EARTH_CGS, prepare_atmosphere
from .opacity_kernels import (
    accumulate_gas_tau, interpolate_tile, map_wavelength_tiles, prepare_interpolation,
    rayleigh_tau, spectral_brackets,
)
from .streaming import stream_tiles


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
    thickness = atmosphere.layer_dz / radius_unit
    if scaled:
        # Sum thicknesses to each tangent and rationalize the difference of roots.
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
    # Each tangent samples the annulus between its level and the one above.
    # Factor the difference of squares to retain sub-ULP thicknesses in float32.
    annuli = (z[:-1] + z[1:]) * thickness / star_radius**2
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
def streamed_spectrum(source, species, axes, species_mu, wavelength, inputs,
                      tile_size, encoding, opacity_unroll, mask, cloud):
    """Read fixed-shape opacity tiles from a read-only file inside the JAX loop."""
    atmosphere, geometry, interpolation = prepare_spectrum(axes, species_mu, *inputs)
    cloud_opacity = None
    if cloud is not None:
        grid, opd, patch = cloud
        cloud_opacity = opd, spectral_brackets(grid, wavelength, tile_size), patch

    def evaluate(tables, packed, start):
        prepared = atmosphere, geometry, packed
        return transit_tile(tables, axes, prepared, 0, tile_size, encoding,
                            opacity_unroll, mask, cloud_opacity, start)

    return stream_tiles(source, species, axes, wavelength, interpolation, tile_size, evaluate)
