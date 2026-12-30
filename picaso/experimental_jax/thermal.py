"""Tiled thermal emission with the Toon two-stream source-function solver."""

from functools import partial
from math import log

import jax
from jax import lax
import jax.numpy as jnp

from .geometry import _DISK_NODES, _DISK_WEIGHTS
from .opacity_kernels import (
    accumulate_gas_tau, interpolate_tile, map_wavelength_tiles, prepare_column_optics,
    prepare_scattering_grids, rayleigh_tau,
)
from .streaming import stream_tiles
from .toon import _positive_mode, add_layer, layer_ratio

_PLANCK_SCALE = 2.0 * 6.62607004e-27 * 2.99792458e10**2 * 1e20
_PLANCK_EXPONENT = 6.62607004e-27 * 2.99792458e10 / 1.38064852e-16 * 1e4
_FLUX_UNIT = 1e6


def _thermal_layer(state, layer, mu):
    """Add the two-stream solution and its angular source integral."""
    tau, albedo, asymmetry, base, slope = layer
    g1 = 2.0 - albedo * (1.0 + asymmetry)
    g2 = albedo * (1.0 - asymmetry)
    g_sum = 2.0 * (1.0 - albedo * asymmetry)
    eigenvalue = jnp.sqrt(g_sum * (2.0 * (1.0 - albedo)))
    gamma = g2 / (g1 + eigenvalue)
    growth = jnp.minimum(eigenvalue * tau, 35.0)
    decay = jnp.exp(-growth)

    # With mu1=1/2, divide the two streams by pi and the upward
    # angular source function by 2*pi. This keeps the solve dimensionless.
    # The usual particular solution B +/- slope/g_sum diverges for thin
    # layers. Shift it by homogeneous modes with amplitudes (-decay*A, A).
    # Choosing A below cancels the offset for the incoming stream at each
    # boundary. The outgoing offset then contains the small factor 1-decay.
    shift = (slope / g_sum) / (1.0 - gamma * decay)
    offset = shift * (-jnp.expm1(-growth)) * (1.0 + gamma)
    source = base + slope * (albedo * asymmetry / g_sum)
    change = slope * tau

    x = tau / mu
    transmission = jnp.exp(-x)
    absorbed = -jnp.expm1(-x)
    # [1 - (1+x) exp(-x)] / x, including its transparent-layer limit.
    small = x < 0.01
    xs = jnp.where(small, x, 0.0)
    linear = jnp.where(small, xs * (0.5 + xs * (-1.0 / 3.0 + xs * (1.0 / 8.0 - xs / 30.0))),
                       absorbed / jnp.where(small, 1.0, x) - transmission)
    thermal = source * absorbed + change * linear

    positive = 0.5 * (2.0 - eigenvalue) * decay * _positive_mode(tau, eigenvalue, mu)
    negative = 0.5 * gamma * (eigenvalue + 2.0) * -jnp.expm1(-growth - x) / (eigenvalue * mu + 1.0)
    # Undo the particular solution's mode shift in the ray integral.
    thermal = thermal + (negative - positive) * shift
    upper = base + offset, base
    lower = base + change, base + change - offset
    return add_layer(state, gamma, growth, decay, upper, lower, transmission, positive, negative, thermal)


def solve_thermal_tile(wavelength, pressure, temperature, tau, albedo, asymmetry, reflectance,
                       hard_surface):
    """Return disk-integrated upward thermal flux at the top of the atmosphere."""
    # Combine the wavelength prefactor and the Wien exponential before exp
    # so a representable short-wavelength flux survives in float32.
    exponent = _PLANCK_EXPONENT / (temperature[:, None] * wavelength)
    log_prefactor = log(_PLANCK_SCALE / _FLUX_UNIT) - 5.0 * jnp.log(wavelength)
    blackbody = jnp.exp(log_prefactor - exponent) / -jnp.expm1(-exponent)
    change = blackbody[1:] - blackbody[:-1]
    slope = layer_ratio(change, tau)
    base = blackbody[:-1]
    top_tau = tau[0] * (pressure[0] / (pressure[1] - pressure[0]))
    top = -jnp.expm1(-2.0 * top_tau) * blackbody[0]
    bottom = ((1.0 - reflectance) * blackbody[-1] if hard_surface
              else blackbody[-1] + 0.5 * slope[-1])

    nodes = jnp.asarray(_DISK_NODES, dtype=tau.dtype)
    mu = jnp.sqrt(1.0 - nodes**2)[:, None]
    weights = jnp.asarray(_DISK_WEIGHTS, dtype=tau.dtype)
    boundary = (jnp.broadcast_to(bottom, (mu.shape[0], wavelength.size)) if hard_surface
                else blackbody[-1] + slope[-1] * mu)
    layer_inputs = tau, albedo, jnp.broadcast_to(asymmetry, tau.shape), base, slope

    # Recompute layer coefficients during differentiation rather than
    # retaining them for every layer, ray, wavelength, and batch member.
    @partial(jax.checkpoint, prevent_cse=False)
    def propagate(state, layer):
        return _thermal_layer(state, layer, mu), None

    reflectance = jnp.broadcast_to(reflectance, bottom.shape)
    initial = reflectance, bottom, jnp.zeros_like(boundary), boundary
    (_, _, response, emitted), _ = lax.scan(propagate, initial, layer_inputs, reverse=True)
    top_flux = response * top + emitted
    return (weights @ top_flux) * (2.0 * jnp.pi * _FLUX_UNIT)


@partial(jax.jit, static_argnames=("width", "opacity_unroll", "hard_surface"))
def thermal_tile(tables, axes, atmosphere, interpolation, wavelength, pressure, temperature,
                 start, width, encoding, opacity_unroll, mask, cloud, surface, hard_surface,
                 spectral_start):
    rayleigh = rayleigh_tau(tables, atmosphere, start, width, mask)
    gas = accumulate_gas_tau(jnp.zeros_like(rayleigh), tables, axes, atmosphere, interpolation,
                             start, width, encoding, opacity_unroll, mask)
    clear_tau = gas + rayleigh
    # Match PICASO's Rayleigh convention in the no-Raman thermal solver.
    clear_scattering = 0.99999 * rayleigh
    reflectance = interpolate_tile(*surface, spectral_start, width)
    max_albedo = 1.0 - max(1e-8, jnp.finfo(gas.dtype).eps / 2)

    def solve(tau, scattering, asymmetry):
        albedo = jnp.clip(layer_ratio(scattering, tau), 0.0, max_albedo)
        return solve_thermal_tile(wavelength, pressure, temperature, tau, albedo, asymmetry,
                                  reflectance, hard_surface)

    if cloud is None:
        return solve(clear_tau, clear_scattering, 0.0)
    properties, brackets, patch = cloud
    opd, w0, g0 = (interpolate_tile(prop, brackets, spectral_start, width) for prop in properties)

    def cloudy(depth):
        cloud_scattering = depth * w0
        scattering = clear_scattering + cloud_scattering
        # Rayleigh has a zero first moment. Weight the cloud moment by its
        # share of scattering so the clear limit is continuous.
        asymmetry = g0 * layer_ratio(cloud_scattering, scattering)
        return solve(clear_tau + depth, scattering, asymmetry)

    full_flux = cloudy(opd)
    if patch is None:
        return full_flux
    fraction, scale = patch
    hole = solve(clear_tau, clear_scattering, 0.0) if scale is None else cloudy(scale * opd)
    return (1.0 - fraction) * full_flux + fraction * hole


@partial(jax.jit, static_argnames=("tile_size", "opacity_unroll", "hard_surface"))
def resident_thermal(tables, axes, species_mu, wavelength, pressure, temperature, mixing, radius,
                     mass, reference, tile_size, encoding, opacity_unroll, mask, cloud, surface, hard_surface):
    atmosphere, interpolation = prepare_column_optics(axes, species_mu, pressure, temperature, mixing,
                                                radius, mass, reference)
    cloud, surface = prepare_scattering_grids(cloud, surface, wavelength, tile_size)

    def compute(start, width):
        tile_wavelength = lax.dynamic_slice_in_dim(wavelength, start, width)
        return thermal_tile(tables, axes, atmosphere, interpolation, tile_wavelength, pressure,
                            temperature, start, width, encoding, opacity_unroll, mask, cloud,
                            surface, hard_surface, start)

    # Checkpoint across tiles to bound gradient storage. A single tile
    # needs no loop or recomputation of the full thermal solve.
    if wavelength.size == tile_size:
        return compute(0, tile_size)
    return map_wavelength_tiles(jax.checkpoint(compute, static_argnums=(1,)), wavelength.size, tile_size)


@partial(jax.jit, static_argnames=("source", "species", "tile_size", "opacity_unroll", "hard_surface"))
def streamed_thermal(source, species, axes, species_mu, wavelength, inputs,
                     tile_size, encoding, opacity_unroll, mask, cloud, surface, hard_surface):
    atmosphere, interpolation = prepare_column_optics(axes, species_mu, *inputs)
    cloud, surface = prepare_scattering_grids(cloud, surface, wavelength, tile_size)
    pressure, temperature = inputs[:2]
    # Use finite wavelengths in the last tile for the Planck calculation.
    padded = jnp.pad(wavelength, (0, -wavelength.size % tile_size), mode="edge")

    def evaluate(tables, packed, start):
        wave = lax.dynamic_slice_in_dim(padded, start, tile_size)
        return thermal_tile(tables, axes, atmosphere, packed, wave, pressure, temperature,
                            0, tile_size, encoding, opacity_unroll, mask, cloud,
                            surface, hard_surface, start)

    return stream_tiles(source, species, axes, wavelength, interpolation, tile_size, evaluate)
