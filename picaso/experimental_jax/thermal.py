"""Tiled thermal emission with the Toon two-stream source-function solver."""

from functools import partial
from math import log

import jax
from jax import lax
import jax.numpy as jnp

from .atmosphere import prepare_atmosphere
from .opacity_kernels import (
    accumulate_gas_tau, interpolate_tile, prepare_interpolation, rayleigh_tau, spectral_brackets,
)

# PICASO's five-point disk quadrature. The nodes are projected positions
# across the disk. Their corresponding viewing cosines are sqrt(1 - x**2).
_DISK_NODES = (0.0985350858, 0.3045357266, 0.5620251898, 0.8019865821, 0.9601901429)
_DISK_WEIGHTS = (0.0157479145, 0.0739088701, 0.1463869871, 0.1671746381, 0.0967815902)
_PLANCK_SCALE = 2.0 * 6.62607004e-27 * 2.99792458e10**2 * 1e20
_PLANCK_EXPONENT = 6.62607004e-27 * 2.99792458e10 / 1.38064852e-16 * 1e4
_FLUX_UNIT = 1e6


def _two_stream_coefficients(gamma, ep, em, source_up, source_down, top, bottom, reflectance):
    """Assemble and solve the Toon tridiagonal system along the layer axis."""
    plus_up, minus_up = source_up
    plus_down, minus_down = source_down
    e1, e2 = ep + gamma * em, ep - gamma * em
    e3, e4 = gamma * ep + em, gamma * ep - em
    g = gamma[1:]
    a1 = (e1[:-1] + e3[:-1]) * (g - 1.0)
    b1 = (e2[:-1] + e4[:-1]) * (g - 1.0)
    c1 = 2.0 * (1.0 - g**2)
    a2 = 2.0 * (1.0 - gamma[:-1]**2)
    b2 = (e1[:-1] - e3[:-1]) * (g + 1.0)
    c2 = a1
    plus_jump = plus_up[1:] - plus_down[:-1]
    minus_jump = minus_down[:-1] - minus_up[1:]
    d1 = (g - 1.0) * plus_jump + (1.0 - g) * minus_jump
    d2 = e3[:-1] * plus_jump + e1[:-1] * minus_jump

    def rows(first, odd, even, last):
        pairs = jnp.stack((odd, even), axis=1).reshape(-1, odd.shape[-1])
        return jnp.concatenate((first[None, :], pairs, last[None, :]), axis=0)

    zero = jnp.zeros_like(top)
    a = rows(zero, a1, a2, e1[-1] - reflectance * e3[-1])
    b = rows(gamma[0] + 1.0, b1, b2, e2[-1] - reflectance * e4[-1])
    c = rows(gamma[0] - 1.0, c1, c2, zero)
    d = rows(top - minus_up[0], d1, d2, bottom - plus_down[-1] + reflectance * minus_down[-1])

    @partial(jax.checkpoint, prevent_cse=False)
    def eliminate(previous, row):
        prev_c, prev_d = previous
        lower, diagonal, upper, rhs = row
        denom = diagonal - lower * prev_c
        current = upper / denom, (rhs - lower * prev_d) / denom
        return current, current

    _, (upper, rhs) = lax.scan(eliminate, (zero, zero), (a, b, c, d))

    def substitute(next_value, row):
        coeff, value = row
        current = value - coeff * next_value
        return current, current

    _, solution = lax.scan(substitute, zero, (upper, rhs), reverse=True)
    return solution[::2] + solution[1::2], solution[::2] - solution[1::2]


def _source_step(flux, tau, growth, eigenvalue, positive, negative, source, change, mu, path_fraction):
    """Integrate the upward source function over some fraction of one layer."""
    x = path_fraction * (tau / mu)
    transmission = jnp.exp(-x)
    absorbed = -jnp.expm1(-x)
    # [1 - (1+x) exp(-x)] / x, including its transparent-layer limit.
    small = x < 0.01
    xs = jnp.where(small, x, 0.0)
    linear = jnp.where(small, xs * (0.5 + xs * (-1.0 / 3.0 + xs * (1.0 / 8.0 - xs / 30.0))),
                       absorbed / jnp.where(small, 1.0, x) - transmission)
    thermal = source * absorbed + change * ((1.0 - path_fraction) * absorbed + path_fraction * linear)

    # Use the same capped exponent in propagation and integration. When
    # lambda*mu is one the positive-mode integral has a finite limit.
    capped = eigenvalue * tau > 35.0
    safe_tau = jnp.where(capped, tau, 1.0)
    mode = jnp.where(capped, 35.0 * mu / safe_tau, eigenvalue * mu) - 1.0
    z = x * mode
    small = jnp.abs(z) < 0.001
    zs = jnp.where(small, z, 0.0)
    positive_factor = jnp.where(
        small, x * (1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs / 24.0))),
        jnp.expm1(z) / jnp.where(small, 1.0, mode),
    )
    remaining = (1.0 - path_fraction) * growth
    negative_factor = jnp.exp(-remaining) * -jnp.expm1(-path_fraction * growth - x) / (eigenvalue * mu + 1.0)
    return (flux * transmission + positive * jnp.exp(remaining) * positive_factor
            + negative * negative_factor + thermal)


def solve_thermal_tile(wavelength, pressure, temperature, tau, albedo, asymmetry, reflectance,
                       hard_surface):
    """Return disk-integrated thermal flux for optical properties in layer order."""
    # Combine the wavelength prefactor and the Wien exponential before exp
    # so a representable short-wavelength flux survives in float32.
    exponent = _PLANCK_EXPONENT / (temperature[:, None] * wavelength)
    log_prefactor = log(_PLANCK_SCALE / _FLUX_UNIT) - 5.0 * jnp.log(wavelength)
    blackbody = jnp.exp(log_prefactor - exponent) / -jnp.expm1(-exponent)
    change = blackbody[1:] - blackbody[:-1]
    active = tau > 0.0
    slope = jnp.where(active, change / jnp.where(active, tau, 1.0), 0.0)
    g1 = 2.0 - albedo * (1.0 + asymmetry)
    g2 = albedo * (1.0 - asymmetry)
    g_sum = 2.0 * (1.0 - albedo * asymmetry)
    eigenvalue = jnp.sqrt(g_sum * (2.0 * (1.0 - albedo)))
    gamma = g2 / (g1 + eigenvalue)
    growth = jnp.minimum(eigenvalue * tau, 35.0)
    ep = jnp.exp(growth)
    em = 1.0 / ep

    # With mu1=1/2, divide the two streams by pi and the upward
    # angular source function by 2*pi. This keeps the solve dimensionless.
    source_offset = slope / g_sum
    base = blackbody[:-1]
    lower_base = base + slope * tau
    top_tau = tau[0] * (pressure[0] / (pressure[1] - pressure[0]))
    top = -jnp.expm1(-2.0 * top_tau) * blackbody[0]
    bottom = ((1.0 - reflectance) * blackbody[-1] if hard_surface
              else blackbody[-1] + 0.5 * slope[-1])
    positive, negative = _two_stream_coefficients(
        gamma, ep, em, (base + source_offset, base - source_offset),
        (lower_base + source_offset, lower_base - source_offset), top, bottom, reflectance,
    )
    positive = 0.5 * (2.0 - eigenvalue) * positive
    negative = 0.5 * gamma * (eigenvalue + 2.0) * negative
    source = base + slope * (albedo * asymmetry / g_sum)
    change = slope * tau

    nodes = jnp.asarray(_DISK_NODES, dtype=tau.dtype)
    mu = jnp.sqrt(1.0 - nodes**2)[:, None]
    weights = jnp.asarray(_DISK_WEIGHTS, dtype=tau.dtype)
    boundary = (jnp.broadcast_to(bottom, (mu.shape[0], wavelength.size)) if hard_surface
                else blackbody[-1] + slope[-1] * mu)
    layer_inputs = tau, growth, eigenvalue, positive, negative, source, change

    # Recompute the angular exponentials during differentiation instead of
    # retaining them for every layer, wavelength, and batch member.
    @partial(jax.checkpoint, prevent_cse=False)
    def propagate(flux, layer):
        return _source_step(flux, *layer, mu, 1.0), None

    flux, _ = lax.scan(propagate, boundary, tuple(value[1:] for value in layer_inputs), reverse=True)
    top_flux = _source_step(flux, *(value[0] for value in layer_inputs), mu, 0.5)
    return (weights @ top_flux) * (2.0 * jnp.pi * _FLUX_UNIT)


@jax.jit
def prepare_thermal(axes, species_mu, pressure, temperature, mixing, radius, mass, reference):
    atmosphere = prepare_atmosphere(pressure, temperature, mixing, species_mu, radius, mass, reference)
    return atmosphere, prepare_interpolation(axes, atmosphere)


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
        albedo = jnp.clip(scattering / jnp.where(tau > 0.0, tau, 1.0), 0.0, max_albedo)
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
        asymmetry = g0 * (cloud_scattering / jnp.where(scattering > 0.0, scattering, 1.0))
        return solve(clear_tau + depth, scattering, asymmetry)

    full_flux = cloudy(opd)
    if patch is None:
        return full_flux
    fraction, scale = patch
    hole = solve(clear_tau, clear_scattering, 0.0) if scale is None else cloudy(scale * opd)
    return (1.0 - fraction) * full_flux + fraction * hole


def prepare_thermal_grids(cloud, surface, wavelength, tile_size):
    if cloud is not None:
        grid, properties, patch = cloud
        cloud = properties, spectral_brackets(grid, wavelength, tile_size), patch
    grid, reflectance = surface
    surface = reflectance, None if grid is None else spectral_brackets(grid, wavelength, tile_size)
    return cloud, surface


@partial(jax.jit, static_argnames=("tile_size", "opacity_unroll", "hard_surface"))
def resident_thermal(tables, axes, species_mu, wavelength, pressure, temperature, mixing, radius,
                     mass, reference, tile_size, encoding, opacity_unroll, mask, cloud, surface, hard_surface):
    atmosphere, interpolation = prepare_thermal(axes, species_mu, pressure, temperature, mixing,
                                                radius, mass, reference)
    cloud, surface = prepare_thermal_grids(cloud, surface, wavelength, tile_size)
    padded = jnp.pad(wavelength, (0, -wavelength.size % tile_size), mode="edge")
    starts = jnp.arange(padded.size // tile_size) * tile_size

    @jax.checkpoint
    def compute(start):
        tile_wavelength = lax.dynamic_slice_in_dim(padded, start, tile_size)
        return thermal_tile(tables, axes, atmosphere, interpolation, tile_wavelength, pressure,
                            temperature, start, tile_size, encoding, opacity_unroll, mask, cloud,
                            surface, hard_surface, start)

    return lax.map(compute, starts).reshape(-1)[:wavelength.size]
