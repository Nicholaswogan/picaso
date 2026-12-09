"""Tiled Toon two-stream reflected light."""

from dataclasses import dataclass
from functools import partial
from math import sqrt
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .geometry import reflected_geometry
from .opacity_kernels import (
    accumulate_gas_tau, interpolate_tile, map_wavelength_tiles, prepare_column_optics,
    prepare_scattering_grids, rayleigh_tau,
)
from .raman import _RAYLEIGH_BASELINE, pollack_factor
from .streaming import stream_tiles
from .toon import layer_ratio, toon_matrix, toon_rhs


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ReflectedSettings:
    """Scattering options for the Toon two-stream reflected spectrum.

    Parameters
    ----------
    single_phase : {"TTHG_ray", "TTHG", "OTHG", "cahoy"}, optional
        Phase function for direct single scattering. The default is
        "TTHG_ray", which mixes a two-term Henyey-Greenstein cloud phase
        function with Rayleigh scattering.
    multi_phase : {"N=2", "N=1", "isotropic"}, optional
        Phase function for diffuse scattering. The default is "N=2".
    toon_coefficients : {"quadrature", "eddington"}, optional
        Two-stream coefficient scheme. The default is "quadrature".
    delta_eddington : bool, optional
        Apply the forward-peak correction to the diffuse calculation.
        The correction weights the cloud forward peak by its share of
        scattering. The default is True.
    frac_a, frac_b, frac_c : float, optional
        Forward-lobe fraction is `frac_a + frac_b * g_back ** frac_c`.
        Defaults are 1, -1, and 2. A negative back-lobe asymmetry requires
        an integer exponent. Use physically valid lobe fractions in [0, 1].
    constant_back, constant_forward : float, optional
        Multipliers of cloud asymmetry for the backward and forward
        Henyey-Greenstein lobes, in [-1, 1]. Defaults are -0.5 and 1.
    raman : {"none", "pollack"}, optional
        Raman correction for reflected light. The default is "none".
        "pollack" applies PICASO's wavelength-only correction to the
        Rayleigh contribution to single-scattering albedo. It is intended
        for hydrogen atmospheres and requires no stellar spectrum.

    Notes
    -----
    Phase-function choices, the coefficient scheme, delta-Eddington, and
    Raman mode are static under JAX transformations. The numerical
    phase-function parameters are dynamic scalar leaves.
    """

    single_phase: str = "TTHG_ray"
    multi_phase: str = "N=2"
    toon_coefficients: str = "quadrature"
    delta_eddington: bool = True
    frac_a: ArrayLike = 1.0
    frac_b: ArrayLike = -1.0
    frac_c: ArrayLike = 2.0
    constant_back: ArrayLike = -0.5
    constant_forward: ArrayLike = 1.0
    raman: str = "none"

    def __post_init__(self):
        if self.single_phase not in ("TTHG_ray", "TTHG", "OTHG", "cahoy"):
            raise ValueError("invalid reflected single_phase")
        if self.multi_phase not in ("N=2", "N=1", "isotropic"):
            raise ValueError("invalid reflected multi_phase")
        if self.toon_coefficients not in ("quadrature", "eddington"):
            raise ValueError("invalid reflected toon_coefficients")
        if not isinstance(self.delta_eddington, bool):
            raise TypeError("delta_eddington must be a bool")
        if self.raman not in ("none", "pollack"):
            raise ValueError("raman must be 'none' or 'pollack'")

    def tree_flatten(self):
        leaves = self.frac_a, self.frac_b, self.frac_c, self.constant_back, self.constant_forward
        options = self.single_phase, self.multi_phase, self.toon_coefficients, self.delta_eddington, self.raman
        return leaves, options

    @classmethod
    def tree_unflatten(cls, options, leaves):
        *static, raman = options
        return cls(*static, *leaves, raman=raman)


class _Optics(NamedTuple):
    dtau: jax.Array
    tau: jax.Array
    albedo: jax.Array
    asymmetry: jax.Array


def _cumulative(dtau):
    return jnp.pad(jnp.cumsum(dtau, axis=0), ((1, 0), (0, 0)))


def reflected_optics(gas, rayleigh, cloud_depth, cloud_albedo, asymmetry, delta_eddington,
                     raman_factor=_RAYLEIGH_BASELINE):
    """Form the original and diffuse optical properties of a wavelength tile."""
    dtau = gas + rayleigh + cloud_depth
    cloud_scattering = cloud_depth * cloud_albedo
    scatter = rayleigh + cloud_scattering
    cloud_fraction, ray_fraction = layer_ratio(cloud_scattering, scatter), layer_ratio(rayleigh, scatter)
    asymmetry = jnp.asarray(asymmetry, dtype=dtau.dtype)
    g = jnp.broadcast_to(jnp.where(cloud_scattering > 0.0, asymmetry, 0.0), dtau.shape)
    # Keep the original undelta-scaled Rayleigh convention of the core solver.
    ceiling = 1.0 - max(1e-8, jnp.finfo(dtau.dtype).eps / 2.0)
    albedo = jnp.minimum(layer_ratio(raman_factor * rayleigh + cloud_scattering, dtau), ceiling)
    original = _Optics(dtau, _cumulative(dtau), albedo, g)
    if delta_eddington:
        # The forward peak belongs to cloud scattering. Keep Rayleigh in
        # the diffuse field even when a thin cloud has a strongly forward lobe.
        cloud_forward = g**2
        forward = cloud_fraction * cloud_forward
        scatter_scale = 1.0 - forward
        g_diffuse = (g - cloud_forward) / jnp.where(scatter_scale > 0.0, scatter_scale, 1.0)
        scale = 1.0 - albedo * forward
        dtau_diffuse = dtau * scale
        diffuse = _Optics(dtau_diffuse, _cumulative(dtau_diffuse),
                          albedo * scatter_scale / scale, g_diffuse)
    else:
        diffuse = original
    return original, diffuse, cloud_fraction, ray_fraction


def _direct_phase(g, cloud_fraction, ray_fraction, cos_phase, settings):
    one = jnp.ones((), dtype=g.dtype)

    def henyey_greenstein(lobe):
        # Evaluate the endpoint in the limit of a finite-width lobe.
        limit = 1.0 - jnp.finfo(g.dtype).eps
        lobe = jnp.clip(lobe, -limit, limit)
        sign = jnp.where(lobe < 0.0, -one, one)
        width = (1.0 - jnp.abs(lobe))**2 + 2.0 * jnp.abs(lobe) * (1.0 + sign * cos_phase)
        return (1.0 - lobe**2) / (width * jnp.sqrt(width))

    if settings.single_phase == "OTHG":
        return henyey_greenstein(g)
    forward = settings.constant_forward * g
    back = settings.constant_back * g
    exponent = settings.frac_c
    magnitude = jnp.abs(back)
    safe_magnitude = jnp.where(magnitude > 0.0, magnitude, one)
    power = jnp.where(magnitude > 0.0, safe_magnitude**exponent,
                      jnp.where(exponent == 0.0, one, jnp.zeros_like(one)))
    power = jnp.where((back < 0.0) & (jnp.remainder(exponent, 2.0) == 1.0), -power, power)
    power = jnp.where((back < 0.0) & (exponent != jnp.floor(exponent)), jnp.nan, power)
    fraction = settings.frac_a + settings.frac_b * power
    phase = fraction * henyey_greenstein(forward) + (1.0 - fraction) * henyey_greenstein(back)
    if settings.single_phase == "TTHG_ray":
        return cloud_fraction * phase + ray_fraction * (0.75 * (1.0 + cos_phase**2))
    if settings.single_phase == "cahoy":
        return phase + 0.5 * ray_fraction
    return phase


def _diffuse_phase(g, ray_fraction, viewing, form):
    if form == "isotropic":
        return 1.0, 1.0
    dipole = 1.5 * g * viewing
    common = 1.0
    if form == "N=2":
        common = common + 0.25 * ray_fraction * (3.0 * 0.767**2 * viewing**2 - 1.0)
    return common + dipole, common - dipole


def _factor_tridiagonal(matrix):
    a, b, c = matrix

    @partial(jax.checkpoint, prevent_cse=False)
    def factor(previous, row):
        lower, diagonal, upper = row
        inv_pivot = 1.0 / (diagonal - lower * previous)
        modified_upper = upper * inv_pivot
        return modified_upper, (modified_upper, inv_pivot)

    _, (upper, inv_pivot) = lax.scan(factor, jnp.zeros_like(a[0]), (a, b, c))
    return a, upper, inv_pivot


def _solve_factored(factors, rhs):
    lower, upper, inv_pivot = factors

    @partial(jax.checkpoint, prevent_cse=False)
    def eliminate(previous, index):
        a, inv, d = lower[index], inv_pivot[index], rhs[index]
        value = (d - a * previous) * inv
        return value, value

    zero = jnp.zeros_like(rhs[0])
    # Index the captured arrays so vmap can keep the RHS in batch-major order.
    _, values = lax.scan(eliminate, zero, jnp.arange(rhs.shape[0]))

    @partial(jax.checkpoint, prevent_cse=False)
    def back_substitute(next_value, row):
        c, d = row
        value = d - c * next_value
        return value, value

    _, solution = lax.scan(back_substitute, zero, (upper, values), reverse=True)
    return solution[::2] + solution[1::2], solution[::2] - solution[1::2]


def _positive_mode(tau, eigenvalue, viewing):
    x = tau / viewing
    mode = eigenvalue * viewing - 1.0
    # Integrate the capped mode consistently and evaluate the resonant limit.
    # Guard the division with the branch condition itself: for tiny tau the unselected 35 / tau
    # branch still has a 1 / tau**2 derivative, which overflows float32 and turns into NaN.
    capped = eigenvalue * tau > 35.0
    mode = jnp.where(capped, 35.0 * viewing / jnp.where(capped, tau, 1.0) - 1.0, mode)
    z = x * mode
    small = jnp.abs(z) < 1e-3
    zs = jnp.where(small, z, 0.0)
    return jnp.where(small, x * (1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs / 24.0))),
                     jnp.expm1(z) / jnp.where(small, 1.0, mode))


def _beam_difference(tau, beam_rate, eigenvalue):
    """Return the divided difference of the two decaying beam exponentials."""
    gap = jnp.abs(eigenvalue - beam_rate)
    x = gap * tau
    small = x < 1e-3
    xs = jnp.where(small, x, 0.0)
    near = jnp.exp(-0.5 * (beam_rate + eigenvalue) * tau) * tau * (1.0 + xs**2 / 24.0)
    regular = jnp.exp(-jnp.minimum(beam_rate, eigenvalue) * tau) * (
        -jnp.expm1(-x) / jnp.where(small, 1.0, gap)
    )
    return jnp.where(small, near, regular)


def _integrated_beam_difference(tau, beam_rate, eigenvalue, viewing_rate):
    """Integrate the beam difference along the outgoing ray."""
    first, second = beam_rate + viewing_rate, eigenvalue + viewing_rate
    gap = eigenvalue - beam_rate
    mid = 0.5 * (first + second)
    near = jnp.abs(gap) < jnp.finfo(tau.dtype).eps**(1.0 / 3.0) * mid
    x = mid * tau
    small = x < 0.01
    xs = jnp.where(small, x, 0.0)
    moment = jnp.where(small, xs**2 * (0.5 + xs * (-1.0 / 3.0 + xs * (1.0 / 8.0 - xs / 30.0))),
                       -jnp.expm1(-x) - x * jnp.exp(-x))
    first_integral = -jnp.expm1(-first * tau) / first
    second_integral = -jnp.expm1(-second * tau) / second
    divided = (first_integral - second_integral) / jnp.where(near, 1.0, gap)
    return viewing_rate * jnp.where(near, (moment / mid) / mid, divided)


def _reflected_angle(geometry, coefficients, optics, reflectance, direct_phase, settings):
    incident, viewing = geometry
    g1, g2, eigenvalue, gamma, growth, ep, em, coupling, factors, cloud_fraction, ray_fraction = coefficients
    original, diffuse = optics
    # Zero weight facets are handled by the disk integration. Finite cosines
    # also keep the limiting calculation and its gradients well defined.
    eps = jnp.finfo(diffuse.dtau.dtype).eps
    incident, viewing = jnp.maximum(incident, eps), jnp.maximum(viewing, eps)
    inv_incident = 1.0 / incident
    inv_viewing = 1.0 / viewing
    asymmetry = cloud_fraction * diffuse.asymmetry
    if settings.toon_coefficients == "eddington":
        g3 = (2.0 - 3.0 * asymmetry * incident) / 4.0
    else:
        g3 = 0.5 * (1.0 - sqrt(3.0) * asymmetry * incident)

    # Absorb the resonant homogeneous mode into the unknown coefficient.
    # The forced beam then uses divided differences with finite limits.
    g4 = 1.0 - g3
    beam_up = jnp.exp(-diffuse.tau[:-1] * inv_incident)
    scale = diffuse.albedo * beam_up / (eigenvalue + inv_incident)
    direct_plus = scale * (g3 + gamma * g4)
    forced_minus = scale * (g4 * (g1 + inv_incident) + g2 * g3)
    minus_down = forced_minus * _beam_difference(diffuse.dtau, inv_incident, eigenvalue)
    upper = direct_plus, jnp.zeros_like(direct_plus)
    lower = direct_plus * jnp.exp(-diffuse.dtau * inv_incident) + gamma * minus_down, minus_down
    b_surface = reflectance * incident * jnp.exp(-diffuse.tau[-1] * inv_incident)
    rhs = toon_rhs(gamma, coupling, upper, lower, jnp.zeros_like(b_surface), b_surface, reflectance)
    positive, negative = _solve_factored(factors, rhs)
    boundary = positive[-1] * ep[-1] + gamma[-1] * negative[-1] * em[-1] + lower[0][-1]

    multi_plus, multi_minus = _diffuse_phase(asymmetry, ray_fraction, viewing, settings.multi_phase)
    g_source = 0.5 * diffuse.albedo * positive * (multi_plus + gamma * multi_minus)
    h_source = 0.5 * diffuse.albedo * negative * (gamma * multi_plus + multi_minus)
    a_source = 0.5 * diffuse.albedo * multi_plus * direct_plus
    forced_source = 0.5 * diffuse.albedo * (gamma * multi_plus + multi_minus) * forced_minus
    inv_slant = inv_incident + inv_viewing
    angle_factor = incident / (incident + viewing)
    single = (0.25 * original.albedo * direct_phase * jnp.exp(-original.tau[:-1] * inv_incident)
              * -jnp.expm1(-original.dtau * inv_slant) * angle_factor)
    multiple = (a_source * -jnp.expm1(-diffuse.dtau * inv_slant) * angle_factor
                + forced_source * _integrated_beam_difference(diffuse.dtau, inv_incident, eigenvalue, inv_viewing)
                + g_source * _positive_mode(diffuse.dtau, eigenvalue, viewing)
                + h_source * -jnp.expm1(-growth - diffuse.dtau * inv_viewing) / (eigenvalue * viewing + 1.0))
    sources = single + multiple

    @partial(jax.checkpoint, prevent_cse=False)
    def propagate(intensity, index):
        tau, contribution = diffuse.dtau[index], sources[index]
        return intensity * jnp.exp(-tau * inv_viewing) + contribution, None

    # Use the same indexed sweep for the per-angle source terms.
    intensity, _ = lax.scan(propagate, boundary, jnp.arange(diffuse.dtau.shape[0]), reverse=True)
    return intensity


def solve_reflected_tile(original, diffuse, cloud_fraction, ray_fraction, reflectance, geometry, settings,
                         angle_group=1):
    """Solve a column and integrate its top-of-atmosphere reflected intensities."""
    g = cloud_fraction * diffuse.asymmetry
    w = diffuse.albedo
    if settings.toon_coefficients == "eddington":
        g1 = (7.0 - w * (4.0 + 3.0 * g)) / 4.0
        g2 = (w * (4.0 - 3.0 * g) - 1.0) / 4.0
    else:
        g1 = (sqrt(3.0) / 2.0) * (2.0 - w * (1.0 + g))
        g2 = (sqrt(3.0) / 2.0) * w * (1.0 - g)
    eigenvalue = jnp.sqrt(3.0 * (1.0 - w) * (1.0 - w * g))
    gamma = g2 / (g1 + eigenvalue)
    growth = jnp.minimum(eigenvalue * diffuse.dtau, 35.0)
    ep = jnp.exp(growth)
    em = 1.0 / ep
    matrix, coupling = toon_matrix(gamma, ep, em, reflectance)
    factors = _factor_tridiagonal(matrix)
    coefficients = g1, g2, eigenvalue, gamma, growth, ep, em, coupling, factors, cloud_fraction, ray_fraction
    direct = _direct_phase(original.asymmetry, cloud_fraction, ray_fraction, geometry.cos_phase, settings)

    def intensity(incident, viewing):
        return _reflected_angle((incident, viewing), coefficients, (original, diffuse),
                                reflectance, direct, settings)

    incident, viewing, weight = geometry[:3]
    count = weight.size
    # Use the fewest groups allowed by the cap and split the work evenly.
    steps = (count + angle_group - 1) // angle_group
    group_width = (count + steps - 1) // steps
    if group_width > 1:
        pad = (0, steps * group_width - count)
        grouped_shape = (steps, group_width)
        # Pad with copies of the final ray at zero weight.
        incident = jnp.pad(incident, pad, mode="edge").reshape(grouped_shape)
        viewing = jnp.pad(viewing, pad, mode="edge").reshape(grouped_shape)
        weight = jnp.pad(weight, pad).reshape(grouped_shape)

    @partial(jax.checkpoint, prevent_cse=False)
    def accumulate(albedo, ray):
        incident, viewing, weight = ray
        if group_width > 1:
            intensities = jax.vmap(intensity)(incident, viewing)
            return albedo + (weight[:, None] * intensities).sum(axis=0), None
        return albedo + weight * intensity(incident, viewing), None

    albedo, _ = lax.scan(accumulate, jnp.zeros_like(w[0]), (incident, viewing, weight))
    return albedo


@partial(jax.jit, static_argnames=("width", "opacity_unroll", "angle_group"))
def reflected_tile(tables, axes, atmosphere, interpolate, start, width, encoding, opacity_unroll,
                   mask, cloud, surface, geometry, settings, spectral_start, angle_group=1, raman=None):
    rayleigh = rayleigh_tau(tables, atmosphere, start, width, mask)
    gas = accumulate_gas_tau(jnp.zeros_like(rayleigh), tables, axes, atmosphere, interpolate,
                             start, width, encoding, opacity_unroll, mask)
    # Finish the opacity tile before the solve. Otherwise XLA can split the
    # species sum into one pass over the tile per species.
    gas, rayleigh = lax.optimization_barrier((gas, rayleigh))
    reflectance = interpolate_tile(*surface, spectral_start, width)
    factor = _RAYLEIGH_BASELINE if raman is None else lax.dynamic_slice_in_dim(raman, spectral_start, width)

    def solve(depth, albedo, asymmetry):
        optics = reflected_optics(gas, rayleigh, depth, albedo, asymmetry, settings.delta_eddington, factor)
        return solve_reflected_tile(*optics, reflectance, geometry, settings, angle_group)

    if cloud is None:
        return solve(0.0, 0.0, 0.0)
    properties, brackets, patch = cloud
    opd, w0, g0 = (interpolate_tile(prop, brackets, spectral_start, width) for prop in properties)
    full = solve(opd, w0, g0)
    if patch is None:
        return full
    fraction, scale = patch
    hole = solve(0.0, 0.0, 0.0) if scale is None else solve(scale * opd, w0, g0)
    return (1.0 - fraction) * full + fraction * hole


@partial(jax.jit, static_argnames=("tile_size", "opacity_unroll", "angle_group"))
def resident_reflected(tables, axes, species_mu, wavelength, inputs, tile_size, encoding, opacity_unroll,
                       mask, cloud, surface, phase, settings, angle_group=1):
    atmosphere, interpolate = prepare_column_optics(axes, species_mu, *inputs)
    cloud, surface = prepare_scattering_grids(cloud, surface, wavelength, tile_size)
    geometry = reflected_geometry(phase, wavelength.dtype)
    raman = pollack_factor(wavelength) if settings.raman == "pollack" else None

    @partial(jax.checkpoint, static_argnums=(1,))
    def compute(start, width):
        return reflected_tile(tables, axes, atmosphere, interpolate, start, width, encoding,
                              opacity_unroll, mask, cloud, surface, geometry, settings, start, angle_group, raman)

    return map_wavelength_tiles(compute, wavelength.size, tile_size)


@partial(jax.jit, static_argnames=("source", "species", "tile_size", "opacity_unroll", "angle_group"))
def streamed_reflected(source, species, axes, species_mu, wavelength, inputs, tile_size, encoding,
                       opacity_unroll, mask, cloud, surface, phase, settings, angle_group):
    atmosphere, interpolation = prepare_column_optics(axes, species_mu, *inputs)
    cloud, surface = prepare_scattering_grids(cloud, surface, wavelength, tile_size)
    geometry = reflected_geometry(phase, wavelength.dtype)
    raman = pollack_factor(wavelength) if settings.raman == "pollack" else None

    if raman is not None:
        raman = jnp.pad(raman, (0, -wavelength.size % tile_size), constant_values=_RAYLEIGH_BASELINE)

    def evaluate(tables, packed, start):
        return reflected_tile(tables, axes, atmosphere, packed, 0, tile_size, encoding,
                              opacity_unroll, mask, cloud, surface, geometry, settings, start, angle_group, raman)

    return stream_tiles(source, species, axes, wavelength, interpolation, tile_size, evaluate)
