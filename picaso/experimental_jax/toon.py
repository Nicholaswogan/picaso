"""Layer interface and boundary equations shared by the Toon solvers."""

import jax
import jax.numpy as jnp


@jax.custom_jvp
def layer_ratio(numerator, denominator):
    """Return numerator / denominator, or zero where the denominator is not positive.

    Use it for per-layer quotients such as single-scattering albedo, whose denominator is an
    optical depth that can be tiny (for example in padded tile columns).
    """
    positive = denominator > 0.0
    return jnp.where(positive, numerator / jnp.where(positive, denominator, 1.0), 0.0)


@layer_ratio.defjvp
def _layer_ratio_jvp(primals, tangents):
    # Write the derivative as (dx - q dy) / y. The default quotient rule forms 1 / y**2, which
    # overflows float32 for optical depths below about 1e-19 and turns the gradient into NaN.
    (numerator, denominator), (d_numerator, d_denominator) = primals, tangents
    quotient = layer_ratio(numerator, denominator)
    positive = denominator > 0.0
    tangent = (d_numerator - quotient * d_denominator) / jnp.where(positive, denominator, 1.0)
    return quotient, jnp.where(positive, tangent, 0.0)


def _rows(first, odd, even, last):
    pairs = jnp.stack((odd, even), axis=1).reshape(-1, odd.shape[-1])
    return jnp.concatenate((first[None, :], pairs, last[None, :]), axis=0)


def toon_matrix(gamma, ep, em, reflectance):
    e1, e2 = ep + gamma * em, ep - gamma * em
    e3, e4 = gamma * ep + em, gamma * ep - em
    g = gamma[1:]
    a1 = (e1[:-1] + e3[:-1]) * (g - 1.0)
    b1 = (e2[:-1] + e4[:-1]) * (g - 1.0)
    c1 = 2.0 * (1.0 - g**2)
    a2 = 2.0 * (1.0 - gamma[:-1]**2)
    b2 = (e1[:-1] - e3[:-1]) * (g + 1.0)
    c2 = a1
    zero = jnp.zeros_like(gamma[0])
    a = _rows(zero, a1, a2, e1[-1] - reflectance * e3[-1])
    b = _rows(gamma[0] + 1.0, b1, b2, e2[-1] - reflectance * e4[-1])
    c = _rows(gamma[0] - 1.0, c1, c2, zero)
    return (a, b, c), (e1, e3)


def toon_rhs(gamma, coupling, source_up, source_down, top, bottom, reflectance):
    e1, e3 = coupling
    g = gamma[1:]
    plus_up, minus_up = source_up
    plus_down, minus_down = source_down
    plus_jump = plus_up[1:] - plus_down[:-1]
    minus_jump = minus_down[:-1] - minus_up[1:]
    d1 = (g - 1.0) * plus_jump + (1.0 - g) * minus_jump
    d2 = e3[:-1] * plus_jump + e1[:-1] * minus_jump

    return _rows(top - minus_up[0], d1, d2, bottom - plus_down[-1] + reflectance * minus_down[-1])
