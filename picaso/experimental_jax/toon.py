"""Layer interface and boundary equations shared by the Toon solvers."""

import jax.numpy as jnp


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
