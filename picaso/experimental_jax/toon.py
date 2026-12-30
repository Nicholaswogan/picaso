"""Layer adding and source integrals shared by the Toon solvers."""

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


def _positive_mode(tau, eigenvalue, viewing):
    """Integrate the growing homogeneous mode along an outgoing ray."""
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


def add_layer(state, gamma, growth, decay, upper, lower, transmission, positive, negative, source):
    """Add one layer above a stack with U = R D + S and I = A D + B.

    U and D are the upward and downward diffuse streams at the stack's
    top. I is the outgoing intensity along each viewing ray. X and Y are
    the homogeneous amplitudes referenced to the bottom and top of the
    new layer, respectively. With e = decay and g = gamma, the streams are

        D_top    = down   + g e X + Y     U_top    = up   + e X + g Y
        D_bottom = down_b + g X + e Y     U_bottom = up_b + X + g e Y

    The ray integral is

        I_top = transmission * I_bottom + positive * X + negative * Y + source.

    The diffuse flux update (R, S) is the upward adding recurrence in
    Shonk & Hogan (2008), Eqs. (9)-(12), doi:10.1175/2007JCLI1940.1,
    and Robinson & Crisp (2018), Eqs. (6)-(8), doi:10.1016/j.jqsrt.2018.03.002.
    We also carry (A, B) for each ray to obtain the emergent intensity
    in the same upward sweep without reconstructing the interior fields.
    """
    R, S, A, B = state
    up, down = upper
    up_b, down_b = lower
    loss = -jnp.expm1(-2.0 * growth)
    # Factor 1 - gamma**2 before adding the optical-depth correction
    # to retain precision in thin, nearly conservative layers.
    contrast = (1.0 - gamma) * (1.0 + gamma)
    denom = contrast + gamma * (gamma - R) * loss

    # With d = D_top - down, Y = d - gamma * decay * X.
    # Apply U_bottom = R D_bottom + S to get X = x0 + x1 * d.
    x0 = (S - up_b + R * down_b) / denom
    x1 = decay * (R - gamma) / denom
    through = decay * contrast
    gain = through / denom
    # D_bottom = offset + gain * d
    offset = down_b + gamma * loss * x0
    # Equivalent to gamma + through * x1, with an exact transparent limit.
    R_top = R + (gamma - R) * (1.0 - gamma * R) * loss / denom
    S_top = up + through * x0 - R_top * down
    weight = positive - negative * gamma * decay
    A_top = transmission * A * gain + negative + weight * x1
    B_top = transmission * (B + A * offset) + source + weight * x0 - A_top * down
    return R_top, S_top, A_top, B_top
