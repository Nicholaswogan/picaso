"""Check layer adding against the uneliminated two-stream boundary conditions."""

import numpy as np
import pytest

pytest.importorskip("jax")
import jax.numpy as jnp

from picaso.experimental_jax.toon import add_layer


def test_adding_matches_direct_boundary_solve(precision):
    # A nonzero diffuse source at each boundary and two distinct viewing
    # rays exercise both the slope and the intercept of each affine map.
    gamma = np.array([0.52, -0.04, 0.93])
    growth = np.array([1e-8, 0.8, 0.2])
    decay = np.exp(-growth)
    up, down = np.array([0.2, 0.6, 0.1]), np.array([0.3, 0.1, 0.4])
    up_b, down_b = np.array([0.2, 0.2, 0.3]), np.array([0.3, 0.5, 0.1])
    transmission = np.array([[1., 1.], [0.6, 0.3], [0.4, 0.2]])
    positive = np.array([[0., 0.], [0.3, 0.5], [0.1, 0.2]])
    negative = np.array([[0., 0.], [0.6, 0.2], [0.2, 0.1]])
    source = np.array([[0., 0.], [0.4, 0.1], [0.5, 0.3]])
    R, S = 0.85, 0.12
    A, B = np.array([0.5, 0.25]), np.array([0.3, 0.8])
    state = tuple(map(jnp.asarray, (R, S, A, B)))
    for i in reversed(range(3)):
        state = add_layer(state, jnp.asarray(gamma[i]), jnp.asarray(growth[i]), jnp.asarray(decay[i]),
                          (up[i], down[i]), (up_b[i], down_b[i]), transmission[i],
                          positive[i], negative[i], source[i])

    # Solve all six mode amplitudes simultaneously by matching both
    # streams at the two interior interfaces and imposing the boundaries.
    def residual(modes, incident):
        x, y = modes.reshape(2, 3)
        d_top = down + gamma * decay * x + y
        u_top = up + decay * x + gamma * y
        d_bot = down_b + gamma * x + decay * y
        u_bot = up_b + x + gamma * decay * y
        return np.r_[d_top[0] - incident, d_top[1:] - d_bot[:-1],
                     u_top[1:] - u_bot[:-1], u_bot[-1] - R * d_bot[-1] - S]

    zero = np.zeros(6)
    matrix = np.column_stack([residual(v, 0.) - residual(zero, 0.) for v in np.eye(6)])
    for incident in (0., 0.7):
        x, y = np.linalg.solve(matrix, -residual(zero, incident)).reshape(2, 3)
        upward = up[0] + decay[0] * x[0] + gamma[0] * y[0]
        intensity = A * (down_b[-1] + gamma[-1] * x[-1] + decay[-1] * y[-1]) + B
        for i in reversed(range(3)):
            intensity = transmission[i] * intensity + positive[i] * x[i] + negative[i] * y[i] + source[i]
        r, s, a, b = state
        rtol = 2e-6 if precision == "float32" else 2e-13
        np.testing.assert_allclose(r * incident + s, upward, rtol=rtol)
        np.testing.assert_allclose(a * incident + b, intensity, rtol=rtol)
