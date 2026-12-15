"""Fixed-step integration and exact linear model discretization."""

import numpy as np
from scipy.linalg import expm


def rk4(dynamics, state, control, step):
    """One classical fourth-order Runge–Kutta step with constant control."""
    k1 = dynamics(state, control)
    k2 = dynamics(state + step * k1 / 2, control)
    k3 = dynamics(state + step * k2 / 2, control)
    k4 = dynamics(state + step * k3, control)
    return state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def discretize(a, b, step):
    """Exact zero-order-hold discretization, including singular A matrices."""
    n, m = b.shape
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n] = a
    augmented[:n, n:] = b
    discrete = expm(step * augmented)
    return discrete[:n, :n], discrete[:n, n:]
