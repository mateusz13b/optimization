"""Fixed-step integration and exact zero-order-hold discretization."""

from collections.abc import Callable

import numpy as np
from scipy.linalg import expm


def rk4(dynamics: Callable, state: np.ndarray, control: np.ndarray, step: float) -> np.ndarray:
    """Integrate one classical RK4 step with a held control input."""
    k1 = dynamics(state, control)
    k2 = dynamics(state + step * k1 / 2, control)
    k3 = dynamics(state + step * k2 / 2, control)
    k4 = dynamics(state + step * k3, control)
    return state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def discretize(a: np.ndarray, b: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretize x'=Ax+Bu exactly under zero-order hold."""
    n, m = b.shape
    augmented = np.zeros((n + m, n + m))
    augmented[:n, :n], augmented[:n, n:] = a, b
    discrete = expm(step * augmented)
    return discrete[:n, :n], discrete[:n, n:]
