"""Discrete LQI design and a linear Kalman filter step."""

import numpy as np
from scipy.linalg import solve_discrete_are


def design_lqi(a, b, c, state_cost, control_cost, integral_cost):
    """Return K for u = K @ [state_error, integral_error].

    A, B, C have shapes (n,n), (n,r), (m,n). Costs have shapes
    (n,n), (r,r), (m,m). The integral follows z[k+1] = z[k] - C x[k];
    callers add their reference to that update, without an extra time factor.
    """
    n, m = a.shape[0], c.shape[0]
    augmented_a = np.block([[a, np.zeros((n, m))], [-c, np.eye(m)]])
    augmented_b = np.vstack((b, np.zeros((m, b.shape[1]))))
    cost = np.block(
        [
            [state_cost, np.zeros((n, m))],
            [np.zeros((m, n)), integral_cost],
        ]
    )
    riccati = solve_discrete_are(augmented_a, augmented_b, cost, control_cost)
    return -np.linalg.solve(
        control_cost + augmented_b.T @ riccati @ augmented_b,
        augmented_b.T @ riccati @ augmented_a,
    )


def kalman_step(
    estimate, covariance, control, measurement, a, b, c, process_covariance, measurement_covariance
):
    """Predict, then correct a linear discrete model; return estimate and covariance.

    State, control, and measurement are one-dimensional arrays. All values
    must use the same coordinates (absolute states or deviations from equilibrium).
    Inputs are not modified; no filter history is kept inside this function.
    """
    predicted = a @ estimate + b @ control
    predicted_covariance = a @ covariance @ a.T + process_covariance
    innovation_covariance = c @ predicted_covariance @ c.T + measurement_covariance
    gain = np.linalg.solve(innovation_covariance, c @ predicted_covariance).T
    corrected = predicted + gain @ (measurement - c @ predicted)
    corrected_covariance = (np.eye(a.shape[0]) - gain @ c) @ predicted_covariance
    return corrected, corrected_covariance
