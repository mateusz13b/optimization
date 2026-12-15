"""Independent examples for the reusable control functions."""

import numpy as np
from numpy.testing import assert_allclose

from optim_course.control import design_lqi, kalman_step


def test_kalman_step_scalar_solution_and_input_ownership():
    estimate = np.array([0.0])
    covariance = np.array([[1.0]])
    corrected, uncertainty = kalman_step(
        estimate,
        covariance,
        np.array([2.0]),
        np.array([4.0]),
        np.eye(1),
        np.eye(1),
        np.eye(1),
        np.array([[1.0]]),
        np.array([[2.0]]),
    )
    # Prediction: x=2, P=2. Gain=1/2, so the observation moves x to 3.
    assert_allclose(corrected, [3.0])
    assert_allclose(uncertainty, [[1.0]])
    assert_allclose(estimate, [0.0])
    assert_allclose(covariance, [[1.0]])


def test_lqi_design_for_two_independent_channels():
    a = np.diag([0.9, 0.8])
    b = np.diag([0.2, 0.3])
    c = np.eye(2)
    gain = design_lqi(a, b, c, np.eye(2), np.eye(2), 0.1 * np.eye(2))
    augmented_a = np.block([[a, np.zeros((2, 2))], [-c, np.eye(2)]])
    augmented_b = np.vstack((b, np.zeros((2, 2))))
    assert gain.shape == (2, 4)
    assert max(abs(np.linalg.eigvals(augmented_a + augmented_b @ gain))) < 1
