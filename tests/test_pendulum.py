"""Numerical contracts, independent of plot styling and implementation details."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from optim_course.numerics import discretize, rk4
from optim_course.pendulum import Config, dynamics, equilibrium_state, linearize, simulate


def test_equilibrium_and_analytic_linearization():
    config = Config()
    motor = config.equilibrium_input
    state = equilibrium_state(motor, config.parameters)
    assert_allclose(dynamics(state, motor), 0, atol=1e-12)
    a, b = linearize(state)
    epsilon = 1e-5
    numeric = np.column_stack(
        [
            (dynamics(state + epsilon * e, motor) - dynamics(state - epsilon * e, motor))
            / (2 * epsilon)
            for e in np.eye(3)
        ]
    )
    assert_allclose(a, numeric, atol=1e-8)
    assert_allclose(
        b[:, 0],
        (dynamics(state, motor + epsilon) - dynamics(state, motor - epsilon)) / (2 * epsilon),
        atol=1e-8,
    )


def test_exact_discretization_for_double_integrator():
    a, b = discretize(np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), 0.2)
    assert_allclose(a, [[1, 0.2], [0, 1]])
    assert_allclose(b, [[0.02], [0.2]])


def test_rk4_converges_at_fourth_order():
    errors = []
    for steps in [4, 8]:
        state = np.array([1.0])
        for _ in range(steps):
            state = rk4(lambda x, u: -x, state, None, 1 / steps)
        errors.append(abs(state[0] - np.exp(-1)))
    assert 15 < errors[0] / errors[1] < 19


def test_reproducibility_bounds_and_time_alignment():
    result = simulate()
    repeat = simulate()
    assert_allclose(result.state, repeat.state)
    assert result.state.shape == (51, 3)
    assert result.estimate.shape == (50, 3)
    assert_allclose(result.time[:-1], result.estimate_time)
    assert np.all(np.isfinite(result.state))
    assert np.all((result.control >= 0) & (result.control <= 100))
    assert abs(result.state[-1, 1] - result.reference) < 0.15


def test_augmented_closed_loop_is_stable():
    result = simulate()
    u0 = 30
    equilibrium = np.array([u0, result.reference, 0])
    a, b = discretize(*linearize(equilibrium), 0.05)
    augmented_a = np.block([[a, np.zeros((3, 1))], [np.array([[0.0, -1.0, 0.0]]), np.ones((1, 1))]])
    augmented_b = np.vstack((b, [[0.0]]))
    assert np.max(abs(np.linalg.eigvals(augmented_a + augmented_b @ result.gain[None]))) < 1


def test_process_noise_free_configuration_and_invalid_equilibrium():
    assert np.all(np.isfinite(simulate(Config(process_variances=(0.0, 0.0, 0.0))).state))
    with pytest.raises(ValueError, match="equilibrium"):
        simulate(Config(equilibrium_input=100))
    with pytest.raises(ValueError, match="positive"):
        Config(steps=0)


def test_initial_state_and_external_feedback_gain():
    initial = (12.0, 0.2, -0.1)
    config = Config(initial_state=initial)
    result = simulate(config, feedback_gain=np.zeros((1, 4)))
    assert_allclose(result.state[0], initial)
    assert_allclose(result.control, config.equilibrium_input)
    assert_allclose(result.gain, 0)
    with pytest.raises(ValueError, match="feedback_gain"):
        simulate(feedback_gain=np.zeros(4))


def test_default_experiment_regression():
    result = simulate()
    assert_allclose(result.reference, 0.6883164657597319, atol=1e-12, rtol=0)
    assert_allclose(result.state[-1, 1], 0.6735870832477527, atol=1e-10, rtol=0)
    assert_allclose(
        result.control[[0, -1]], [46.649123559368746, 30.73429550482079], atol=1e-10, rtol=0
    )
