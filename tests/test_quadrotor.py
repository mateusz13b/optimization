"""Independent numerical contracts for dynamics, prediction, and constrained MPC."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quadrotor_course.model import ModelParameters, dynamics, hover_linearization, rotation_matrix
from quadrotor_course.mpc import BoxMPC, prediction_matrices
from quadrotor_course.numerics import discretize, rk4
from quadrotor_course.simulation import SimulationConfig, simulate


def test_hover_equilibrium_and_analytic_jacobians():
    parameters = ModelParameters()
    state = np.zeros(12)
    state[8] = 0.37
    control = parameters.hover_control
    assert_allclose(dynamics(state, control), np.zeros(12), atol=1e-14)
    a, b = hover_linearization(parameters, yaw=state[8])
    epsilon = 1e-6
    numeric_a = np.column_stack(
        [
            (dynamics(state + epsilon * e, control) - dynamics(state - epsilon * e, control))
            / (2 * epsilon)
            for e in np.eye(12)
        ]
    )
    numeric_b = np.column_stack(
        [
            (dynamics(state, control + epsilon * e) - dynamics(state, control - epsilon * e))
            / (2 * epsilon)
            for e in np.eye(4)
        ]
    )
    assert_allclose(a, numeric_a, atol=2e-8)
    assert_allclose(b, numeric_b, atol=2e-8)


def test_rotation_is_right_handed_and_orthonormal():
    rotation = rotation_matrix(np.array([0.3, -0.4, 1.2]))
    assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-14)
    assert_allclose(np.linalg.det(rotation), 1.0)
    assert_allclose(
        rotation_matrix(np.array([0.0, 0.0, np.pi / 2])) @ [1, 0, 0], [0, 1, 0], atol=1e-14
    )


def test_prediction_matrices_match_explicit_rollout():
    a = np.array([[1.0, 0.2], [0.0, 1.0]])
    b = np.array([[0.02], [0.2]])
    prediction, inputs = prediction_matrices(a, b, 4)
    state = np.array([0.3, -0.2])
    initial = state.copy()
    controls = np.array([0.1, -0.5, 0.2, 0.4])
    rollout = []
    for control in controls:
        state = a @ state + b[:, 0] * control
        rollout.extend(state)
    assert_allclose(prediction @ initial + inputs @ controls, rollout)


def test_box_qp_preserves_matlab_objective():
    controller = BoxMPC(
        np.ones((1, 1)), np.ones((1, 1)), 2, np.ones(1), np.ones(1), np.array([-0.4]), np.ones(1)
    )
    assert_allclose(controller.hessian, [[3, 1], [1, 2]])
    assert_allclose(controller.linear_map[:, 0], [2, 1])
    plan = controller.solve(np.ones(1))
    assert_allclose(plan[:, 0], [-0.4, -0.3], atol=1e-6)
    assert_allclose(controller.solve(np.zeros(1)), 0, atol=1e-6)


def test_exact_discretization_and_rk4():
    a, b = discretize(np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), 0.2)
    assert_allclose(a, [[1, 0.2], [0, 1]])
    assert_allclose(b, [[0.02], [0.2]])
    state = np.array([1.0])
    for _ in range(10):
        state = rk4(lambda x, u: -x, state, None, 0.1)
    assert_allclose(state, [np.exp(-1)], atol=4e-7)


def test_multirate_simulation_schedule_and_bounds():
    config = SimulationConfig(duration=1.0)
    result = simulate(config)
    assert result.state.shape == (51, 12)
    assert_allclose(result.control_indices, [0, 10, 20, 30, 40])
    for start in result.control_indices:
        assert_allclose(result.control[start : start + 10], np.tile(result.control[start], (10, 1)))
        expected = int(np.ceil((start + 1) / 51 * len(config.waypoints))) - 1
        assert_allclose(result.reference[start, :3], config.waypoints[expected])
    deviations = result.control - config.model.hover_control
    assert np.all(deviations >= np.array(config.lower_deviation) - 1e-5)
    assert np.all(deviations <= np.array(config.upper_deviation) + 1e-5)
    assert np.all(np.isfinite(result.state))
    assert np.linalg.norm(result.state[-1, :3]) > 0.01


@pytest.mark.parametrize(
    "settings",
    [
        {"step": float("nan")},
        {"control_period": 0.21},
        {"horizon": 0},
        {"waypoints": ()},
        {"control_weights": (0.0, 1.0, 1.0, 1.0)},
    ],
)
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        SimulationConfig(**settings)


def test_model_rejects_invalid_inertia_and_euler_singularity():
    with pytest.raises(ValueError):
        ModelParameters(inertia=(0.01, -0.01, 0.02))
    state = np.zeros(12)
    state[7] = np.pi / 2
    with pytest.raises(ValueError, match="singular"):
        dynamics(state, ModelParameters().hover_control)


def test_default_fifty_second_flight_reaches_last_waypoint():
    result = simulate()
    assert result.state.shape == (2501, 12)
    assert len(result.control_indices) == 250
    assert np.all(np.isfinite(result.state))
    assert_allclose(result.state[-1, :3], result.config.waypoints[-1], atol=0.02)
    assert np.max(np.abs(result.state[:, 7])) < 1.2
    deviations = result.control - result.config.model.hover_control
    assert np.all(deviations >= np.array(result.config.lower_deviation) - 1e-5)
    assert np.all(deviations <= np.array(result.config.upper_deviation) + 1e-5)
