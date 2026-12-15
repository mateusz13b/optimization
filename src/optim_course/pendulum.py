"""Propeller pendulum: integral discrete LQ control and Kalman estimation."""

from dataclasses import dataclass

import numpy as np

from .control import design_lqi, kalman_step
from .numerics import discretize, rk4


@dataclass(frozen=True)
class ModelParameters:
    """Coefficients of the supplied model, in the original assignment's units."""

    motor_rate: float = 15.38
    gravity: float = 81.56
    damping: float = 1.1
    linear_thrust: float = 2.06
    quadratic_thrust: float = -0.0111

    def __post_init__(self):
        if not all(np.isfinite(value) for value in vars(self).values()):
            raise ValueError("model coefficients must be finite")


@dataclass(frozen=True)
class SimulationResult:
    """States at N+1 boundaries; estimates and commands for N intervals."""

    time: np.ndarray
    estimate_time: np.ndarray
    state: np.ndarray
    estimate: np.ndarray
    control: np.ndarray
    reference: float
    gain: np.ndarray
    control_limits: np.ndarray


@dataclass(frozen=True)
class Config:
    """Model, controller tuning, noise, and actuator settings in source units."""

    steps: int = 50
    sample_time: float = 0.05
    equilibrium_input: float = 30.0
    actuator_efficiency: float = 0.95
    parameters: ModelParameters = ModelParameters()
    initial_state: tuple[float, float, float] = (0.0, 0.0, 0.0)
    state_weights: tuple[float, ...] = (0.001, 10.0, 1.0)
    integral_weight: float = 0.01
    control_weight: float = 0.001
    process_variances: tuple[float, ...] = (0.1, 0.0001, 0.001)
    measurement_variance: float = 0.0001
    control_limits: tuple[float, float] = (0.0, 100.0)

    def __post_init__(self):
        if not isinstance(self.steps, int) or self.steps < 1 or self.sample_time <= 0:
            raise ValueError("steps and sample_time must be positive")
        scalar_settings = (
            self.sample_time,
            self.equilibrium_input,
            self.actuator_efficiency,
            self.integral_weight,
            self.control_weight,
            self.measurement_variance,
        )
        if not np.all(np.isfinite(scalar_settings)):
            raise ValueError("all configuration values must be finite")
        if not 0 <= self.actuator_efficiency <= 1:
            raise ValueError("actuator_efficiency must be between zero and one")
        if not isinstance(self.parameters, ModelParameters):
            raise TypeError("parameters must be ModelParameters")
        if len(self.initial_state) != 3 or not np.all(np.isfinite(self.initial_state)):
            raise ValueError("initial_state must contain three finite values")
        if (
            len(self.state_weights) != 3
            or not np.all(np.isfinite(self.state_weights))
            or min(self.state_weights) < 0
        ):
            raise ValueError("state_weights must contain three nonnegative values")
        if (
            len(self.process_variances) != 3
            or not np.all(np.isfinite(self.process_variances))
            or min(self.process_variances) < 0
        ):
            raise ValueError("process_variances must contain three nonnegative values")
        if self.measurement_variance <= 0 or self.control_weight <= 0 or self.integral_weight <= 0:
            raise ValueError("measurement, control, and integral weights must be positive")
        if (
            len(self.control_limits) != 2
            or not np.all(np.isfinite(self.control_limits))
            or self.control_limits[0] >= self.control_limits[1]
        ):
            raise ValueError("control_limits must be an increasing pair")
        if not self.control_limits[0] <= self.equilibrium_input <= self.control_limits[1]:
            raise ValueError("equilibrium_input must lie inside control_limits")


def dynamics(
    state: np.ndarray, control: float, parameters: ModelParameters = ModelParameters()
) -> np.ndarray:
    """Continuous motor, angle, and angular-velocity derivatives."""
    motor, angle, velocity = state
    return np.array(
        [
            parameters.motor_rate * (control - motor),
            velocity,
            -parameters.gravity * np.sin(angle)
            - parameters.damping * velocity
            + parameters.linear_thrust * motor
            + parameters.quadratic_thrust * np.sign(motor) * motor**2,
        ]
    )


def linearize(
    state: np.ndarray, parameters: ModelParameters = ModelParameters()
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic continuous-time Jacobians with respect to state and input."""
    return (
        np.array(
            [
                [-parameters.motor_rate, 0, 0],
                [0, 0, 1],
                [
                    parameters.linear_thrust + 2 * parameters.quadratic_thrust * abs(state[0]),
                    -parameters.gravity * np.cos(state[1]),
                    -parameters.damping,
                ],
            ]
        ),
        np.array([[parameters.motor_rate], [0], [0]]),
    )


def equilibrium_state(
    control: float, parameters: ModelParameters = ModelParameters()
) -> np.ndarray:
    """Return the stationary state on the principal arcsine branch."""
    if parameters.gravity == 0:
        raise ValueError("gravity coefficient must be nonzero")
    sine = (
        parameters.linear_thrust * control
        + parameters.quadratic_thrust * np.sign(control) * control**2
    ) / parameters.gravity
    if not np.isfinite(sine) or abs(sine) >= 1:
        raise ValueError("equilibrium input must admit a nonsingular pendulum equilibrium")
    return np.array([control, np.arcsin(sine), 0.0])


def simulate(
    config: Config = Config(), seed: int = 42, *, feedback_gain: np.ndarray | None = None
) -> SimulationResult:
    """Run the source algorithm, preserving its estimator and integrator order.

    States include t=0; estimates are corrected at measurement times before
    plant integration. Control values apply over the following sample interval.
    The target is the angle at equilibrium_input, not an independent setpoint.
    An optional (1,4) gain replaces LQI design; its sign convention is u=K[x,z].
    """
    rng = np.random.default_rng(seed)
    u0 = config.equilibrium_input
    x0 = equilibrium_state(u0, config.parameters)
    a, b = discretize(*linearize(x0, config.parameters), config.sample_time)
    c = np.array([[0.0, 1.0, 0.0]])
    if feedback_gain is None:
        feedback_gain = design_lqi(
            a,
            b,
            c,
            np.diag(config.state_weights),
            np.array([[config.control_weight]]),
            np.array([[config.integral_weight]]),
        )
    feedback_gain = np.asarray(feedback_gain, dtype=float)
    if feedback_gain.shape != (1, 4) or not np.all(np.isfinite(feedback_gain)):
        raise ValueError("feedback_gain must be a finite (1,4) matrix")
    gain = feedback_gain.ravel().copy()
    process_cov = np.diag(config.process_variances)
    measurement_var = config.measurement_variance
    state = np.array(config.initial_state, dtype=float)
    estimate, covariance = state - x0, np.zeros((3, 3))
    integral, delta_u = 0.0, -u0
    states, estimates, controls = [state.copy()], [], []
    for _ in range(config.steps):
        measurement = state[1] + np.sqrt(measurement_var) * rng.normal()
        estimate, covariance = kalman_step(
            estimate,
            covariance,
            np.array([delta_u]),
            np.array([measurement - x0[1]]),
            a,
            b,
            c,
            process_cov,
            np.array([[measurement_var]]),
        )
        delta_u = gain[:3] @ estimate + gain[3] * integral
        control = np.clip(delta_u + u0, *config.control_limits)
        state = rk4(
            lambda x, u: dynamics(x, u, config.parameters),
            state,
            config.actuator_efficiency * control,
            config.sample_time,
        )
        state += np.sqrt(config.process_variances) * rng.normal(size=3)
        integral += x0[1] - (x0 + estimate)[1]
        states.append(state.copy())
        estimates.append(x0 + estimate)
        controls.append(control)
    return SimulationResult(
        time=np.arange(config.steps + 1) * config.sample_time,
        estimate_time=np.arange(config.steps) * config.sample_time,
        state=np.array(states),
        estimate=np.array(estimates),
        control=np.array(controls),
        reference=float(x0[1]),
        gain=gain,
        control_limits=np.array(config.control_limits),
    )
