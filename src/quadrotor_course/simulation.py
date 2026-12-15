"""Deterministic multirate MPC simulation with the source waypoint schedule."""

from dataclasses import dataclass, field

import numpy as np

from .model import ModelParameters, dynamics, hover_linearization
from .mpc import BoxMPC
from .numerics import discretize, rk4

DEFAULT_WAYPOINTS = (
    (1.0, 0.75, 0.5),
    (3.0, 0.75, 0.5),
    (3.0, 2.25, 0.5),
    (1.0, 2.25, 0.5),
    (1.0, 0.75, 2.5),
    (3.0, 0.75, 2.5),
    (3.0, 2.25, 2.5),
    (1.0, 2.25, 2.5),
    (1.0, 0.75, 0.5),
    (3.0, 0.75, 2.5),
    (3.0, 2.25, 0.5),
    (1.0, 0.75, 2.5),
)


@dataclass(frozen=True)
class SimulationConfig:
    """Physical model, timing, reference path, and diagonal MPC tuning."""

    step: float = 0.02
    control_period: float = 0.2
    duration: float = 50.0
    horizon: int = 20
    initial_state: tuple[float, ...] = (0.0,) * 12
    waypoints: tuple[tuple[float, float, float], ...] = DEFAULT_WAYPOINTS
    state_weights: tuple[float, ...] = (
        80.0,
        80.0,
        120.0,
        15.0,
        15.0,
        20.0,
        20.0,
        20.0,
        5.0,
        1.0,
        1.0,
        0.5,
    )
    control_weights: tuple[float, ...] = (0.2, 5.0, 5.0, 1.0)
    lower_deviation: tuple[float, ...] = (-3.0, -0.1, -0.1, -0.1)
    upper_deviation: tuple[float, ...] = (3.0, 0.1, 0.1, 0.1)
    model: ModelParameters = field(default_factory=ModelParameters)

    def __post_init__(self) -> None:
        if not np.all(np.isfinite((self.step, self.control_period, self.duration))):
            raise ValueError("Simulation times must be finite")
        if min(self.step, self.control_period, self.duration) <= 0:
            raise ValueError("Simulation times must be positive")
        for label, value in (("control_period", self.control_period), ("duration", self.duration)):
            ratio = value / self.step
            if not np.isclose(ratio, round(ratio), rtol=0, atol=1e-8) or round(ratio) < 1:
                raise ValueError(f"{label} must be a positive integer multiple of step")
        if not isinstance(self.horizon, int) or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        vectors = (
            (self.initial_state, 12, "initial_state"),
            (self.state_weights, 12, "state_weights"),
            (self.control_weights, 4, "control_weights"),
            (self.lower_deviation, 4, "lower_deviation"),
            (self.upper_deviation, 4, "upper_deviation"),
        )
        for values, size, label in vectors:
            array = np.asarray(values, dtype=float)
            if array.shape != (size,) or not np.all(np.isfinite(array)):
                raise ValueError(f"{label} must contain {size} finite values")
        points = np.asarray(self.waypoints, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 1
            or not np.all(np.isfinite(points))
        ):
            raise ValueError("waypoints must be a nonempty collection of finite xyz points")
        if np.any(np.asarray(self.state_weights) < 0) or np.any(
            np.asarray(self.control_weights) <= 0
        ):
            raise ValueError("State weights must be nonnegative and control weights positive")
        if np.any(np.asarray(self.lower_deviation) >= np.asarray(self.upper_deviation)):
            raise ValueError("Each lower control deviation must be below its upper bound")
        if self.model.hover_control[0] + self.lower_deviation[0] < 0:
            raise ValueError("Thrust lower bound must not permit negative total thrust")


@dataclass(frozen=True)
class SimulationResult:
    """States at sample boundaries; control/reference held on subsequent intervals.

    The final control and reference repeat the last held values for plotting.
    solver_iterations corresponds one-to-one with control_indices.
    """

    time: np.ndarray
    state: np.ndarray
    control: np.ndarray
    reference: np.ndarray
    control_indices: np.ndarray
    solver_iterations: np.ndarray
    config: SimulationConfig


def simulate(config: SimulationConfig = SimulationConfig()) -> SimulationResult:
    """Run nonlinear RK4 dynamics with constrained linear MPC at integer cadence."""
    intervals = round(config.duration / config.step)
    cadence = round(config.control_period / config.step)
    samples = intervals + 1
    a, b = discretize(*hover_linearization(config.model), config.control_period)
    controller = BoxMPC(
        a,
        b,
        config.horizon,
        np.array(config.state_weights),
        np.array(config.control_weights),
        np.array(config.lower_deviation),
        np.array(config.upper_deviation),
    )
    time = np.arange(samples) * config.step
    states = np.empty((samples, 12))
    states[0] = config.initial_state
    controls, references = np.empty((samples, 4)), np.empty((samples, 12))
    updates, iterations = [], []
    control, reference = config.model.hover_control, np.zeros(12)
    for index in range(intervals):
        try:
            if index % cadence == 0:
                waypoint_index = int(np.ceil((index + 1) / samples * len(config.waypoints))) - 1
                reference = np.zeros(12)
                reference[:3] = config.waypoints[waypoint_index]
                plan = controller.solve(states[index] - reference)
                control = config.model.hover_control + plan[0]
                updates.append(index)
                iterations.append(controller.last_iterations)
            controls[index], references[index] = control, reference
            states[index + 1] = rk4(
                lambda x, u: dynamics(x, u, config.model), states[index], control, config.step
            )
            if not np.all(np.isfinite(states[index + 1])):
                raise RuntimeError("Nonlinear state became nonfinite")
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            raise RuntimeError(
                f"Simulation failed at step {index}, t={time[index]:.4f}s: {error}"
            ) from error
    controls[-1], references[-1] = controls[-2], references[-2]
    return SimulationResult(
        time,
        states,
        controls,
        references,
        np.array(updates, dtype=int),
        np.array(iterations, dtype=int),
        config,
    )
