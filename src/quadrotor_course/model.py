"""Twelve-state rigid-body model with body-to-world ZYX Euler rotation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelParameters:
    """Mass [kg], gravity [m/s²], principal inertias [kg m²], and arm [m]."""

    mass: float = 1.2
    gravity: float = 9.81
    inertia: tuple[float, float, float] = (0.014, 0.014, 0.025)
    arm_length: float = 0.23

    def __post_init__(self) -> None:
        values = (self.mass, self.gravity, self.arm_length, *self.inertia)
        if len(self.inertia) != 3 or not np.all(np.isfinite(values)) or min(values) <= 0:
            raise ValueError(
                "Model parameters must be finite and positive; inertia has three entries"
            )

    @property
    def hover_control(self) -> np.ndarray:
        return np.array([self.mass * self.gravity, 0.0, 0.0, 0.0])


def rotation_matrix(angles: np.ndarray) -> np.ndarray:
    """Return Rz(yaw) Ry(pitch) Rx(roll), mapping body vectors into world."""
    roll, pitch, yaw = angles
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def dynamics(
    state: np.ndarray, control: np.ndarray, parameters: ModelParameters = ModelParameters()
) -> np.ndarray:
    """Derivative of [position, velocity, roll/pitch/yaw, body angular velocity]."""
    roll, pitch, _ = state[6:9]
    if abs(np.cos(pitch)) < 1e-8:
        raise ValueError("ZYX Euler coordinates are singular at pitch ±pi/2")
    angular_velocity = state[9:12]
    thrust = rotation_matrix(state[6:9])[:, 2] * control[0] / parameters.mass
    acceleration = thrust - np.array([0.0, 0.0, parameters.gravity])
    euler_map = np.array(
        [
            [1.0, 0.0, -np.sin(pitch)],
            [0.0, np.cos(roll), np.cos(pitch) * np.sin(roll)],
            [0.0, -np.sin(roll), np.cos(pitch) * np.cos(roll)],
        ]
    )
    angle_rates = np.linalg.solve(euler_map, angular_velocity)
    inertia = np.array(parameters.inertia)
    angular_acceleration = (
        control[1:] - np.cross(angular_velocity, inertia * angular_velocity)
    ) / inertia
    return np.concatenate((state[3:6], acceleration, angle_rates, angular_acceleration))


def hover_linearization(
    parameters: ModelParameters = ModelParameters(), yaw: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic continuous Jacobians at level hover with the given fixed yaw."""
    a, b = np.zeros((12, 12)), np.zeros((12, 4))
    a[:3, 3:6] = np.eye(3)
    a[3:6, 6:9] = parameters.gravity * np.array(
        [[np.sin(yaw), np.cos(yaw), 0.0], [-np.cos(yaw), np.sin(yaw), 0.0], [0.0, 0.0, 0.0]]
    )
    a[6:9, 9:12] = np.eye(3)
    b[5, 0] = 1 / parameters.mass
    b[9:12, 1:4] = np.diag(1 / np.array(parameters.inertia))
    return a, b
