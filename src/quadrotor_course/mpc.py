"""Reusable condensed prediction matrices and input-box constrained MPC."""

import numpy as np
import osqp
from scipy import sparse


def prediction_matrices(
    a: np.ndarray, b: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build X=Mx+NU for x1,...,xp and u0,...,u(p-1)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.ndim != 2 or b.shape[0] != len(a):
        raise ValueError("A must be square and B must have the same number of rows")
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    n, m = b.shape
    powers = [np.eye(n)]
    for _ in range(horizon):
        powers.append(powers[-1] @ a)
    prediction = np.vstack(powers[1:])
    inputs = np.zeros((horizon * n, horizon * m))
    for i in range(horizon):
        for j in range(i + 1):
            inputs[i * n : (i + 1) * n, j * m : (j + 1) * m] = powers[i - j] @ b
    return prediction, inputs


class BoxMPC:
    """Condense once; update only the linear term for each measured state error.

    Preserves MATLAB quadprog(H,b): minimize 0.5 UᵀHU + bᵀU,
    H=NᵀQ̄N+R̄ and b=NᵀQ̄M(x-xref), using the source coefficients
    without additional rescaling.
    """

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        horizon: int,
        state_weights: np.ndarray,
        control_weights: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ):
        self.prediction, self.inputs = prediction_matrices(a, b, horizon)
        self.state_size, self.control_size = b.shape
        q, r = np.asarray(state_weights, dtype=float), np.asarray(control_weights, dtype=float)
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (
            q.shape != (self.state_size,)
            or r.shape != (self.control_size,)
            or lower.shape != r.shape
            or upper.shape != r.shape
        ):
            raise ValueError("Weight and bound dimensions must match state and control dimensions")
        if (
            not all(np.all(np.isfinite(v)) for v in (a, b, q, r, lower, upper))
            or np.any(q < 0)
            or np.any(r <= 0)
            or np.any(lower >= upper)
        ):
            raise ValueError(
                "MPC requires finite matrices, nonnegative Q, positive R, and lower<upper"
            )
        repeated_q = np.tile(q, horizon)
        weighted_inputs = self.inputs.T * repeated_q
        self.hessian = weighted_inputs @ self.inputs + np.diag(np.tile(r, horizon))
        self.hessian = (self.hessian + self.hessian.T) / 2
        self.linear_map = weighted_inputs @ self.prediction
        self.lower, self.upper = np.tile(lower, horizon), np.tile(upper, horizon)
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.csc_matrix(np.triu(self.hessian)),
            q=np.zeros(horizon * self.control_size),
            A=sparse.eye(horizon * self.control_size, format="csc"),
            l=self.lower,
            u=self.upper,
            verbose=False,
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=10000,
            polishing=False,
            warm_starting=True,
            adaptive_rho_interval=50,
        )
        self.last_iterations = 0

    def solve(self, state_error: np.ndarray) -> np.ndarray:
        """Return the complete optimal control-deviation sequence, shape (p,m)."""
        state_error = np.asarray(state_error, dtype=float)
        if state_error.shape != (self.state_size,) or not np.all(np.isfinite(state_error)):
            raise ValueError("state_error must be a finite vector matching A")
        self.solver.update(q=self.linear_map @ state_error)
        result = self.solver.solve(raise_error=False)
        self.last_iterations = result.info.iter
        if result.info.status != "solved" or result.x is None:
            raise RuntimeError(
                f"MPC QP failed: {result.info.status}; iterations={result.info.iter}"
            )
        if (
            not np.all(np.isfinite(result.x))
            or np.any(result.x < self.lower - 1e-5)
            or np.any(result.x > self.upper + 1e-5)
        ):
            raise RuntimeError("MPC QP returned invalid or infeasible control")
        return result.x.reshape(-1, self.control_size)
