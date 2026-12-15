# Quadrotor MPC

A Python implementation of assignment 2: a constrained linear MPC controller follows twelve 3D waypoints using a nonlinear quadrotor model. The controller predicts motion around level hover; the simulation integrates the full rigid-body equations.

![Animated quadrotor flight with synchronized position plots](docs/flight.gif)

The animation covers the complete 50-second flight at 2× playback speed.

## State and control plots

![Velocity, attitude, body rates, thrust, torques, and MPC solver iterations](docs/diagnostics.png)

[Flight path and position response](docs/flight.png) · [Flight SVG](docs/flight.svg) · [Diagnostics SVG](docs/diagnostics.svg)

## Run

Requires Python 3.11 or newer. From this directory:

```bash
python -m venv .venv
```

Activate `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then:

```bash
python -m pip install -e ".[dev]"
quadrotor-course --show
```

`python -m quadrotor_course` is an alternative entry point. Without `--show`, the experiment exports its results without opening windows.

The flight window shows a moving quadrotor, its traveled path, the active target, and synchronized cursors on the position plots. **Pause**, **Restart**, and **Space** control playback. Drag the 3D axes to rotate the view. Playback defaults to **2×** speed and repeats automatically; the integration and control rates are unaffected.

A second window shows velocity, attitude, body rates, total thrust, torques, and QP iteration counts. Rotor geometry is schematic: thrust and torque are the inputs, rather than individual motor speeds.

```bash
quadrotor-course --show --playback-speed 1 --output outputs
```

Export the flight animation as a GIF, without opening windows:

```bash
quadrotor-course --gif --output outputs
```

The GIF uses 10 frames per second; `--playback-speed` changes its speed as well as interactive playback. It contains the same simulated states and synchronized plot cursors.

## Experiment

| Setting | Default |
| --- | --- |
| Mass / gravity | 1.2 kg / 9.81 m/s² |
| Principal inertias | (0.014, 0.014, 0.025) kg m² |
| Arm length | 0.23 m |
| Integration / control period | 0.02 s / 0.2 s |
| Duration / prediction horizon | 50 s / 20 control intervals |
| Thrust deviation from hover | −3 to +3 N |
| Torque bounds | −0.1 to +0.1 N m per axis |

State order is **position x/y/z [m], velocity vx/vy/vz [m/s], roll/pitch/yaw [rad], body angular velocity ωx/ωy/ωz [rad/s]**. Inputs are **total thrust [N], τx/τy/τz [N m]**. Rotation uses `Rz(yaw) Ry(pitch) Rx(roll)` from body to world. Gravity acts along negative world z; hover thrust is `mass * gravity`.

All original weights and waypoints are retained. The final state is not a stopping condition: the simulator always runs for the configured duration. References switch on a time schedule; reaching a waypoint does not trigger a switch. Changing `duration` spreads the waypoint sequence over the new duration.

The model has no ground contact, drag, motor dynamics, rotor allocation, or collision avoidance. The MPC is linearized at zero-yaw hover and is intended for flight near hover. Large attitude excursions can invalidate its prediction; ZYX Euler coordinates are singular at pitch ±90°. This is a simulation of the supplied model, not a flight controller for hardware.

## Reuse

```python
from quadrotor_course.model import ModelParameters
from quadrotor_course.simulation import SimulationConfig, simulate

config = SimulationConfig(
    duration=20.0,
    horizon=15,
    waypoints=((0.5, 0.0, 1.0), (1.0, 1.0, 1.0)),
    initial_state=(0.0,) * 12,
    model=ModelParameters(mass=1.3),
)
result = simulate(config)
positions = result.state[:, :3]
```

`SimulationConfig` also exposes the state and input weights, integration/control periods, and input deviation bounds. Both periods and the duration must be integer multiples of the integration step. The initial state and reference path are supplied as data; they are not embedded in the simulation loop.

The functions `dynamics`, `rotation_matrix`, and `hover_linearization` can be used without the experiment runner. `hover_linearization(parameters, yaw=...)` is specifically a hover Jacobian, not a general linearization at arbitrary attitudes. `rk4` and `discretize` have no dependency on the quadrotor.

`prediction_matrices(A, B, horizon)` and `BoxMPC` also work with other linear systems:

```python
import numpy as np
from quadrotor_course.mpc import BoxMPC

controller = BoxMPC(
    a=np.array([[1.0]]),
    b=np.array([[1.0]]),
    horizon=2,
    state_weights=np.array([1.0]),
    control_weights=np.array([1.0]),
    lower=np.array([-0.4]),
    upper=np.array([1.0]),
)
plan = controller.solve(np.array([1.0]))
command = plan[0]  # apply only the first input, then solve again at the next update
```

`BoxMPC` supports arbitrary state/input dimensions, diagonal quadratic weights, and box constraints on inputs. It condenses the prediction model once and reuses an OSQP solver, updating the linear term for each state error. OSQP warm-starts subsequent solves. Each controller instance holds its own solver state.

`plot_flight(result)` returns a `FlightView` with explicit axes; `animate_flight(view, result)` returns a Matplotlib animation. Keep a reference to the animation while its window is open. Plotting and playback read recorded arrays and do not rerun or alter the simulation.

## Outputs and validation

| File | Contents |
| --- | --- |
| `flight.png`, `flight.svg` | 3D path and position response |
| `diagnostics.png`, `diagnostics.svg` | State groups, all four inputs, solver iterations |
| `flight.npz` | Time, state, control, reference, control indices, solver iterations |
| `summary.json` | Tracking metrics, input extrema, full experiment configuration |
| `flight.gif` | Flight playback, when `--gif` is supplied |

States contain the initial sample and each integration boundary. Controls/references apply to the following interval; the last row repeats the previous held value for plotting. Input bounds are enforced to the QP solver's numerical tolerance. An unsuccessful solve or a nonfinite nonlinear state stops the run with the failing step/time.

```bash
python -m pytest
python -m ruff check .
```

The tests cover hover equilibrium, rotation and Jacobians, prediction rollouts, a known constrained QP solution, control timing/holding, reference scheduling, and the complete default flight.

## MATLAB correspondence

The implementation follows `zad2Boltian.zip`:

| Original | Python |
| --- | --- |
| `drone/quadrocopter_dx.m`, `quadrocopter_AB.m` | `model.py` |
| `geometry/rot*.m`, `RPY.m` | `rotation_matrix` |
| `misc/ode4step.m`, `ss_discretize.m` | `numerics.py` |
| `MPC/MPC_MN_state.m`, `block_diag.m` | `mpc.py` |
| `scr/drone_scr_MPC.m` | `simulation.py`, `visualization.py`, `cli.py` |

For `X = M e + N U`, the source QP uses `H = Nᵀ Q̄ N + R̄`, `b = Nᵀ Q̄ M e` and minimizes `0.5 Uᵀ H U + bᵀ U`. The same coefficients are passed to [OSQP](https://osqp.org/docs/interfaces/python.html). This equals half of the usual squared tracking cost, up to a constant; the minimizer is unchanged.

One scheduling fix is intentional: the MATLAB script compares `mod(t, Ts) == 0`, which can miss updates because of floating-point rounding. Python updates every integer number of integration steps instead. The waypoint formula is retained at those updates. Consequently, the intended control cadence is reproduced; matching a MATLAB run that skipped updates is not expected.
