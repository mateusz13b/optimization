# Propeller Pendulum

**Discrete LQ control · Integral action · Kalman estimation · Nonlinear simulation**

A reproducible Python implementation of assignment 1 from the optimization course. A propeller driven pendulum starts at rest and tracks an equilibrium angle using an integral LQ controller. A Kalman filter estimates the state from noisy angle measurements, while a nonlinear plant includes process noise, input saturation and a 5% actuator loss.

![Animated pendulum with synchronized state and control plots](docs/pendulum.gif)

## Run

Requires **Python 3.11 or newer**. Run these commands from this directory:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and run:

```bash
python -m pip install -e ".[dev]"
optim-course --output outputs
```

Use `python -m optim_course` as an alternative to `optim-course`. Add `--show` to see the animated pendulum beside synchronized response graphs. The blue arm follows the simulated angle; the dashed green arm marks the target. Playback loops at half speed; press **Space** to pause or resume. Use `--playback-speed 1` for real-time playback. Exported PNG/SVG files show the final position.

```bash
optim-course --seed 42 --steps 100 --sample-time 0.05 --output outputs --show
```

Export the animation as a GIF without opening a window:

```bash
optim-course --gif --output outputs
```

The default experiment uses 50 samples at 0.05 seconds per sample and seed 42. Every run writes:

| File | Contents |
| --- | --- |
| `pendulum.png` | Response figure for sharing |
| `pendulum.svg` | Vector figure for reports |
| `pendulum.npz` | Simulation arrays for further analysis |
| `summary.json` | Run settings and numerical summary |
| `pendulum.gif` | Animated playback, when `--gif` is supplied |

Generated outputs are excluded from version control. The preview above is an included example of the default experiment.

## Model and controller

The state is motor state $x_1$, pendulum angle $x_2$ in radians, and angular velocity $x_3$ in radians per second:

$$
\dot x_1 = a(u-x_1),\qquad
\dot x_2 = x_3,\qquad
\dot x_3 = -\alpha\sin x_2-\beta x_3+\lambda_1x_1+\lambda_2\operatorname{sign}(x_1)x_1^2.
$$

The controller linearizes this model around input $u_0=30$, discretizes it with a zero order hold, adds an integral error state, and solves the discrete algebraic Riccati equation. A Kalman filter observes the angle; the control command is clipped to $[0,100]$. The plant receives $0.95u$ and advances using a fixed step fourth order Runge–Kutta method.

| Setting | Default |
| --- | --- |
| Model parameters $(a,\alpha,\beta,\lambda_1,\lambda_2)$ | $(15.38,81.56,1.1,2.06,-0.0111)$ |
| State cost | $\operatorname{diag}(0.001,10,1)$ |
| Integral error cost | $0.01$ |
| Control cost | $0.001$ |
| Process noise covariance | $\operatorname{diag}(0.1,0.0001,0.001)$ |
| Measurement noise variance | $0.0001$ |

## Change the experiment

Keep model and simulation settings in Python rather than editing the command line entry point:

```python
from optim_course.pendulum import Config, ModelParameters, simulate

result = simulate(
    Config(
        steps=100,
        sample_time=0.05,
        actuator_efficiency=0.95,
        initial_state=(0.0, 0.1, 0.0),  # motor state, angle [rad], angular velocity [rad/s]
        parameters=ModelParameters(damping=1.2),
        state_weights=(0.001, 10.0, 1.0),
    ),
    seed=42,
)
```

Read arrays through `result.time`, `result.state`, `result.estimate`, and `result.control`. States include the initial sample; estimates and commands have one sample per interval.

`Config` also exposes the equilibrium input, integral and control weights, noise variances, and control limits. The target angle is computed from `equilibrium_input` using the stationary model; it is not an independent arbitrary setpoint. The initial estimate equals `initial_state`; the integral and previous command start at zero, preserving the original startup procedure.

### Reuse the controller and estimator

`design_lqi` and `kalman_step` in `control.py` accept matrices and have no dependency on the pendulum or plotting. For example, design feedback for a different discrete model:

```python
import numpy as np
from optim_course.control import design_lqi

A = np.array([[0.9]])
B = np.array([[0.2]])
C = np.array([[1.0]])
gain = design_lqi(A, B, C, np.eye(1), np.eye(1), 0.1 * np.eye(1))
# u = gain @ [state_error, integral_error]
# integral_error += reference - C @ state, without an extra sample-time factor
```

`kalman_step(estimate, covariance, control, measurement, A, B, C, Q, R)` returns the corrected estimate and covariance without modifying its inputs. Pass one-dimensional state, control and measurement arrays, and matrix covariances. It predicts before correcting; all inputs must use the same coordinates.

For pendulum experiments, `simulate(config, feedback_gain=your_gain)` accepts an externally designed `(1, 4)` feedback matrix. Without it, the simulation designs LQI from the configured weights. `equilibrium_state`, `dynamics`, and `linearize` can also be used independently of the experiment runner.

`src/optim_course/` separates the pendulum model and experiment, reusable control functions, numerical utilities, plotting, and command line interface. NumPy provides array operations, SciPy provides discretization and the Riccati solver, and Matplotlib exports the figures. `plot_result(result)` returns a `PlotView`; use `view.figure` for export and `animate_result(view, result)` for playback. Retain the returned animation while the window is open.

## MATLAB correspondence

The implementation follows the files supplied in `zad1Boltian.zip`:

| Original file | Python responsibility |
| --- | --- |
| `scr/pendulum_scr.m` | Experiment settings, LQ design, Kalman loop and plotting |
| `lab_models/pendulum_propeler_model_dx.m` | Nonlinear dynamics |
| `lab_models/pendulum_propeler_model_AB.m` | Analytic state and input Jacobians |
| `misc/ss_discretize.m` | Exact zero order hold discretization |
| `misc/ode4step.m` | Fixed step RK4 integration |

The simulation preserves the original update order and the integral error accumulation without an extra sample time factor. The estimator predicts with the unconstrained command deviation, as in the original script; the nonlinear plant receives the saturated command. A fixed seed reproduces Python runs, but NumPy and MATLAB do not produce identical random sequences. Numerical agreement should be assessed through the equations and deterministic checks, rather than matching noisy trajectories sample by sample.

The saved state trajectory includes the initial state and each state after integration. Measurements and corrected estimates belong to the start of each interval. The `time` and `estimate_time` arrays distinguish these time conventions.

## Verify

```bash
python -m pytest
python -m ruff check .
```
