"""Simulate the waypoint flight, export results, and optionally open 3D playback."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .simulation import SimulationConfig, simulate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--duration", type=float, default=50.0, help="Flight duration [s]")
    parser.add_argument("--step", type=float, default=0.02, help="Plant integration step [s]")
    parser.add_argument("--control-period", type=float, default=0.2, help="MPC update period [s]")
    parser.add_argument(
        "--horizon", type=int, default=20, help="Prediction horizon in control steps"
    )
    parser.add_argument("--show", action="store_true", help="Open flight animation and diagnostics")
    parser.add_argument("--gif", action="store_true", help="Export flight playback to flight.gif")
    parser.add_argument(
        "--playback-speed", type=float, default=2.0, help="Playback time multiplier"
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.playback_speed) or args.playback_speed <= 0:
        parser.error("playback speed must be positive and finite")
    if not args.show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .visualization import animate_flight, plot_diagnostics, plot_flight

    try:
        config = SimulationConfig(
            step=args.step,
            control_period=args.control_period,
            duration=args.duration,
            horizon=args.horizon,
        )
        result = simulate(config)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    view = plot_flight(result)
    diagnostics = plot_diagnostics(result)
    for name, figure in (("flight", view.figure), ("diagnostics", diagnostics)):
        figure.savefig(args.output / f"{name}.png", dpi=150)
        figure.savefig(args.output / f"{name}.svg")
    np.savez_compressed(
        args.output / "flight.npz",
        time=result.time,
        state=result.state,
        control=result.control,
        reference=result.reference,
        control_indices=result.control_indices,
        solver_iterations=result.solver_iterations,
    )
    error = np.linalg.norm(result.state[:, :3] - result.reference[:, :3], axis=1)
    summary = {
        "final_position_m": result.state[-1, :3].tolist(),
        "final_target_m": result.reference[-1, :3].tolist(),
        "final_position_error_m": float(error[-1]),
        "rms_position_error_m": float(np.sqrt(np.mean(error**2))),
        "control_updates": len(result.control_indices),
        "max_solver_iterations": int(result.solver_iterations.max()),
        "min_control": result.control.min(axis=0).tolist(),
        "max_control": result.control.max(axis=0).tolist(),
    }
    (args.output / "summary.json").write_text(
        json.dumps({**summary, "config": asdict(config)}, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {args.output.resolve()}")
    if args.gif:
        from matplotlib.animation import PillowWriter

        export_view = plot_flight(result) if args.show else view
        export_animation = animate_flight(
            export_view, result, speed=args.playback_speed, fps=10, interactive=False
        )
        export_animation.save(args.output / "flight.gif", writer=PillowWriter(fps=10), dpi=75)
        if args.show:
            plt.close(export_view.figure)
        del export_animation
    if args.show:
        animation = animate_flight(view, result, speed=args.playback_speed)
        plt.figure(view.figure.number)
        plt.show()
        del animation
    plt.close(view.figure)
    plt.close(diagnostics)
