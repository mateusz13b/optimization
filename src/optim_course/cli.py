"""Run the experiment and export figures, data, and a concise numerical summary."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .pendulum import Config, simulate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--sample-time", type=float, default=0.05)
    parser.add_argument(
        "--show", action="store_true", help="Open animated motion beside the graphs"
    )
    parser.add_argument("--gif", action="store_true", help="Export playback to pendulum.gif")
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=0.5,
        help="Animation speed relative to simulation time (default: 0.5)",
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.playback_speed) or args.playback_speed <= 0:
        parser.error("playback speed must be positive and finite")
    if not args.show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .visualization import animate_result, plot_result

    try:
        result = simulate(Config(steps=args.steps, sample_time=args.sample_time), args.seed)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    view = plot_result(result)
    figure = view.figure
    figure.savefig(args.output / "pendulum.png", dpi=180)
    figure.savefig(args.output / "pendulum.svg")
    np.savez_compressed(args.output / "pendulum.npz", **asdict(result))
    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "sample_time_s": args.sample_time,
        "reference_angle_rad": float(result.reference),
        "final_angle_rad": float(result.state[-1, 1]),
        "final_angle_error_rad": float(result.reference - result.state[-1, 1]),
        "min_control": float(result.control.min()),
        "max_control": float(result.control.max()),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {args.output.resolve()}")
    if args.show or args.gif:
        # Keep a reference while the GUI event loop owns playback.
        animation = animate_result(view, result, speed=args.playback_speed, interactive=args.show)
        if args.gif:
            from matplotlib.animation import PillowWriter

            fps = args.playback_speed / args.sample_time
            animation.save(args.output / "pendulum.gif", writer=PillowWriter(fps=fps), dpi=90)
        if args.show:
            plt.show()
        del animation
    plt.close(figure)
