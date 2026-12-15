"""Plots and animation for the pendulum experiment."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Arc

from .pendulum import SimulationResult


@dataclass(frozen=True)
class PlotView:
    """The figure and axes shared by static export and animated playback."""

    figure: Figure
    diagram: Axes
    graphs: tuple[Axes, ...]


def _pendulum_panel(axis, result):
    """Draw a unit-length schematic; return an updater using recorded samples."""
    axis.set_aspect("equal")
    angles = np.append(result.state[:, 1], result.reference)
    axis.set_xlim(min(-0.65, np.sin(angles).min() - 0.25), max(1.4, np.sin(angles).max() + 0.25))
    axis.set_ylim(-1.5, max(0.45, (-np.cos(angles)).max() + 0.25))
    axis.set_axis_off()
    axis.set_title("Pendulum motion", fontsize=14, fontweight="bold", pad=25)
    reference = float(result.reference)
    axis.plot([0, 0], [0, -1.15], color="#cbd5e1", linestyle=":")
    axis.plot(
        [0, np.sin(reference)],
        [0, -np.cos(reference)],
        color="#059669",
        linestyle="--",
        linewidth=2,
        label="Target angle",
    )
    axis.scatter(
        np.sin(reference),
        -np.cos(reference),
        s=160,
        facecolors="none",
        edgecolors="#059669",
        linewidths=2,
    )
    axis.plot([-0.2, 0.2], [0.06, 0.06], color="#64748b", linewidth=6)
    (rod,) = axis.plot(
        [], [], color="#0369a1", linewidth=5, solid_capstyle="round", label="Actual angle"
    )
    (bob,) = axis.plot([], [], "o", color="#0369a1", markersize=17)
    axis.plot(0, 0, "o", color="#0f172a", markersize=9, zorder=5)
    arc = Arc((0, 0), 0.65, 0.65, theta1=-90, theta2=-90, color="#0369a1", linewidth=2)
    axis.add_patch(arc)
    status = axis.text(
        0.02, 0.02, "", transform=axis.transAxes, fontsize=12, linespacing=1.7, color="#334155"
    )
    axis.text(
        0.02,
        -0.09,
        "Angle measured from downward vertical · schematic",
        transform=axis.transAxes,
        fontsize=9,
        color="#64748b",
    )
    axis.legend(loc="upper right", frameon=False)

    def update(index):
        angle = float(result.state[index, 1])
        rod.set_data([0, np.sin(angle)], [0, -np.cos(angle)])
        bob.set_data([np.sin(angle)], [-np.cos(angle)])
        arc.theta1 = -90 + np.degrees(min(0, angle))
        arc.theta2 = -90 + np.degrees(max(0, angle))
        status.set_text(
            f"Time  {result.time[index]:.2f} s\n"
            f"Angle  {np.degrees(angle):.1f}°\n"
            f"Target  {np.degrees(reference):.1f}°"
        )
        return rod, bob, arc, status

    update(len(result.time) - 1)
    return update


def animate_result(view: PlotView, result: SimulationResult, speed=0.5, *, interactive=True):
    """Replay recorded motion and synchronized graph cursors; Space pauses."""
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("playback speed must be positive and finite")
    figure, diagram, graphs = view.figure, view.diagram, view.graphs
    diagram.clear()
    update_pendulum = _pendulum_panel(diagram, result)
    cursors = [axis.axvline(0, color="#0f172a", alpha=0.45, linewidth=1) for axis in graphs]
    controls = " · Space: pause / resume" if interactive else ""
    diagram.text(
        0.02,
        -0.16,
        f"Playback {speed:g}×{controls} · loops automatically",
        transform=diagram.transAxes,
        fontsize=9,
        color="#64748b",
    )

    def update(index):
        artists = update_pendulum(index)
        for cursor in cursors:
            cursor.set_xdata([result.time[index]] * 2)
        return (*artists, *cursors)

    animation = FuncAnimation(
        figure,
        update,
        frames=len(result.time),
        init_func=lambda: update(0),
        interval=1000 * (result.time[1] - result.time[0]) / speed,
        repeat=True,
        repeat_delay=1200,
        blit=False,
    )
    paused = False

    def toggle(event):
        nonlocal paused
        if event.key == " ":
            animation.resume() if paused else animation.pause()
            paused = not paused

    if interactive:
        figure.canvas.mpl_connect("key_press_event", toggle)
    return animation


def plot_result(result: SimulationResult) -> PlotView:
    """Plot actual states at sample boundaries and estimates at measurement times."""
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#334155",
        "text.color": "#0f172a",
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
        "axes.edgecolor": "#cbd5e1",
        "grid.color": "#e2e8f0",
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=(15, 9), layout="constrained")
        figure.canvas.manager.set_window_title("Propeller pendulum · motion and response")
        grid = figure.add_gridspec(4, 2, width_ratios=(1, 1.8))
        diagram = figure.add_subplot(grid[:, 0])
        axes = [figure.add_subplot(grid[0, 1])]
        axes.extend(figure.add_subplot(grid[row, 1], sharex=axes[0]) for row in range(1, 4))
        for axis in axes[:-1]:
            axis.tick_params(labelbottom=False)
        _pendulum_panel(diagram, result)
        figure.set_facecolor("#f8fafc")
        figure.suptitle(
            "PROPELLER PENDULUM\nIntegral LQ control · Kalman state estimation",
            fontsize=18,
            fontweight="bold",
            ha="left",
            x=0.075,
        )
        labels = ["Motor state", "Pendulum angle [rad]", "Angular velocity [rad/s]"]
        for i, axis in enumerate(axes[:3]):
            axis.plot(
                result.time,
                result.state[:, i],
                color="#0369a1",
                linewidth=2,
                label="Nonlinear plant",
            )
            axis.plot(
                result.estimate_time,
                result.estimate[:, i],
                color="#f97316",
                linewidth=1.3,
                linestyle="--",
                label="Kalman estimate",
            )
            axis.set_ylabel(labels[i])
        axes[1].axhline(
            result.reference, color="#059669", linestyle=":", linewidth=2, label="Reference"
        )
        axes[3].stairs(
            result.control, result.time, color="#7c3aed", linewidth=1.8, fill=True, alpha=0.18
        )
        axes[3].stairs(result.control, result.time, color="#7c3aed", linewidth=1.8)
        axes[3].set_ylabel("Control input")
        lower, upper = result.control_limits
        margin = 0.03 * (upper - lower)
        axes[3].set_ylim(lower - margin, upper + margin)
        axes[3].set_xlabel("Time [s]")
        for axis in axes:
            axis.set_facecolor("white")
            axis.grid(True, linewidth=0.7)
            axis.set_axisbelow(True)
            axis.margins(x=0)
        axes[0].legend(loc="lower right", frameon=False, ncol=2)
        axes[1].legend(handles=[axes[1].lines[-1]], loc="lower right", frameon=False)
        return PlotView(figure, diagram, tuple(axes))
