"""Trajectory plots and 3D playback of recorded quadrotor states."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.widgets import Button

from .model import rotation_matrix
from .simulation import SimulationResult

COLORS = ("#0369a1", "#e87928", "#059669")
STYLE = {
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
    "figure.facecolor": "#f8fafc",
}


@dataclass(frozen=True)
class FlightView:
    """Explicit axes used by trajectory export and playback."""

    figure: Figure
    space: Axes
    traces: tuple[Axes, ...]


def _scene(axis, result):
    positions = result.state[:, :3]
    waypoints = np.asarray(result.config.waypoints)
    axis.set_title("Flight path", loc="left", fontsize=13, fontweight="bold", pad=15)
    axis.plot(*positions.T, color="#cbd5e1", linewidth=1.5, label="Full trajectory")
    axis.plot(*waypoints.T, "--", color="#94a3b8", linewidth=1, alpha=0.6)
    axis.scatter(
        *waypoints.T,
        s=35,
        facecolors="white",
        edgecolors="#059669",
        depthshade=False,
        label="Waypoints",
    )
    extent = np.vstack((positions, waypoints, np.zeros(3)))
    low, high = extent.min(axis=0) - 0.6, extent.max(axis=0) + 0.6
    axis.set(
        xlim=(low[0], high[0]),
        ylim=(low[1], high[1]),
        zlim=(low[2], high[2]),
        xlabel="x [m]",
        ylabel="y [m]",
        zlabel="z [m]",
    )
    axis.set_box_aspect(high - low)
    axis.view_init(elev=25, azim=-55)
    ground_x, ground_y = np.meshgrid([low[0], high[0]], [low[1], high[1]])
    axis.plot_surface(
        ground_x, ground_y, np.zeros_like(ground_x), color="#cbd5e1", alpha=0.16, shade=False
    )
    (trail,) = axis.plot([], [], [], color=COLORS[0], linewidth=2.2)
    (target,) = axis.plot([], [], [], "*", color="#e87928", markersize=13, label="Active target")
    length = result.config.model.arm_length
    motors = np.array([[length, 0, 0], [0, length, 0], [-length, 0, 0], [0, -length, 0]])
    arms = [axis.plot([], [], [], color="#334155", linewidth=3)[0] for _ in motors]
    rotors = [
        axis.plot([], [], [], color="#e87928" if i == 0 else "#0891b2", linewidth=2)[0]
        for i in range(4)
    ]
    body_axes = [axis.plot([], [], [], color=color, linewidth=1.8)[0] for color in COLORS]
    phase = np.linspace(0, 2 * np.pi, 33)
    rotor_circle = (
        0.32 * length * np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
    )
    status = axis.text2D(
        0.02, 0.02, "", transform=axis.transAxes, fontsize=10, color="#334155", linespacing=1.5
    )
    axis.legend(loc="upper left", bbox_to_anchor=(0, 0.98), frameon=False, fontsize=9)

    def update(index):
        state = result.state[index]
        position = state[:3]
        rotation = rotation_matrix(state[6:9])
        trail.set_data_3d(*positions[: index + 1].T)
        target.set_data_3d(*result.reference[index, :3, None])
        for i, motor in enumerate(motors):
            endpoint = position + rotation @ motor
            arms[i].set_data_3d(*np.vstack((position, endpoint)).T)
            rotors[i].set_data_3d(*(position + (rotor_circle + motor) @ rotation.T).T)
        for i, line in enumerate(body_axes):
            line.set_data_3d(*np.vstack((position, position + rotation[:, i] * length * 1.6)).T)
        error = np.linalg.norm(position - result.reference[index, :3])
        status.set_text(
            f"Time  {result.time[index]:5.2f} s     Position error  {error:.3f} m\n"
            "Rigid-body pose · schematic rotors · body axes x / y / z"
        )
        return trail, target, *arms, *rotors, *body_axes, status

    update(len(result.time) - 1)
    return update


def plot_flight(result: SimulationResult) -> FlightView:
    """Show the complete route and the position response in one figure."""
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=(16, 9), layout="constrained")
        figure.canvas.manager.set_window_title("Quadrotor MPC · flight playback")
        figure.suptitle(
            "Quadrotor · constrained MPC", fontsize=19, fontweight="bold", x=0.04, ha="left"
        )
        grid = figure.add_gridspec(4, 2, width_ratios=(1.15, 1), wspace=0.12)
        space = figure.add_subplot(grid[:, 0], projection="3d")
        _scene(space, result)
        axes = [figure.add_subplot(grid[0, 1])]
        axes.extend(figure.add_subplot(grid[i, 1], sharex=axes[0]) for i in range(1, 4))
        for i, axis in enumerate(axes[:3]):
            axis.plot(
                result.time, result.state[:, i], color=COLORS[i], linewidth=1.8, label="Actual"
            )
            axis.step(
                result.time,
                result.reference[:, i],
                where="post",
                color="#64748b",
                linewidth=1.1,
                linestyle="--",
                label="Target",
            )
            axis.set_ylabel(f"{'xyz'[i]} [m]")
        error = np.linalg.norm(result.state[:, :3] - result.reference[:, :3], axis=1)
        axes[3].plot(result.time, error, color="#7c3aed", linewidth=1.5)
        axes[3].fill_between(result.time, 0, error, color="#7c3aed", alpha=0.08)
        axes[3].set(ylabel="Position error [m]", xlabel="Time [s]")
        axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False)
        for axis in axes:
            axis.grid(True, linewidth=0.7)
            axis.set_axisbelow(True)
            axis.margins(x=0)
        for axis in axes[:-1]:
            axis.tick_params(labelbottom=False)
        return FlightView(figure, space, tuple(axes))


def plot_diagnostics(result: SimulationResult) -> Figure:
    """Plot the remaining state groups, all four inputs, and solver workload."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(3, 2, figsize=(14, 9), layout="constrained")
        figure.canvas.manager.set_window_title("Quadrotor MPC · state and control diagnostics")
        figure.suptitle(
            "States, control inputs and MPC solves",
            fontsize=18,
            fontweight="bold",
            x=0.04,
            ha="left",
        )
        groups = [
            (axes[0, 0], result.state[:, 3:6], ("vx", "vy", "vz"), "Velocity [m/s]"),
            (
                axes[0, 1],
                np.degrees(result.state[:, 6:9]),
                ("roll", "pitch", "yaw"),
                "Euler angles [deg]",
            ),
            (axes[1, 0], result.state[:, 9:12], ("ωx", "ωy", "ωz"), "Body rates [rad/s]"),
            (axes[2, 0], result.control[:, 1:4], ("τx", "τy", "τz"), "Torques [N m]"),
        ]
        for axis, values, names, title in groups:
            for i, name in enumerate(names):
                axis.plot(result.time, values[:, i], color=COLORS[i], linewidth=1.3, label=name)
            axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
            axis.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
        thrust = axes[1, 1]
        thrust.plot(result.time, result.control[:, 0], color=COLORS[0], linewidth=1.4)
        hover = result.config.model.mass * result.config.model.gravity
        thrust.axhline(hover, color="#64748b", linestyle="--", linewidth=1, label="Hover")
        thrust.set_title("Total thrust [N]", loc="left", fontsize=11, fontweight="bold")
        thrust.legend(frameon=False)
        for i in range(3):
            axes[2, 0].axhline(
                result.config.lower_deviation[i + 1],
                color=COLORS[i],
                linestyle=":",
                linewidth=0.8,
                alpha=0.45,
            )
            axes[2, 0].axhline(
                result.config.upper_deviation[i + 1],
                color=COLORS[i],
                linestyle=":",
                linewidth=0.8,
                alpha=0.45,
            )
        for bound in (result.config.lower_deviation[0], result.config.upper_deviation[0]):
            thrust.axhline(hover + bound, color="#e87928", linestyle=":", linewidth=1)
        workload = axes[2, 1]
        workload.step(
            result.time[result.control_indices],
            result.solver_iterations,
            where="post",
            color="#7c3aed",
            linewidth=1.1,
        )
        workload.set_title(
            "QP iterations per control update", loc="left", fontsize=11, fontweight="bold"
        )
        for axis in axes.flat:
            axis.grid(True, linewidth=0.7)
            axis.set_axisbelow(True)
            axis.margins(x=0)
            axis.set_xlabel("Time [s]")
        return figure


def animate_flight(
    view: FlightView, result: SimulationResult, *, speed=2.0, fps=30, interactive=True
) -> FuncAnimation:
    """Replay recorded states with synchronized cursors; no simulation runs in the GUI."""
    if not np.isfinite(speed) or speed <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("speed and fps must be positive and finite")
    view.space.clear()
    update_pose = _scene(view.space, result)
    cursors = [axis.axvline(0, color="#0f172a", alpha=0.4, linewidth=1) for axis in view.traces]
    frame_count = max(2, int(np.ceil(result.time[-1] / speed * fps)) + 1)
    indices = np.rint(np.linspace(0, len(result.time) - 1, frame_count)).astype(int)

    def update(index):
        artists = update_pose(index)
        for cursor in cursors:
            cursor.set_xdata([result.time[index]] * 2)
        return (*artists, *cursors)

    animation = FuncAnimation(
        view.figure,
        update,
        frames=indices,
        init_func=lambda: update(0),
        interval=1000 / fps,
        repeat=True,
        repeat_delay=1200,
        blit=False,
    )
    if interactive:
        view.figure.get_layout_engine().set(rect=(0, 0.065, 1, 0.935))
        pause_axis = view.figure.add_axes((0.07, 0.015, 0.08, 0.035))
        replay_axis = view.figure.add_axes((0.16, 0.015, 0.08, 0.035))
        pause = Button(pause_axis, "Pause", color="#e2e8f0", hovercolor="#cbd5e1")
        replay = Button(replay_axis, "Restart", color="#e2e8f0", hovercolor="#cbd5e1")
        view.figure.text(
            0.27,
            0.025,
            f"Playback {speed:g}× · Space: pause / resume · loops automatically",
            color="#64748b",
            fontsize=10,
        )
        paused = False

        def toggle(event=None):
            nonlocal paused
            if paused:
                animation.resume()
            else:
                animation.pause()
            paused = not paused
            pause.label.set_text("Play" if paused else "Pause")
            view.figure.canvas.draw_idle()

        def restart(event):
            nonlocal paused
            animation.frame_seq = animation.new_frame_seq()
            update(0)
            animation.resume()
            paused = False
            pause.label.set_text("Pause")
            view.figure.canvas.draw_idle()

        def keypress(event):
            if event.key == " ":
                toggle()

        pause.on_clicked(toggle)
        replay.on_clicked(restart)
        view.figure.canvas.mpl_connect("key_press_event", keypress)
        # Matplotlib widgets need live references while their callbacks are in use.
        animation.playback_buttons = (pause, replay)
    return animation
