"""Low-pass joint velocities, integrate positions, and plot before/after curves.

Dependencies: NumPy, SciPy, Matplotlib >= 3.7. From the repository root:

    python data/scripts/main_filter_pkl.py data/motions/g1_23_amp/stairs_climbing_jog_up_start_R_001__A300.pkl --joints 0 3 6 9

    python data/scripts/main_filter_pkl.py data/motions/g1_23_amp/move_back.pkl --list-joints
    python data/scripts/main_filter_pkl.py data/motions/g1_23_amp/move_back.pkl --joints 3 9
    python data/scripts/main_filter_pkl.py data/motions/g1_23_amp/move_back.pkl --joints left_knee_joint right_knee_joint --cutoff 5 --order 4
    python data/scripts/main_filter_pkl.py data/motions/g1_23_amp/move_back.pkl --joints 0 3 6 9 --save /tmp/filtered_joints.png --no-show
    python data/scripts/main_filter_pkl.py data/motions/g1_23_amp/move_back.pkl --joints 0 3 6 9 --time-limits 0 6 --position-limits -0.6 1.4 --velocity-limits -6 7 --save /tmp/paper.pdf --no-show
    python data/scripts/main_filter_pkl.py /path/to/data.pkl --position-key joint_pos --velocity-key joint_vel --fps 60 --cutoff 4

Input fields match main_plot_pkl_data.py: dof_pos/dof_vel have shape
(frames, joints), joint_names is optional, fps is required unless overridden.
--joints accepts names or zero-based indices; omission processes all joints.
--list-joints needs only position data and exits without filtering or plotting.

Filtering is offline zero-phase Butterworth low-pass filtering, using SOS and
forward/backward passes along time. --order is the single-pass order; the two
passes square its magnitude response. Default cutoff: 6 Hz, order: 4. Cutoff must
be strictly between 0 and fps/2. Clips too short for the default reflection
padding are rejected, not silently switched to another filter. The default fourth
order requires at least 16 frames.

Time is t[i] = i / fps seconds. With dt = 1/fps, position is reconstructed as:
    q_filtered[0] = q_original[0]
    q_filtered[i] = q_filtered[i-1] + dt*(v_filtered[i-1]+v_filtered[i])/2
The original position is NOT directly low-pass filtered. Source units are kept;
position and velocity units must be consistent. Integration can accumulate drift
if source velocity is biased or inconsistent with source position. No detrending,
endpoint alignment, angle wrapping, or loop-closure correction is applied.

Figure 1 retains the stacked position/velocity comparisons. Figure 2 separately
compares original/reconstructed positions; Figure 3 compares original/filtered
velocities. Dashed means original; solid means processed. Joint colors agree
across all three figures. Figures 2/3 use serif type, inward major/minor ticks on
four sides, padded data-driven axis ranges, and separate method/joint legends.
--time-limits, --position-limits, --velocity-limits override their axis ranges.
Unit labels default to rad and rad/s for revolute joints; --position-unit and
--velocity-unit only change labels, never convert data. Set them to the actual
source units when plotting other kinds of joints or differently scaled data.

--save /path/name.png writes name.png (Figure 1), name_position.png (Figure 2),
and name_velocity.png (Figure 3), at 600 dpi by default (--dpi overrides).
Use --save /path/name.pdf for three vector PDFs with embedded TrueType fonts.
Titles omit filenames/filter settings in Figures 2/3; include those experimental
details in the paper caption. --save writes figures only; source PKL is unchanged.
--no-show requires --save and uses Agg. Otherwise pyplot opens all three windows.
Only load trusted PKL files: unpickling can execute arbitrary code.
"""

import argparse
from pathlib import Path
import pickle

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, sosfiltfilt

if __package__:
    from .main_plot_pkl_data import select_joints
    from .motion_loader import _NumpyUnpickler, _array, _fps, _names
else:
    from main_plot_pkl_data import select_joints
    from motion_loader import _NumpyUnpickler, _array, _fps, _names


def filter_and_integrate(positions, velocities, fps: float, cutoff: float, order: int = 4):
    """Return reconstructed positions and filtered velocities without mutating input."""
    positions = _array(positions, "positions", 2)
    velocities = _array(velocities, "velocities", 2)
    if positions.shape != velocities.shape:
        raise ValueError(f"Position and velocity shapes must match, got {positions.shape} and {velocities.shape}")
    fps = _fps(fps)
    if not np.isfinite(cutoff) or not 0 < cutoff < fps / 2:
        raise ValueError(f"cutoff must be finite and satisfy 0 < cutoff < fps/2 ({fps / 2:g} Hz)")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order <= 0:
        raise ValueError("order must be a positive integer")
    sos = butter(order, cutoff, btype="lowpass", fs=fps, output="sos")
    # Match scipy.signal.sosfiltfilt's default pad length, including odd orders.
    padlen = 3 * (2 * len(sos) + 1 - min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0)))
    if velocities.shape[0] <= padlen:
        raise ValueError(f"Clip too short for order {order}: need at least {padlen + 1} frames, got {velocities.shape[0]}")
    filtered_velocity = sosfiltfilt(sos, np.asarray(velocities, dtype=np.float64), axis=0, padlen=padlen)
    filtered_position = cumulative_trapezoid(filtered_velocity, dx=1.0 / fps, axis=0, initial=0.0)
    filtered_position += np.asarray(positions[0], dtype=np.float64)
    if not np.isfinite(filtered_velocity).all() or not np.isfinite(filtered_position).all():
        raise ValueError("Filtering/integration produced non-finite values; check data and filter parameters")
    return filtered_position, filtered_velocity


def _joint_colors(count):
    import matplotlib.pyplot as plt

    palette = plt.get_cmap("tab10" if count <= 10 else "turbo")
    return [palette(i) if count <= 10 else palette(i / (count - 1)) for i in range(count)]


def plot_comparison(positions, velocities, filtered_position, filtered_velocity, fps, names, selected, title):
    """Draw original/processed arrays, whose columns follow the selected order."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    time = np.arange(positions.shape[0], dtype=np.float64) / fps
    if not np.isfinite(time).all():
        raise ValueError("Frame times overflow; check fps")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(14, 8.5))
    colors = _joint_colors(len(selected))
    handles = []
    for column, index in enumerate(selected):
        color = colors[column]
        for axis, original, processed in (
            (axes[0], positions, filtered_position),
            (axes[1], velocities, filtered_velocity),
        ):
            axis.plot(time, original[:, column], color=color, linestyle="--", linewidth=1.0, alpha=0.45)
            line, = axis.plot(time, processed[:, column], color=color, linewidth=1.5, label=f"[{index}] {names[index]}")
            if axis is axes[0]:
                handles.append(line)
    axes[0].set_title("Position: original vs. integrated filtered velocity", fontsize=10)
    axes[1].set_title("Velocity: original vs. low-pass filtered", fontsize=10)
    axes[0].set_ylabel("Joint position")
    axes[1].set_ylabel("Joint velocity")
    axes[1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    axes[0].legend(handles=[
        Line2D([], [], color="0.4", linestyle="--", alpha=0.45, label="Original"),
        Line2D([], [], color="0.4", linewidth=1.5, label="Processed"),
    ], loc="upper left", fontsize=8)
    legend = fig.legend(handles=handles, loc="center right", fontsize=8)
    fig.suptitle(title)
    fig.canvas.draw()
    legend_width = legend.get_window_extent().width / fig.bbox.width
    fig.tight_layout(rect=(0, 0, max(0.35, 0.98 - legend_width), 0.95))
    return fig


def plot_publication_figures(
    positions, velocities, filtered_position, filtered_velocity, fps, names, selected,
    *, position_unit="rad", velocity_unit="rad/s",
    time_limits=None, position_limits=None, velocity_limits=None,
):
    """Return separate position/velocity comparisons with publication typography."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    time = np.arange(positions.shape[0], dtype=np.float64) / fps
    if not np.isfinite(time).all():
        raise ValueError("Frame times overflow; check fps")
    colors = _joint_colors(len(selected))
    style = {
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white",
        "text.usetex": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    figures = []
    with mpl.rc_context(style):
        for number, original, processed, quantity, unit, limits, method in (
            (2, positions, filtered_position, "position", position_unit, position_limits, "Reconstructed"),
            (3, velocities, filtered_velocity, "velocity", velocity_unit, velocity_limits, "Filtered"),
        ):
            fig, axis = plt.subplots(
                figsize=(8.0, max(4.5, 0.20 * len(selected) + 0.8)), layout="constrained",
            )
            fig.canvas.manager.set_window_title(f"Figure {number}: Joint {quantity}")
            joint_handles = []
            for column, index in enumerate(selected):
                color = colors[column]
                axis.plot(time, original[:, column], color=color, linestyle="--", linewidth=1.0, alpha=0.65)
                axis.plot(time, processed[:, column], color=color, linestyle="-", linewidth=1.5)
                label = names[index].removesuffix("_joint").replace("_", " ").capitalize()
                joint_handles.append(Line2D([], [], color=color, linewidth=1.5, label=label))
            axis.set_title(f"Joint {quantity} trajectories", pad=10)
            axis.set_xlabel("Time (s)")
            axis.set_ylabel(f"Joint {quantity} ({unit})" if unit else f"Joint {quantity}")
            axis.set_xlim(time_limits if time_limits is not None else (time[0], time[-1]))
            if limits is None:
                low = float(min(original.min(), processed.min()))
                high = float(max(original.max(), processed.max()))
                padding = (high - low) * 0.06 if high > low else max(abs(low) * 0.06, 0.01)
                limits = (low - padding, high + padding)
            axis.set_ylim(limits)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
            axis.xaxis.set_minor_locator(AutoMinorLocator(2))
            axis.yaxis.set_minor_locator(AutoMinorLocator(2))
            axis.tick_params(which="both", direction="in", top=True, right=True)
            axis.tick_params(which="major", length=4, width=0.8)
            axis.tick_params(which="minor", length=2, width=0.6)
            axis.ticklabel_format(axis="both", style="plain", useOffset=False)
            axis.grid(which="major", color="0.85", linestyle=":", linewidth=0.6)
            axis.set_axisbelow(True)
            axis.legend(handles=[
                Line2D([], [], color="0.25", linestyle="--", linewidth=1.0, alpha=0.65, label="Original"),
                Line2D([], [], color="0.25", linestyle="-", linewidth=1.5, label=method),
            ], loc="best", frameon=True, edgecolor="0.8", framealpha=0.95)
            fig.legend(handles=joint_handles, title="Joints", title_fontsize=10,
                       loc="outside right center", frameon=False, handlelength=2.2)
            figures.append(fig)
    return tuple(figures)


def _axis_limits(values, label):
    if values is not None and (not np.isfinite(values).all() or values[0] >= values[1]):
        raise ValueError(f"{label} limits must be finite and satisfy MIN < MAX")
    return values


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Low-pass joint velocities, integrate from source initial positions, and compare before/after curves.",
        epilog="Offline zero-phase filtering; no drift correction. Only load trusted PKL files: pickle can execute code.",
    )
    parser.add_argument("path", type=Path, help="Trusted PKL dictionary with joint position and velocity arrays")
    parser.add_argument("--joints", nargs="+", metavar="NAME_OR_INDEX", help="Joint names or zero-based indices (default: all)")
    parser.add_argument("--list-joints", action="store_true", help="List available joints and exit")
    parser.add_argument("--cutoff", type=float, default=6.0, help="Single-pass low-pass cutoff in Hz, strictly below fps/2 (default: 6)")
    parser.add_argument("--order", type=_positive_int, default=4, help="Single-pass Butterworth order (default: 4)")
    parser.add_argument("--position-key", default="dof_pos", help="Position field (default: dof_pos)")
    parser.add_argument("--velocity-key", default="dof_vel", help="Velocity field (default: dof_vel)")
    parser.add_argument("--names-key", default="joint_names", help="Optional joint names field (default: joint_names)")
    parser.add_argument("--fps", type=float, help="Override stored fps; required if it is missing")
    parser.add_argument("--save", type=Path, metavar="IMAGE", help="Save Figure 1 plus _position and _velocity images; use .pdf for vector output")
    parser.add_argument("--no-show", action="store_true", help="Headless rendering; requires --save")
    parser.add_argument("--dpi", type=_positive_int, default=600, help="Raster export resolution (default: 600)")
    parser.add_argument("--position-unit", default="rad", help="Position unit label, without conversion (default: rad)")
    parser.add_argument("--velocity-unit", default="rad/s", help="Velocity unit label, without conversion (default: rad/s)")
    parser.add_argument("--time-limits", nargs=2, type=float, metavar=("MIN", "MAX"), help="Figure 2/3 time-axis limits in seconds")
    parser.add_argument("--position-limits", nargs=2, type=float, metavar=("MIN", "MAX"), help="Figure 2 position-axis limits")
    parser.add_argument("--velocity-limits", nargs=2, type=float, metavar=("MIN", "MAX"), help="Figure 3 velocity-axis limits")
    args = parser.parse_args(argv)
    if args.no_show and args.save is None:
        parser.error("--no-show requires --save")
    path = args.path.expanduser().resolve()
    print("Warning: only load trusted PKL files; pickle can execute arbitrary code.", flush=True)
    try:
        time_limits = _axis_limits(args.time_limits, "Time")
        position_limits = _axis_limits(args.position_limits, "Position")
        velocity_limits = _axis_limits(args.velocity_limits, "Velocity")
        with path.open("rb") as stream:
            data = _NumpyUnpickler(stream).load()
        if not isinstance(data, dict):
            raise ValueError("PKL must contain a dictionary with joint position and velocity fields")
        if args.position_key not in data:
            raise ValueError(f"Missing position field {args.position_key!r}; choose it with --position-key")
        positions = _array(data[args.position_key], args.position_key, 2)
        names = _names(data.get(args.names_key), positions.shape[1], args.names_key)
        if names is None:
            names = tuple(f"joint_{i}" for i in range(positions.shape[1]))
        if args.list_joints:
            print(f"{path}: {positions.shape[0]} frames, {len(names)} joints")
            for index, name in enumerate(names):
                print(f"{index:3d}  {name}")
            return 0
        selected = select_joints(args.joints, names)
        if args.velocity_key not in data:
            raise ValueError(f"Missing velocity field {args.velocity_key!r}; choose it with --velocity-key")
        velocities = _array(data[args.velocity_key], args.velocity_key, 2)
        if positions.shape != velocities.shape:
            raise ValueError(f"Position and velocity shapes must match, got {positions.shape} and {velocities.shape}")
        rate = args.fps if args.fps is not None else data.get("fps")
        if rate is None:
            raise ValueError("Missing fps; provide the source frame rate with --fps")
        fps = _fps(rate)
        positions, velocities = positions[:, selected], velocities[:, selected]
        filtered_position, filtered_velocity = filter_and_integrate(positions, velocities, fps, args.cutoff, args.order)
        import matplotlib
        if args.no_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figures = []
        try:
            figures.append(plot_comparison(
                positions, velocities, filtered_position, filtered_velocity, fps, names, selected,
                f"{path.name} | zero-phase Butterworth: {args.cutoff:g} Hz, order {args.order}",
            ))
            figures[0].canvas.manager.set_window_title("Figure 1: Filtering comparison")
            figures.extend(plot_publication_figures(
                positions, velocities, filtered_position, filtered_velocity, fps, names, selected,
                position_unit=args.position_unit, velocity_unit=args.velocity_unit,
                time_limits=time_limits, position_limits=position_limits, velocity_limits=velocity_limits,
            ))
            print(f"Frames: {positions.shape[0]}, FPS: {fps:g}, time: 0 to {(positions.shape[0] - 1) / fps:.6f} s")
            print("Selected joints: " + ", ".join(f"[{i}] {names[i]}" for i in selected))
            print(f"Filter: zero-phase Butterworth, cutoff={args.cutoff:g} Hz, single-pass order={args.order}")
            print("Integration: trapezoidal, anchored at original first-frame position; no drift correction")
            if args.save is not None:
                output = args.save.expanduser().resolve()
                if not output.suffix:
                    output = output.with_suffix(".png")
                output.parent.mkdir(parents=True, exist_ok=True)
                paths = [output] + [
                    output.with_name(f"{output.stem}_{quantity}{output.suffix}")
                    for quantity in ("position", "velocity")
                ]
                import matplotlib as mpl
                with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
                    for number, (figure, destination) in enumerate(zip(figures, paths), start=1):
                        figure.savefig(destination, dpi=args.dpi, bbox_inches="tight", pad_inches=0.06, facecolor="white")
                        print(f"Saved Figure {number}: {destination}")
            if not args.no_show:
                plt.show()
        finally:
            for figure in figures:
                plt.close(figure)
    except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError, AttributeError, OverflowError, RuntimeError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
