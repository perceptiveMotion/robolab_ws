"""Plot selected joint positions and velocities against time using pyplot.

Install NumPy and Matplotlib in the active environment. From the repository root:
    python data/scripts/main_plot_pkl_data.py data/motions/g1_23_amp/stairs_climbing_jog_up_start_R_001__A300.pkl --joints 0 3 6 9

    python data/scripts/main_plot_pkl_data.py data/motions/g1_23_amp/move_back.pkl
    python data/scripts/main_plot_pkl_data.py data/motions/g1_23_amp/move_back.pkl --list-joints
    python data/scripts/main_plot_pkl_data.py data/motions/g1_23_amp/move_back.pkl --joints 0 3 6 9
    python data/scripts/main_plot_pkl_data.py data/motions/g1_23_amp/move_back.pkl --joints left_knee_joint right_knee_joint
    python data/scripts/main_plot_pkl_data.py data/motions/g1_23_amp/move_back.pkl --joints 3 9 --save /tmp/joints.png --no-show
    python data/scripts/main_plot_pkl_data.py /path/to/data.pkl --position-key joint_pos --velocity-key joint_vel --fps 60

The pickle must contain a dictionary. Position/velocity fields default to dof_pos
and dof_vel, each shaped (frames, joints). joint_names is optional; when absent,
select columns by zero-based index. --joints accepts space-separated names and/or
indices; omission plots every joint. --list-joints only requires position data.
For numeric joint names, exact name matches take precedence over index parsing.
Field options name top-level dictionary keys, not dotted nested paths.

Time is t[i] = i / fps seconds, starting at zero; the last sample is at
(frames - 1) / fps, not frames / fps. --fps overrides stored fps; if neither is
available, the script fails instead of guessing. The top panel shows position,
the bottom panel velocity, with the same color/style for each selected joint.
Values retain source units; velocity must be stored, not numerically derived.
--save writes a figure; --no-show uses the Agg backend for headless operation and
requires --save. Without --no-show, pyplot opens an interactive plot window.
Only load trusted PKL files: unpickling can execute arbitrary code.
"""

import argparse
from pathlib import Path
import pickle

import numpy as np

if __package__:
    from .motion_loader import _NumpyUnpickler, _array, _fps, _names
else:
    from motion_loader import _NumpyUnpickler, _array, _fps, _names


def select_joints(requested: list[str] | None, names: tuple[str, ...]) -> list[int]:
    """Resolve names or zero-based indices, preserving order without duplicates."""
    if requested is None:
        return list(range(len(names)))
    selected = []
    for token in requested:
        if token in names:
            index = names.index(token)
        else:
            try:
                index = int(token)
            except ValueError as exc:
                raise ValueError(f"Unknown joint {token!r}; use --list-joints to see available joints") from exc
            if not 0 <= index < len(names):
                raise ValueError(f"Joint index {index} is out of range [0, {len(names) - 1}]")
        if index not in selected:
            selected.append(index)
    return selected


def plot_joints(positions, velocities, fps: float, names: tuple[str, ...], selected: list[int], title: str):
    """Return a pyplot figure with shared time axis and consistent joint colors."""
    import matplotlib.pyplot as plt

    time = np.arange(positions.shape[0], dtype=np.float64) / fps
    if not np.isfinite(time).all():
        raise ValueError("Frame times overflow; check fps")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(14, 8.5))
    colors = plt.get_cmap("tab20")
    styles = ("-", "--", "-.", ":")
    for order, index in enumerate(selected):
        options = {
            "color": colors(order % 20),
            "linestyle": styles[(order // 20) % len(styles)],
            "linewidth": 1.2,
            "label": f"[{index}] {names[index]}",
        }
        axes[0].plot(time, positions[:, index], **options)
        axes[1].plot(time, velocities[:, index], **options)
    axes[0].set_ylabel("Joint position")
    axes[1].set_ylabel("Joint velocity")
    axes[1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="center right", fontsize=8)
    fig.suptitle(title)
    # Reserve the actual legend width so long names do not overlap the curves.
    fig.canvas.draw()
    legend_width = legend.get_window_extent().width / fig.bbox.width
    fig.tight_layout(rect=(0, 0, max(0.35, 0.98 - legend_width), 0.95))
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot selected joint position and velocity curves versus time from a trusted PKL file.",
        epilog="Only load trusted pickle files: unpickling can execute arbitrary code. Source units are unchanged.",
    )
    parser.add_argument("path", type=Path, help="PKL dictionary containing joint position and velocity arrays")
    parser.add_argument("--joints", nargs="+", metavar="NAME_OR_INDEX", help="Joint names or zero-based indices (default: all)")
    parser.add_argument("--list-joints", action="store_true", help="Print joint indices/names and exit without plotting")
    parser.add_argument("--position-key", default="dof_pos", help="Position field (default: dof_pos)")
    parser.add_argument("--velocity-key", default="dof_vel", help="Velocity field (default: dof_vel)")
    parser.add_argument("--names-key", default="joint_names", help="Optional joint names field (default: joint_names)")
    parser.add_argument("--fps", type=float, help="Override stored fps; required if the PKL has no fps")
    parser.add_argument("--save", type=Path, metavar="IMAGE", help="Save the figure, e.g. joints.png or joints.pdf")
    parser.add_argument("--no-show", action="store_true", help="Use headless rendering; requires --save")
    args = parser.parse_args(argv)
    if args.no_show and args.save is None:
        parser.error("--no-show requires --save")
    path = args.path.expanduser().resolve()
    print("Warning: only load trusted PKL files; pickle can execute arbitrary code.", flush=True)
    try:
        with path.open("rb") as stream:
            data = _NumpyUnpickler(stream).load()
        if not isinstance(data, dict):
            raise ValueError("PKL must contain a dictionary with position and velocity fields")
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
            raise ValueError(f"Missing velocity field {args.velocity_key!r}; choose it with --velocity-key (no differentiation fallback)")
        velocities = _array(data[args.velocity_key], args.velocity_key, 2)
        if velocities.shape != positions.shape:
            raise ValueError(f"Position and velocity shapes must match, got {positions.shape} and {velocities.shape}")
        rate = args.fps if args.fps is not None else data.get("fps")
        if rate is None:
            raise ValueError("Missing fps; provide the source frame rate with --fps")
        fps = _fps(rate)
        import matplotlib
        if args.no_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plot_joints(positions, velocities, fps, names, selected, path.name)
        try:
            end_time = (positions.shape[0] - 1) / fps
            print(f"Frames: {positions.shape[0]}, FPS: {fps:g}, time: 0 to {end_time:.6f} s")
            print("Selected joints: " + ", ".join(f"[{i}] {names[i]}" for i in selected))
            if args.save is not None:
                output = args.save.expanduser().resolve()
                output.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(output, dpi=150)
                print(f"Saved: {output}")
            if not args.no_show:
                plt.show()
        finally:
            plt.close(fig)
    except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError, AttributeError, OverflowError, RuntimeError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
