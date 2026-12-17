"""Kinematic playback of trusted motion datasets on a MuJoCo robot model.

From the repository root, in ``conda activate mjlab``:

    python data/scripts/play_motion_dataset.py
    python data/scripts/play_motion_dataset.py --motion_id 3 --speed 0.5
    python data/scripts/play_motion_dataset.py --motion_data_dir data/motions/g1_23_amp --play_all
    python data/scripts/play_motion_dataset.py --headless --max_frames 240
    python data/scripts/play_motion_dataset.py --headless --max_frames 240 --screenshot /tmp/g1.png
    python data/scripts/play_motion_dataset.py --xml /path/to/robot.xml --motion_data_dir /path/to/motions

    python data/scripts/play_motion_dataset.py --xml /home/haitao/dev_visionMotion/robolab_ws/data/robots/unitree_g1_23dof/scene_g1_23dof.xml
     --motion_data_dir /home/haitao/dev_visionMotion/robolab_ws/data/motions/g1_23_amp/move_back.pkl

    python data/scripts/play_motion_dataset.py --xml /home/haitao/dev_visionMotion/robolab_ws/data/robots/unitree_g1_23dof/scene_g1_23dof.xml --motion_data_dir /home/haitao/dev_visionMotion/robolab_ws/data/motions/g1_23_amp/move_back.pkl
    

Defaults use data/robots/unitree_g1_23dof/scene_g1_23dof.xml and data/motions/g1_23_amp,
independently of the working directory. Explicit relative paths use the caller's
working directory. Space pauses/resumes; brackets select the previous/next clip;
closing the window exits. A graphical desktop is required unless --headless is used.

Without --play_all the selected clip repeats. With --play_all, clips play once in
relative-path filename order and the player exits after the entire list. --motion_id
selects the starting clip; the list wraps once so every clip is played. Bracket keys
restart this pass from the manually selected clip. --max_frames can end playback early.

Missing skybox, floor, and lighting are supplied in memory: a blue gradient sky and
blue-gray checkerboard ground. Authored skyboxes, planes/heightfields, and lights are
preserved. The added floor is visual-only; source XML and robot poses are not rewritten.

AMP pickle, BM NPZ, and direct pose CSV are supported. Named joints are reordered
to the XML. Legacy unnamed AMP/CSV uses XML order; legacy BM uses body breadth-first
order. Override --joint_order when the source exporter uses a different convention.
Quaternion metadata is honored per clip and converted to MuJoCo wxyz. CSV defaults
to xyz + xyzw + XML-order joints and requires --fps from the source export: it does
not contain frame-rate metadata. Directory scans prefer a paired PKL/NPZ over CSV.

GUI playback follows source time, skipping late render frames within a clip but never
skipping an entire file in --play_all mode. Headless playback applies every requested
frame without sleeping and defaults to one selected clip, or the entire list with
--play_all. This is dataset pose playback via mj_forward, not physics stepping or
policy inference. Dependencies are NumPy and MuJoCo; screenshots additionally use
Pillow. No IsaacLab, Isaac Sim, OneHBC, or Torch import is needed.

Regression command: python -m unittest discover -s data/scripts -p test_motion_player.py -v
"""

import argparse
from collections import deque
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time

import numpy as np

if __package__:
    from .motion_loader import Motion, MotionLoader
else:
    from motion_loader import Motion, MotionLoader


DATA_ROOT = Path(__file__).resolve().parents[1]


class MuJoCoMotionPlayer:
    """Map dataset poses to model qpos without running a dynamics simulation.

    Construction and :meth:`apply_pose` do not open a viewer. This also makes the
    exact playback mapping available to headless consumers.
    """

    def __init__(self, mjcf_path: str | Path):
        # Import only after CLI setup, so headless rendering can select EGL.
        import mujoco

        self._mj = mujoco
        xml_path = Path(mjcf_path).expanduser().resolve()
        if not xml_path.is_file():
            raise ValueError(f"Robot XML does not exist: {xml_path}")
        spec = mujoco.MjSpec.from_file(str(xml_path))
        self._add_viewing_scene(spec)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        free_joints = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free_joints) != 1:
            raise ValueError(f"Model must have exactly one free root joint; found {len(free_joints)}")
        free_joint = int(free_joints[0])
        self.root_body_id = int(self.model.jnt_bodyid[free_joint])
        self.root_body_name = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.root_body_id
        )
        self.root_qpos_address = int(self.model.jnt_qposadr[free_joint])
        scalar_types = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        scalar_ids = []
        for joint_id, joint_type in enumerate(self.model.jnt_type):
            if joint_type in scalar_types:
                scalar_ids.append(joint_id)
            elif joint_id != free_joint:
                raise ValueError("Only a free root and scalar hinge/slide joints are supported")
        self.scalar_joint_ids = tuple(scalar_ids)
        self.scalar_joint_names = tuple(
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            for joint_id in scalar_ids
        )
        self.scalar_qpos_addresses = np.asarray(
            [self.model.jnt_qposadr[joint_id] for joint_id in scalar_ids], dtype=np.intp
        )
        self._bfs_joint_ids = self._breadth_first_joint_ids()
        self._mappings: dict[int, tuple[Motion, np.ndarray]] = {}
        self._keys = SimpleQueue()

    def _breadth_first_joint_ids(self) -> tuple[int, ...]:
        """IsaacLab order: BFS bodies, then original joint order within a body."""
        children = [[] for _ in range(self.model.nbody)]
        for body_id in range(1, self.model.nbody):
            children[int(self.model.body_parentid[body_id])].append(body_id)
        scalar_ids = set(self.scalar_joint_ids)
        ordered = []
        bodies = deque([0])
        while bodies:
            body_id = bodies.popleft()
            first_joint = int(self.model.body_jntadr[body_id])
            for joint_id in range(first_joint, first_joint + int(self.model.body_jntnum[body_id])):
                if joint_id in scalar_ids:
                    ordered.append(joint_id)
            bodies.extend(children[body_id])
        return tuple(ordered)

    def validate_motion(self, motion: Motion) -> np.ndarray:
        """Return source columns in compiled scalar-joint order, rejecting mismatches."""
        cached = self._mappings.get(id(motion))
        if cached is not None and cached[0] is motion:
            return cached[1]
        joint_count = len(self.scalar_joint_ids)
        if motion.joint_pos.ndim != 2 or motion.joint_pos.shape[1] != joint_count:
            raise ValueError(
                f"{motion.name}: dataset joint shape {motion.joint_pos.shape} does not match "
                f"the model's {joint_count} scalar joints"
            )
        if motion.joint_names is not None:
            source_names = tuple(motion.joint_names)
            if len(source_names) != joint_count or len(set(source_names)) != len(source_names):
                raise ValueError(f"{motion.name}: joint_names must be unique and match the joint columns")
            if any(name is None for name in self.scalar_joint_names):
                raise ValueError(f"{motion.name}: named motion requires every model scalar joint to be named")
            missing = sorted(set(self.scalar_joint_names) - set(source_names))
            extra = sorted(set(source_names) - set(self.scalar_joint_names))
            if missing or extra:
                raise ValueError(
                    f"{motion.name}: incompatible joint names; missing model joints: {missing}; "
                    f"unexpected dataset joints: {extra}"
                )
            source_indices = {name: index for index, name in enumerate(source_names)}
            mapping = np.asarray([source_indices[name] for name in self.scalar_joint_names], dtype=np.intp)
        else:
            if motion.joint_order == "xml":
                ordered_ids = self.scalar_joint_ids
            elif motion.joint_order == "isaaclab":
                ordered_ids = self._bfs_joint_ids
            else:
                raise ValueError(f"{motion.name}: unsupported unnamed joint order {motion.joint_order!r}")
            source_indices = {joint_id: index for index, joint_id in enumerate(ordered_ids)}
            mapping = np.asarray([source_indices[joint_id] for joint_id in self.scalar_joint_ids], dtype=np.intp)
        self._mappings[id(motion)] = (motion, mapping)
        return mapping

    def apply_pose(self, motion: Motion, frame_idx: int) -> None:
        """Apply one source frame, including its wxyz root rotation, and run mj_forward."""
        if not 0 <= frame_idx < motion.num_frames:
            raise IndexError(f"Frame {frame_idx} is outside {motion.name}'s {motion.num_frames} frames")
        columns = self.validate_motion(motion)
        address = self.root_qpos_address
        self.data.qpos[address : address + 3] = motion.root_pos_w[frame_idx]
        self.data.qpos[address + 3 : address + 7] = motion.root_quat_w[frame_idx]
        self.data.qpos[self.scalar_qpos_addresses] = motion.joint_pos[frame_idx, columns]
        self.data.qvel.fill(0)
        self.data.time = frame_idx * motion.dt
        self._mj.mj_forward(self.model, self.data)

    def _keyboard_callback(self, keycode: int) -> None:
        # The viewer invokes callbacks from its thread; consume commands on the playback thread.
        if keycode in (ord(" "), ord("["), ord("]")):
            self._keys.put(keycode)

    def _configure_camera(self, camera) -> None:
        camera.distance = max(2.5, 2.0 * float(self.model.stat.extent))
        camera.azimuth = 90.0
        camera.elevation = -20.0
        camera.lookat[:] = self.data.xpos[self.root_body_id]

    def _add_viewing_scene(self, spec) -> None:
        """Fill missing viewing assets without rewriting the source robot XML."""
        mujoco = self._mj
        if not any(texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for texture in spec.textures):
            spec.add_texture(
                name="__motion_player_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                rgb1=[0.3, 0.5, 0.7], rgb2=[0.05, 0.1, 0.2], width=512, height=3072,
            )
        if not any(geom.type in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD)
                   for geom in spec.geoms):
            spec.add_texture(
                name="__motion_player_checker", type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.15, 0.2],
                width=512, height=512,
            )
            material = spec.add_material(
                name="__motion_player_ground", texuniform=True, texrepeat=[1, 1], reflectance=0.1,
            )
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "__motion_player_checker"
            spec.worldbody.add_geom(
                name="__motion_player_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[0, 0, 0.05], material=material.name, rgba=[1, 1, 1, 1],
                contype=0, conaffinity=0, group=0,
            )
        if not list(spec.lights):
            spec.worldbody.add_light(
                name="__motion_player_light", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7], ambient=[0.2, 0.2, 0.2],
            )

    def save_screenshot(self, path: str | Path) -> None:
        """Render the current real model pose offscreen; Pillow is only needed here."""
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("--screenshot requires the Pillow image encoder") from exc
        camera = self._mj.MjvCamera()
        self._mj.mjv_defaultCamera(camera)
        self._configure_camera(camera)
        with self._mj.Renderer(self.model, height=480, width=640) as renderer:
            renderer.update_scene(self.data, camera=camera)
            pixels = renderer.render()
            image_path = Path(path).expanduser()
            Image.fromarray(pixels).save(image_path)
        print(f"Saved screenshot: {image_path.resolve()}")

    @staticmethod
    def _announce_motion(motion_id: int, motion: Motion) -> None:
        order = "named (matched to model joints)" if motion.joint_names is not None else (
            f"unnamed, assumed {motion.joint_order} "
            + ("(compiled XML joint order)" if motion.joint_order == "xml" else "(breadth-first body order)")
        )
        print(
            f"Selected motion {motion_id}: {motion.name}; fps={motion.fps:g}; "
            f"frames={motion.num_frames}; order={order}",
            flush=True,
        )

    def run(
        self, motions: list[Motion], *, motion_id: int = 0, speed: float = 1.0,
        headless: bool = False, max_frames: int | None = None, play_all: bool = False,
        screenshot: str | Path | None = None,
    ) -> int:
        if not motions:
            raise ValueError("No motions were loaded")
        if not 0 <= motion_id < len(motions):
            raise ValueError(f"--motion_id must be between 0 and {len(motions) - 1}; got {motion_id}")
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("--speed must be finite and positive")
        if max_frames is not None and max_frames <= 0:
            raise ValueError("--max_frames must be positive")
        # Validate every selectable clip before creating a viewer or starting playback.
        for motion in motions:
            self.validate_motion(motion)
        motion = motions[motion_id]
        self._announce_motion(motion_id, motion)
        if headless:
            frame_limit = max_frames
            if frame_limit is None:
                frame_limit = sum(clip.num_frames for clip in motions) if play_all else motion.num_frames
            completed = 0
            clips_left = len(motions)
            while completed < frame_limit:
                for frame_idx in range(min(motion.num_frames, frame_limit - completed)):
                    self.apply_pose(motion, frame_idx)
                    completed += 1
                if play_all:
                    clips_left -= 1
                    if clips_left == 0 or completed == frame_limit:
                        break
                    motion_id = (motion_id + 1) % len(motions)
                    motion = motions[motion_id]
                    self._announce_motion(motion_id, motion)
        else:
            completed = self._run_viewer(motions, motion_id, speed, max_frames, play_all)
        if screenshot is not None:
            self.save_screenshot(screenshot)
        print(f"Completed frames: {completed}", flush=True)
        return completed

    def _run_viewer(self, motions, motion_id, speed, max_frames, play_all) -> int:
        from mujoco import viewer as mujoco_viewer

        motion = motions[motion_id]
        frame_idx = 0
        completed = 0
        paused = False
        clips_left = len(motions)
        self.apply_pose(motion, 0)
        print("Controls: Space pause/resume; [ previous motion; ] next motion; close window to exit.")
        with mujoco_viewer.launch_passive(
            self.model, self.data, show_left_ui=False, show_right_ui=False,
            key_callback=self._keyboard_callback,
        ) as viewer:
            with viewer.lock():
                self._configure_camera(viewer.cam)
            next_frame_time = time.perf_counter()
            while viewer.is_running():
                changed = False
                while True:
                    try:
                        keycode = self._keys.get_nowait()
                    except Empty:
                        break
                    if keycode == ord(" "):
                        paused = not paused
                        next_frame_time = time.perf_counter()
                    else:
                        direction = -1 if keycode == ord("[") else 1
                        motion_id = (motion_id + direction) % len(motions)
                        motion = motions[motion_id]
                        frame_idx = 0
                        clips_left = len(motions)
                        changed = True
                        next_frame_time = time.perf_counter()
                        self._announce_motion(motion_id, motion)
                now = time.perf_counter()
                if play_all and not paused and now >= next_frame_time and frame_idx == motion.num_frames:
                    clips_left -= 1
                    if clips_left == 0:
                        break
                    motion_id = (motion_id + 1) % len(motions)
                    motion = motions[motion_id]
                    frame_idx = 0
                    changed = True
                    self._announce_motion(motion_id, motion)
                if changed or (not paused and now >= next_frame_time):
                    step_dt = motion.dt / speed
                    # Skip late render samples within a clip, never skip an entire file.
                    frames_due = 1 if changed else 1 + int((now - next_frame_time) / step_dt)
                    sample = frame_idx + frames_due - 1
                    frame_idx = min(sample, motion.num_frames - 1) if play_all else sample % motion.num_frames
                    self.apply_pose(motion, frame_idx)
                    completed += 1
                    if not paused:
                        frame_idx += 1
                        if not play_all:
                            frame_idx %= motion.num_frames
                        if changed or frame_idx == motion.num_frames:
                            next_frame_time = now + step_dt
                        else:
                            next_frame_time += frames_due * step_dt
                with viewer.lock():
                    viewer.cam.lookat[:] = self.data.xpos[self.root_body_id]
                viewer.sync()
                if max_frames is not None and completed >= max_frames:
                    break
                # Keep UI responsive even for very slow clips, and never spin while paused.
                delay = 1.0 / 60.0
                if not paused:
                    delay = min(delay, max(0.0, next_frame_time - time.perf_counter()))
                if delay > 0:
                    time.sleep(delay)
        return completed


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Play robot motion poses in MuJoCo (kinematic playback, not a policy rollout).",
        epilog=(
            "Only load pickle datasets from trusted sources: pickle may execute code. "
            "MuJoCo consumes normalized wxyz root quaternions. Auto honors each clip's quaternion "
            "metadata, otherwise assuming xyzw for CSV and wxyz for AMP/BM. "
            "Named joints are matched by name. For unnamed joints, "
            "XML means compiled MuJoCo joint order; IsaacLab means breadth-first body traversal, "
            "preserving joints within each body. Auto uses AMP/CSV XML order and BM IsaacLab order."
        ),
    )
    parser.add_argument("--xml", type=Path, default=DATA_ROOT / "robots/unitree_g1_23dof/scene_g1_23dof.xml",
                        help="Robot XML (default: data/robots/unitree_g1_23dof/scene_g1_23dof.xml beside scripts)")
    parser.add_argument("--motion_data_dir", type=Path, default=DATA_ROOT / "motions/g1_23_amp",
                        help="Dataset directory or single .pkl/.npz/.csv file (default: data/motions/g1_23_amp)")
    parser.add_argument("--fps", type=_positive_float, help="Override source FPS; required for CSV files")
    parser.add_argument("--quaternion_order", choices=("auto", "wxyz", "xyzw"), default="auto",
                        help="Source quaternion convention (default: auto)")
    parser.add_argument("--joint_order", choices=("auto", "xml", "isaaclab"), default="auto",
                        help="Order for unnamed joint columns only (default: auto)")
    parser.add_argument("--motion_id", type=int, default=0, help="Initial zero-based motion index (default: 0)")
    parser.add_argument("--speed", type=_positive_float, default=1.0, help="Positive playback speed multiplier")
    parser.add_argument("--play_all", action="store_true",
                        help="Play every selected clip once in sorted order, then exit; --motion_id selects the starting clip")
    parser.add_argument("--headless", action="store_true",
                        help="No viewer or sleeping; one selected clip, or one complete pass with --play_all")
    parser.add_argument("--max_frames", type=_positive_int,
                        help="Upper limit on applied frames; --play_all still stops after one complete pass")
    parser.add_argument("--screenshot", type=Path, metavar="IMAGE", help="Save a real MuJoCo render of the final pose (requires Pillow)")
    args = parser.parse_args(argv)
    if args.headless and args.screenshot is not None and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        player = MuJoCoMotionPlayer(args.xml)
        loader = MotionLoader(
            args.motion_data_dir.expanduser(), fps=args.fps,
            quaternion_order=args.quaternion_order, joint_order=args.joint_order,
            root_body_name=player.root_body_name,
        )
        player.run(
            loader.motions, motion_id=args.motion_id, speed=args.speed, headless=args.headless,
            max_frames=args.max_frames, screenshot=args.screenshot, play_all=args.play_all,
        )
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
