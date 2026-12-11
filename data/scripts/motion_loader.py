"""Load trusted motion datasets as NumPy poses for kinematic playback."""

from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np


@dataclass
class Motion:
    name: str
    path: Path
    fps: float
    root_pos_w: np.ndarray  # (frames, 3)
    root_quat_w: np.ndarray  # (frames, 4), normalized wxyz
    joint_pos: np.ndarray  # (frames, joints)
    joint_names: tuple[str, ...] | None
    joint_order: str  # xml or isaaclab; relevant only without joint_names

    @property
    def num_frames(self) -> int:
        return self.root_pos_w.shape[0]

    @property
    def dt(self) -> float:
        return 1.0 / self.fps


class _NumpyUnpickler(pickle.Unpickler):
    """Resolve NumPy 2 pickle namespaces without changing global imports."""

    def find_class(self, module: str, name: str):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def _text(value, field: str) -> str:
    value = np.asarray(value)
    if value.size != 1 or value.ndim > 1:
        raise ValueError(f"{field} must be a single string")
    item = value.item()
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    if not isinstance(item, str):
        raise ValueError(f"{field} must be a string")
    return item


def _names(value, count: int, field: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    values = np.asarray(value)
    if values.shape != (count,):
        raise ValueError(f"{field} must have shape ({count},), got {values.shape}")
    names = tuple(_text(value, field) for value in values)
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"{field} must contain nonempty, unique names")
    return names


def _array(value, field: str, dimensions: int, width: int | None = None) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != dimensions or any(size == 0 for size in array.shape):
        raise ValueError(f"{field} must be a nonempty {dimensions}-D array, got {array.shape}")
    if width is not None and array.shape[-1] != width:
        raise ValueError(f"{field} must have last dimension {width}, got {array.shape}")
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{field} must contain only finite real numbers")
    return array


def _fps(value) -> float:
    array = np.asarray(value)
    if array.size != 1 or array.ndim > 1 or array.dtype.kind not in "iuf":
        raise ValueError("fps must be a single positive finite number")
    fps = float(array.item())
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(1.0 / fps):
        raise ValueError("fps must be a single positive finite number")
    return fps


class MotionLoader:
    def __init__(
        self,
        motion_data_dir: str | Path,
        *,
        fps: float | None = None,
        quaternion_order: str = "auto",
        joint_order: str = "auto",
        root_body_name: str | None = None,
    ):
        """Load every selected clip; explicit fps/order options override source metadata.

        Direct CSV files require fps. Unnamed AMP/CSV joints default to XML order;
        unnamed BM joints default to IsaacLab body breadth-first order. Pickle
        files must be trusted, as with Python's standard pickle loader.
        """
        self.motion_data_dir = Path(motion_data_dir).expanduser().resolve()
        if quaternion_order not in ("auto", "wxyz", "xyzw"):
            raise ValueError("quaternion_order must be auto, wxyz, or xyzw")
        if joint_order not in ("auto", "xml", "isaaclab"):
            raise ValueError("joint_order must be auto, xml, or isaaclab")
        self._fps_override = fps
        self._quaternion_order = quaternion_order
        self._joint_order = joint_order
        self._root_body_name = root_body_name
        selected = self.motion_data_dir
        extensions = {".pkl", ".npz", ".csv"}
        if selected.is_file():
            if selected.suffix.lower() not in extensions:
                raise ValueError(f"{selected}: supported motion extensions are .pkl, .npz, .csv")
            files = [selected]
            name_root = selected.parent
        elif selected.is_dir():
            files = sorted(
                (path for path in selected.rglob("*") if path.is_file() and path.suffix.lower() in extensions),
                key=lambda path: path.relative_to(selected).as_posix(),
            )
            rich_stems = {path.with_suffix("") for path in files if path.suffix.lower() != ".csv"}
            files = [path for path in files if path.suffix.lower() != ".csv" or path.with_suffix("") not in rich_stems]
            name_root = selected
        else:
            raise ValueError(f"{selected}: motion file or directory does not exist")
        if not files:
            raise ValueError(f"{selected}: no .pkl, .npz, or .csv motion files found")
        self.motions: list[Motion] = [self._load(path, name_root) for path in files]

    def _load(self, path: Path, name_root: Path) -> Motion:
        try:
            return self._decode(path, path.relative_to(name_root).as_posix())
        except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError, OverflowError, pickle.UnpicklingError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def _decode(self, path: Path, name: str) -> Motion:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            if self._fps_override is None:
                raise ValueError("CSV contains no fps metadata; specify fps explicitly (CLI: --fps)")
            values = _array(np.loadtxt(path, delimiter=",", ndmin=2), "CSV poses", 2)
            if values.shape[1] < 8:
                raise ValueError("CSV requires xyz + xyzw + at least one joint column")
            raw = {"root_pos": values[:, :3], "root_rot": values[:, 3:7], "dof_pos": values[:, 7:]}
            default_quaternion_order = "xyzw"
        elif suffix == ".pkl":
            with path.open("rb") as stream:
                raw = _NumpyUnpickler(stream).load()
            if not isinstance(raw, dict):
                raise ValueError("pickle must contain a motion dictionary")
            default_quaternion_order = "wxyz"
        else:
            keys = {"fps", "joint_pos", "body_pos_w", "body_quat_w", "joint_names", "body_names", "quaternion_order", "joint_order"}
            with np.load(path, allow_pickle=False) as archive:
                raw = {key: archive[key] for key in archive.files if key in keys}
            default_quaternion_order = "wxyz"

        fps = _fps(self._fps_override if self._fps_override is not None else raw["fps"])
        if suffix in (".pkl", ".csv"):
            root_pos = _array(raw["root_pos"], "root_pos", 2, 3)
            root_quat = _array(raw["root_rot"], "root_rot", 2, 4)
            joint_pos = _array(raw["dof_pos"], "dof_pos", 2)
            default_joint_order = "xml"
        else:
            body_pos = _array(raw["body_pos_w"], "body_pos_w", 3, 3)
            body_quat = _array(raw["body_quat_w"], "body_quat_w", 3, 4)
            if body_pos.shape[:2] != body_quat.shape[:2]:
                raise ValueError("body_pos_w and body_quat_w must have matching frame/body counts")
            if np.any(np.max(np.abs(body_quat), axis=-1) == 0):
                raise ValueError("body_quat_w contains zero quaternions")
            body_names = _names(raw.get("body_names"), body_pos.shape[1], "body_names")
            root_index = 0
            if body_names is not None and self._root_body_name is not None:
                if self._root_body_name not in body_names:
                    raise ValueError(f"root body {self._root_body_name!r} is missing from body_names")
                root_index = body_names.index(self._root_body_name)
            root_pos = body_pos[:, root_index]
            root_quat = body_quat[:, root_index]
            joint_pos = _array(raw["joint_pos"], "joint_pos", 2)
            default_joint_order = "isaaclab"

        frames = root_pos.shape[0]
        if root_quat.shape[0] != frames or joint_pos.shape[0] != frames:
            raise ValueError("root positions, root quaternions, and joint positions must have matching frame counts")
        joint_names = _names(raw.get("joint_names"), joint_pos.shape[1], "joint_names")
        joint_order = "xml"
        if joint_names is None:
            joint_order = self._joint_order
            if joint_order == "auto":
                joint_order = _text(raw.get("joint_order", default_joint_order), "joint_order")
            if joint_order not in ("xml", "isaaclab"):
                raise ValueError("joint_order metadata must be xml or isaaclab")

        quaternion_order = self._quaternion_order
        if quaternion_order == "auto":
            quaternion_order = _text(raw.get("quaternion_order", default_quaternion_order), "quaternion_order")
        if quaternion_order not in ("wxyz", "xyzw"):
            raise ValueError("quaternion_order metadata must be wxyz or xyzw")
        root_quat = np.array(root_quat, dtype=np.float64, copy=True)
        if quaternion_order == "xyzw":
            root_quat = root_quat[:, [3, 0, 1, 2]]
        # Scaling first keeps normalization stable even for very large/small inputs.
        scale = np.max(np.abs(root_quat), axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError("root quaternion contains zero quaternions")
        root_quat /= scale
        root_quat /= np.linalg.norm(root_quat, axis=1, keepdims=True)
        return Motion(
            name=name,
            path=path,
            fps=fps,
            root_pos_w=np.asarray(root_pos, dtype=np.float64),
            root_quat_w=root_quat,
            joint_pos=np.asarray(joint_pos, dtype=np.float64),
            joint_names=joint_names,
            joint_order=joint_order,
        )
