"""Asset-level regression; no IsaacLab/Newton runtime is required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


class G1SymmetryTests(unittest.TestCase):
    def test_training_action_mirror_matches_robot_kinematics(self):
        model = mujoco.MjModel.from_xml_path(
            str(ROOT / "data/robots/unitree_g1_23dof/scene_g1_23dof.xml")
        )
        names = [model.joint(i).name for i in range(1, model.njnt)]
        spec = importlib.util.spec_from_file_location(
            "parkour_symmetry_under_test",
            ROOT / "robolab/tasks/manager_based/parkour_g1/mdp/symmetry/g1.py",
        )
        symmetry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(symmetry)
        env = SimpleNamespace(scene={"robot": SimpleNamespace(joint_names=names)})
        angles = torch.linspace(-0.15, 0.2, len(names), dtype=torch.float64).reshape(1, -1)
        _, augmented = symmetry.compute_symmetric_states(env, actions=angles)

        original, mirrored = mujoco.MjData(model), mujoco.MjData(model)
        original.qpos[7:] = angles[0].numpy()
        mirrored.qpos[7:] = augmented[1].numpy()
        mujoco.mj_kinematics(model, original)
        mujoco.mj_kinematics(model, mirrored)
        reflection = np.diag([1.0, -1.0, 1.0])
        for body in range(1, model.nbody):
            name = model.body(body).name
            if name.startswith("left_"):
                counterpart = "right_" + name[5:]
            elif name.startswith("right_"):
                counterpart = "left_" + name[6:]
            else:
                counterpart = name
            other = model.body(counterpart).id
            with self.subTest(body=name):
                # Authored left/right link translations differ by up to 10 micrometres.
                np.testing.assert_allclose(
                    mirrored.xpos[other], reflection @ original.xpos[body], atol=2e-5, rtol=0
                )
                np.testing.assert_allclose(
                    mirrored.xmat[other].reshape(3, 3),
                    reflection @ original.xmat[body].reshape(3, 3) @ reflection,
                    atol=1e-7, rtol=0,
                )


if __name__ == "__main__":
    unittest.main()
