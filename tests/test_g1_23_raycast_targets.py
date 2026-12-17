"""Check camera self-occlusion targets against the actual G1 MJCF mesh names."""

from pathlib import Path
import re
import unittest

import mujoco

from robolab.tasks.manager_based.parkour_g1.g1_parkour_env_cfg import G1ParkourEnvCfg


ROOT = Path(__file__).resolve().parents[1]


class G1RaycastTargetTests(unittest.TestCase):
    def test_each_body_primary_visual_has_exactly_one_camera_target(self):
        model = mujoco.MjModel.from_xml_path(
            str(ROOT / "data/robots/unitree_g1_23dof/scene_g1_23dof.xml")
        )
        targets = [
            re.compile(target.prim_expr)
            for target in G1ParkourEnvCfg().scene.camera.mesh_prim_paths
            if not isinstance(target, str)
        ]
        for body in range(1, model.nbody):
            with self.subTest(body=model.body(body).name):
                primary_visual = next(
                    geom
                    for geom in range(
                        model.body_geomadr[body],
                        model.body_geomadr[body] + model.body_geomnum[body],
                    )
                    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                )
                mesh_name = model.mesh(model.geom_dataid[primary_visual]).name
                chain = []
                ancestor = body
                while ancestor > 0:
                    chain.append(model.body(ancestor).name)
                    ancestor = model.body_parentid[ancestor]
                # The MJCF converter nests each visual under its owning rigid body.
                path = "/World/envs/env_0/Robot/Geometry/" + "/".join(reversed(chain)) + "/" + mesh_name
                self.assertEqual(
                    sum(pattern.fullmatch(path) is not None for pattern in targets),
                    1,
                    f"Primary visual must be tracked once, not omitted or duplicated: {path}",
                )


if __name__ == "__main__":
    unittest.main()
