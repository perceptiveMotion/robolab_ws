# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 23-DoF parkour with the local 120 Hz AMP motion archive."""

import copy
import math
import os

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from robolab import ROBOLAB_ROOT_DIR
from robolab.assets.robots.unitree_g1 import G1_23DOF_ACTION_SCALE, G1_23DOF_BODY_ORDER, G1_23DOF_CFG
from robolab.sensors import Grid3dPointsGeneratorCfg, get_link_prim_targets
from .parkour_env_cfg import ROUGH_TERRAINS_CFG, ParkourEnvCfg


# Same order as the retargeted clips; the loader recomputes these link origins by FK.
KEY_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_wrist_roll_rubber_hand",
    "right_wrist_roll_rubber_hand",
]
AMP_NUM_STEPS = 3
MOTION_WEIGHTS = dict.fromkeys(
    (
        "move_back",
        "move_l",
        "move_r",
        "neutral_walk_ff_180_R_002__A534",
        "neutral_walk_ff_180_R_002__A534_M",
        "stairs_climbing_down_loop_R_001__A300",
        "stairs_climbing_down_loop_R_102__A301_M",
        "stairs_climbing_down_stop_R_001__A300",
        "stairs_climbing_down_stop_R_103__A301",
        "stairs_climbing_jog_down_loop_R_001__A300",
        "stairs_climbing_jog_down_stop_R_001__A300",
        "stairs_climbing_jog_up_start_R_001__A300",
        "stairs_climbing_up_start_R_001__A300",
        "stand_still",
        "turn_l",
        "turn_r",
    ),
    1.0,
)

# The seven foot capsules extend 35 mm below the ankle roll frame.
FOOT_SOLE_HEIGHT = 0.035
FEET_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.064, x_max=0.142, x_num=22,
    y_min=-0.037, y_max=0.037, y_num=9,
    z_min=-FOOT_SOLE_HEIGHT, z_max=-0.015, z_num=3,
)
KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.035, x_max=0.055, x_num=10,
    y_min=-0.045, y_max=0.045, y_num=10,
    z_min=-0.30, z_max=0.0, z_num=31,
)


def _crop_depth_rays(camera) -> None:
    """Cast only the pixels retained by the first, non-resizing crop."""
    pipeline = camera.noise_pipeline
    if next(iter(pipeline), None) != "crop_and_resize" or pipeline["crop_and_resize"].resize_shape is not None:
        return
    top, bottom, left, right = pipeline.pop("crop_and_resize").crop_region
    pattern = camera.pattern_cfg
    width, height = pattern.width, pattern.height
    vertical = pattern.vertical_aperture or pattern.horizontal_aperture * height / width
    fx = width * pattern.focal_length / pattern.horizontal_aperture
    fy = height * pattern.focal_length / vertical
    # Preserve focal lengths and translate the principal point by (-left, -top).
    pattern.width = width - left - right
    pattern.height = height - top - bottom
    pattern.horizontal_aperture *= pattern.width / width
    pattern.vertical_aperture = vertical * pattern.height / height
    pattern.horizontal_aperture_offset += (right - left) / (2 * fx)
    pattern.vertical_aperture_offset += (bottom - top) / (2 * fy)


@configclass
class G1ParkourEnvCfg(ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Keep each config's terrain curriculum independent of RPO and play configs.
        self.scene.terrain.terrain_generator = copy.deepcopy(ROUGH_TERRAINS_CFG)
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = G1_23DOF_ACTION_SCALE.copy()
        newton = self.sim.physics.newton_mjwarp
        newton.solver_cfg.nconmax = 256
        newton.solver_cfg.njmax = 2048
        self.sim.physics.default = newton
        self.sim.visualizer_cfgs = [
            NewtonGLVisualizerCfg(
                class_type="robolab.tasks.manager_based.parkour_g1.visualizer:G1ParkourVisualizer",
                eye=(3.0, -3.0, 2.5),
                lookat=(0.0, 0.0, 0.0),
                enable_markers=False,
                enable_live_plots=False,
                streaming_view=False,
                background_color=(0.30, 0.55, 0.82),
            ),
        ]
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/(?!.*pelvis[/]).*pelvis"
        self.scene.leg_volume_points.points_generator = FEET_VOLUME_POINTS_GRID
        self.scene.knee_volume_points.points_generator = KNEE_VOLUME_POINTS_GRID
        foot_grid = FEET_VOLUME_POINTS_GRID
        for scanner in (self.scene.left_height_scanner, self.scene.right_height_scanner):
            scanner.offset.pos = ((foot_grid.x_min + foot_grid.x_max) / 2, 0.0, 20.0)
            scanner.pattern_cfg.size = (foot_grid.x_max - foot_grid.x_min, foot_grid.y_max - foot_grid.y_min)
            scanner.pattern_cfg.resolution = 0.01

        _crop_depth_rays(self.scene.camera)
        self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/(?!.*torso_link[/]).*torso_link"
        self.scene.camera.offset.pos = (0.049, 0.01, 0.438)
        # Camera configuration uses xyzw, not deployment's wxyz.
        self.scene.camera.offset.rot = (0.004363309284746571, 0.4067366430758002, 0.0, 0.9135367613482678)
        pitch_limit = math.radians(5.0)
        self.events.randomize_camera_offset.params["offset_pose_ranges"]["pitch"] = (-pitch_limit, pitch_limit)
        visual_targets = get_link_prim_targets(
            G1_23DOF_BODY_ORDER, mesh_names={"torso_link": "torso_link_23dof_rev_1_0"}
        )
        for body, mesh in (
            ("pelvis", "pelvis_contour_link"),
            ("torso_link", "logo_link"),
            ("torso_link", "head_link"),
        ):
            visual_targets.extend(get_link_prim_targets([body], mesh_names={body: mesh}))
        self.scene.camera.mesh_prim_paths.extend(visual_targets)

        self.motion_data.motion_dataset.motion_data_dir = os.path.join(
            ROBOLAB_ROOT_DIR, "data", "motions", "g1_23_amp"
        )
        self.motion_data.motion_dataset.motion_data_weights = MOTION_WEIGHTS.copy()
        self.motion_data.motion_dataset.quaternion_order = "wxyz"
        self.motion_data.motion_dataset.target_fps = 120
        self.motion_data.motion_dataset.key_body_names = KEY_BODY_NAMES.copy()
        self.animation.animation.num_steps_to_use = AMP_NUM_STEPS
        self.observations.disc.history_length = AMP_NUM_STEPS
        self.observations.disc.key_body_pos_b.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=KEY_BODY_NAMES, preserve_order=True
        )

        self.rewards.rewards.feet_at_plane.params["height_offset"] = FOOT_SOLE_HEIGHT
        self.rewards.rewards.leg_yaw_deviation.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_yaw_joint"]
        )
        for term in (
            self.rewards.rewards.pelvis_orientation_l2,
            self.rewards.rewards.pelvis_ang_vel_xy_l2,
        ):
            term.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_link")
        self.rewards.rewards.joint_deviation_upper_body.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_roll_joint"]
        )
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["pelvis", "torso_link"]
        )
        self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names="pelvis")
        self.events.randomize_rigid_body_com.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=["pelvis", "torso_link"]
        )
        self.events.scale_link_mass.params["asset_cfg"].body_names = ["(?:left|right)_.*"]


@configclass
class G1ParkourEnvCfg_PLAY(G1ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        terrain = self.scene.terrain.terrain_generator
        terrain.num_rows = 1
        terrain.num_cols = 1
        self.scene.terrain.max_init_terrain_level = 0
        for sub_terrain in terrain.sub_terrains.values():
            sub_terrain.wall_prob = [0.0] * 4
        self.scene.num_envs = 10
        self.episode_length_s = 10.0
        self.terminations.root_height = None
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.scene.leg_volume_points.debug_vis = True
        self.scene.knee_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
