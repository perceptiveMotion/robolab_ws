# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 23-DoF parkour with the local 120 Hz AMP motion archive."""

import copy
import os

from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from robolab import ROBOLAB_ROOT_DIR
from robolab.assets.robots.unitree_g1 import G1_23DOF_ACTION_SCALE, G1_23DOF_BODY_ORDER, G1_23DOF_CFG
from robolab.sensors import Grid3dPointsGeneratorCfg, get_link_prim_targets
from robolab.tasks.direct.base import mdp as locomotion_mdp
from .parkour_env_cfg import ROUGH_TERRAINS_CFG, ParkourEnvCfg


# Same order as the retargeted clips; the loader recomputes these link origins by FK.
KEY_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_roll_rubber_hand",
    "right_wrist_roll_rubber_hand",
    "left_knee_link",
    "right_knee_link",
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

# The MJCF sole has four 5 mm spheres at x=-.05/.12, y=+-.025/.03, z=-.03.
FEET_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.055, x_max=0.125, x_num=20,
    y_min=-0.035, y_max=0.035, y_num=8,
    z_min=-0.035, z_max=-0.025, z_num=3,
)
KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.03, x_max=0.04, x_num=8,
    y_min=-0.03, y_max=0.03, y_num=7,
    z_min=-0.3, z_max=0.0, z_num=31,
)


@configclass
class G1ParkourEnvCfg(ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Keep each config's terrain curriculum independent of RPO and play configs.
        self.scene.terrain.terrain_generator = copy.deepcopy(ROUGH_TERRAINS_CFG)
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = G1_23DOF_ACTION_SCALE.copy()
        # G1's foot/terrain contacts can exceed 1024 constraint rows on resets.
        # njmax is per world; leave the shared contact-pool allocation unchanged.
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 4096
        self.sim.physics.default.solver_cfg.njmax = 4096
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
        for scanner in (self.scene.left_height_scanner, self.scene.right_height_scanner):
            scanner.offset.pos = (0.035, 0.0, 20.0)
            scanner.pattern_cfg.size = (0.18, 0.07)
            scanner.pattern_cfg.resolution = 0.01

        self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/(?!.*torso_link[/]).*torso_link"
        self.scene.camera.offset.pos = (0.08, 0.0, 0.40)
        self.scene.camera.offset.rot = (0.0, 0.5, 0.0, 0.866)
        self.scene.camera.mesh_prim_paths.extend(
            get_link_prim_targets(
                G1_23DOF_BODY_ORDER,
                mesh_names={"torso_link": "torso_link_23dof_rev_1_0"},
            )
        )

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

        # Sole contact is 0.03 m below the ankle origin plus the 0.005 m sphere radius.
        self.rewards.rewards.feet_at_plane.params["height_offset"] = 0.035
        self.rewards.rewards.leg_yaw_deviation.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_yaw_joint"]
        )
        for term in (
            self.rewards.rewards.pelvis_orientation_l2,
            self.rewards.rewards.pelvis_ang_vel_xy_l2,
        ):
            term.params["asset_cfg"] = SceneEntityCfg("robot", body_names="pelvis")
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
        self.events.foot_torsional_friction = EventTerm(
            func=locomotion_mdp.randomize_foot_torsional_friction,
            mode="startup",
            params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")},
        )

    def play_mode(self):
        """Remove tile boundary walls only for playback."""
        super().play_mode()
        for sub_cfg in self.scene.terrain.terrain_generator.sub_terrains.values():
            sub_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class G1ParkourEnvCfg_PLAY(G1ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.episode_length_s = 10
        self.terminations.root_height = None
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        # Keep the training terrain types and difficulty rows; play_mode removes walls.
        self.scene.leg_volume_points.debug_vis = False
        self.scene.knee_volume_points.debug_vis = False
        self.commands.base_velocity.debug_vis = False
        # Size playback contacts without increasing the 2048-env training allocation.
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 256
        self.sim.physics.default.solver_cfg.nconmax = 256
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }
