# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The floating-base, 23-actuator Unitree G1 from the local MJCF asset."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import preset

from robolab.assets import ISAAC_DATA_DIR

__all__ = [
    "G1_23DOF_CFG",
    "G1_23DOF_LINKS",
    "G1_23DOF_JOINT_ORDER",
    "G1_23DOF_BODY_ORDER",
]


# MJCF hinge/motor order, excluding floating_base_joint. Pin both tensor orders
# explicitly: native importer traversal is not the motion archive's coordinate order.
G1_23DOF_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
)
G1_23DOF_BODY_ORDER = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_rubber_hand",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_rubber_hand",
)
G1_23DOF_LINKS = list(G1_23DOF_BODY_ORDER)


G1_23DOF_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=f"{ISAAC_DATA_DIR}/robots/unitree_g1_23dof/scene_g1_23dof.xml",
        usd_dir=preset(
            default=f"{ISAAC_DATA_DIR}/generated/g1_23dof/mujoco",
            isaacsim_physx=f"{ISAAC_DATA_DIR}/generated/g1_23dof/physx",
            newton_mjwarp=f"{ISAAC_DATA_DIR}/generated/g1_23dof/mujoco",
        ),
        physics_variant=preset(
            default="mujoco",
            isaacsim_physx="physx",
            newton_mjwarp="mujoco",
        ),
        self_collision=True,
        fix_base=False,
        activate_contact_sensors=True,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Absolute pelvis pose, matching the MJCF root rather than adding its
        # authored 0.793 m offset a second time during environment resets.
        pos=(0.0, 0.0, 0.793),
        joint_pos={
            **dict.fromkeys(G1_23DOF_JOINT_ORDER, 0.0),
            "left_hip_pitch_joint": -0.1,
            "right_hip_pitch_joint": -0.1,
            "left_knee_joint": 0.3,
            "right_knee_joint": 0.3,
            "left_ankle_pitch_joint": -0.2,
            "right_ankle_pitch_joint": -0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "left_elbow_joint": 1.0,
            "right_elbow_joint": 1.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    joint_ordering=G1_23DOF_JOINT_ORDER,
    body_ordering=G1_23DOF_BODY_ORDER,
    # Explicit PD is shared by PhysX and Newton. Torque caps come from the
    # actual MJCF actuatorfrcrange; upper-body speed limits are conservative.
    actuators={
        "hips_and_waist": IdealPDActuatorCfg(
            joint_names_expr=[".*_hip_(pitch|roll|yaw)_joint", "waist_yaw_joint"],
            actuator_effort_limit=88.0,
            actuator_velocity_limit=32.0,
            joint_effort_limit=88.0,
            joint_velocity_limit=32.0,
            stiffness=100.0,
            damping=2.5,
            armature=0.03,
        ),
        "knees": IdealPDActuatorCfg(
            joint_names_expr=[".*_knee_joint"],
            actuator_effort_limit=139.0,
            actuator_velocity_limit=20.0,
            joint_effort_limit=139.0,
            joint_velocity_limit=20.0,
            stiffness=200.0,
            damping=5.0,
            armature=0.03,
        ),
        "ankles": IdealPDActuatorCfg(
            joint_names_expr=[".*_ankle_(pitch|roll)_joint"],
            actuator_effort_limit=50.0,
            actuator_velocity_limit=37.0,
            joint_effort_limit=50.0,
            joint_velocity_limit=37.0,
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
        "shoulders_and_elbows": IdealPDActuatorCfg(
            joint_names_expr=[".*_shoulder_(pitch|roll|yaw)_joint", ".*_elbow_joint"],
            actuator_effort_limit=25.0,
            actuator_velocity_limit=20.0,
            joint_effort_limit=25.0,
            joint_velocity_limit=20.0,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
        "wrists": IdealPDActuatorCfg(
            joint_names_expr=[".*_wrist_roll_joint"],
            actuator_effort_limit=25.0,
            actuator_velocity_limit=20.0,
            joint_effort_limit=25.0,
            joint_velocity_limit=20.0,
            stiffness=10.0,
            damping=0.5,
            # Stable explicit PD at the task's 200 Hz physics rate, including gain randomization.
            # 0.001 produces alternating saturated torques even at a fixed nominal target.
            armature=0.01,
        ),
    },
)
