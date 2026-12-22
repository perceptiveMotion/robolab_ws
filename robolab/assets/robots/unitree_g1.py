# SPDX-License-Identifier: Apache-2.0

"""Unitree G1 23DoF model and motor parameters from mjlab_carry."""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import preset

from robolab.assets import ISAAC_DATA_DIR


def _reflected_inertia(rotor_inertia: tuple[float, float, float], first_stage: float, second_stage: float) -> float:
    motor, intermediate, output = rotor_inertia
    return motor * (first_stage * second_stage) ** 2 + intermediate * second_stage**2 + output


def _position_actuator(
    joints: list[str], armature: float, effort_limit: float, velocity_limit: float
) -> ImplicitActuatorCfg:
    frequency = math.tau * 10.0
    damping_ratio = 2.0
    return ImplicitActuatorCfg(
        joint_names_expr=joints,
        stiffness=armature * frequency**2,
        damping=2.0 * damping_ratio * armature * frequency,
        armature=armature,
        effort_limit_sim=effort_limit,
        velocity_limit_sim=velocity_limit,
    )


ARMATURE_5020 = _reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), 1 + 46 / 18, 1 + 56 / 16)
ARMATURE_7520_14 = _reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), 4.5, 1 + 48 / 22)
ARMATURE_7520_22 = _reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), 4.5, 5.0)

G1_23DOF_JOINT_ORDER = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
)
_JOINT_BODY_OVERRIDES = {
    "waist_yaw_joint": "torso_link",
    "left_wrist_roll_joint": "left_wrist_roll_rubber_hand",
    "right_wrist_roll_joint": "right_wrist_roll_rubber_hand",
}
G1_23DOF_BODY_ORDER = (
    "pelvis",
    *(
        _JOINT_BODY_OVERRIDES.get(name, name.removesuffix("_joint") + "_link")
        for name in G1_23DOF_JOINT_ORDER
    ),
)

G1_23DOF_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=f"{ISAAC_DATA_DIR}/robots/unitree_g1_23dof/g1_23dof.xml",
        usd_dir=preset(
            default=f"{ISAAC_DATA_DIR}/generated/g1_23dof/mujoco",
            isaacsim_physx=f"{ISAAC_DATA_DIR}/generated/g1_23dof/physx",
            newton_mjwarp=f"{ISAAC_DATA_DIR}/generated/g1_23dof/mujoco",
        ),
        physics_variant=preset(default="mujoco", isaacsim_physx="physx", newton_mjwarp="mujoco"),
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
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.35,
            ".*_elbow_joint": 0.87,
            "left_shoulder_roll_joint": 0.18,
            "right_shoulder_roll_joint": -0.18,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    joint_ordering=G1_23DOF_JOINT_ORDER,
    body_ordering=G1_23DOF_BODY_ORDER,
    actuators={
        "arms": _position_actuator(
            [".*_shoulder_(pitch|roll|yaw)_joint", ".*_elbow_joint", ".*_wrist_roll_joint"],
            ARMATURE_5020, 25.0, 37.0,
        ),
        "hip_pitch_yaw_and_waist": _position_actuator(
            [".*_hip_(pitch|yaw)_joint", "waist_yaw_joint"], ARMATURE_7520_14, 88.0, 32.0,
        ),
        "hip_roll_and_knees": _position_actuator(
            [".*_hip_roll_joint", ".*_knee_joint"], ARMATURE_7520_22, 139.0, 20.0,
        ),
        # Each ankle uses two 5020 motors through a parallel linkage.
        "ankles": _position_actuator(
            [".*_ankle_(pitch|roll)_joint"], 2.0 * ARMATURE_5020, 50.0, 37.0,
        ),
    },
)

G1_23DOF_ACTION_SCALE = {
    joint_pattern: 0.25 * actuator.effort_limit_sim / actuator.stiffness
    for actuator in G1_23DOF_CFG.actuators.values()
    for joint_pattern in actuator.joint_names_expr
}