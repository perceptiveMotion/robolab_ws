# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Standalone G1 depth/MoE PPO/AMP configuration for RSL-RL 5.5.1."""

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from robolab.tasks.manager_based.parkour_g1.mdp.symmetry import g1


@configclass
class G1AmpCfg:
    """LSGAN discriminator optimization and replay settings."""

    disc_obs_buffer_size: int = 1000
    grad_penalty_scale: float = 10.0
    disc_trunk_weight_decay: float = 1.0e-4
    disc_linear_weight_decay: float = 1.0e-2
    disc_learning_rate: float = 1.0e-5
    disc_max_grad_norm: float = 1.0

    @configclass
    class DiscriminatorCfg:
        hidden_dims: list[int] = MISSING
        activation: str = "elu"
        style_reward_scale: float = 1.0
        task_style_lerp: float = 0.0

    amp_discriminator: DiscriminatorCfg = DiscriminatorCfg()
    loss_type: Literal["LSGAN"] = "LSGAN"


@configclass
class G1PpoAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "rsl_rl.algorithms.ppo_amp:PPOAMP"
    amp_cfg: G1AmpCfg = G1AmpCfg()
    use_mixed_precision: bool = True


@configclass
class G1EncoderMoEModelCfg(RslRlMLPModelCfg):
    class_name: str = "rsl_rl.models.encoder_model:EncoderMoEModel"
    num_moe_experts: int = 4
    moe_gate_hidden_dims: list[int] = []
    hidden_dims: list[int] = [256, 128, 64]
    obs_normalization: bool = True
    activation: str = "elu"
    encoder_obs_groups: list[str] = ["depth"]
    encoder_cfg: dict = {
        "channels": [16, 32, 64],
        "kernel_sizes": [3, 3, 3],
        "strides": [1, 2, 1],
        "hidden_sizes": [256],
        "output_size": 256,
        "paddings": [1, 1, 1],
        "nonlinearity": "ReLU",
        "use_maxpool": True,
        "last_activation": "ReLU",
        "input_dtype": "uint8",
        "input_range": (0.0, 255.0),
    }


@configclass
class RslRlSymmetryCfg(RslRlSymmetryCfg):
    reuse_actor_mean: bool = True


@configclass
class G1ParkourAmpRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "OnPolicyRunner"
    export_policy_func: str = "robolab.tasks.manager_based.parkour_g1.agents.exporter:export_policy"
    num_steps_per_env = 24
    compact_depth_history = True
    depth_history_offsets = (35, 30, 25, 20, 15, 10, 5, 0)
    max_iterations = 30000
    save_interval = 1000
    experiment_name = "g1_23_parkour"
    wandb_project = "g1_23_parkour"
    obs_groups = {
        "actor": ["policy", "depth"],
        "critic": ["critic"],
        "discriminator": ["disc"],
        "discriminator_demonstration": ["disc_demo"],
    }
    actor = G1EncoderMoEModelCfg(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log")
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = G1PpoAmpAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=g1.compute_symmetric_states,
        ),
        amp_cfg=G1AmpCfg(
            disc_obs_buffer_size=100,
            grad_penalty_scale=5.0,
            disc_trunk_weight_decay=1.0e-4,
            disc_linear_weight_decay=1.0e-2,
            disc_learning_rate=1.0e-4,
            disc_max_grad_norm=1.0,
            amp_discriminator=G1AmpCfg.DiscriminatorCfg(
                hidden_dims=[512, 256],
                activation="ReLU",
                style_reward_scale=2.0,
                task_style_lerp=0.3,
            ),
            loss_type="LSGAN",
        ),
    )
