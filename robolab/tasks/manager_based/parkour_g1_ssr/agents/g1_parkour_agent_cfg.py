"""SSR Tables 6, 8 and 9, with the G1 observation layout."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class SSRAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "robolab.tasks.manager_based.parkour_g1_ssr.agents.learner:SSR"
    advantage_weights: tuple = (1.0, 0.25, 0.2)
    guidance_start_level: int = 5
    support_epsilon: float = 0.03
    gradient_penalty: float = 20.0
    discriminator_decay: float = 1.0e-4
    min_std: float = 0.2


@configclass
class G1ParkourAmpRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "OnPolicyRunner"
    export_policy_func: str = "robolab.tasks.manager_based.parkour_g1_ssr.agents.exporter:export_policy"
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 500
    experiment_name = "g1_23_parkour_ssr"
    wandb_project = "g1_23_parkour_ssr"
    obs_groups = {
        "actor": ["policy", "depth"],
        "critic": ["critic"],
        "discriminator": ["disc"],
        "discriminator_demonstration": ["disc_demo"],
        "foothold": ["geometry"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[1024, 512, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = SSRAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=0.0005,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
