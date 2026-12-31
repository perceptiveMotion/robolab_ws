import gymnasium as gym

from . import agents

gym.register(
    id="G1_23DoF-Parkour-SSR",
    entry_point="robolab.tasks.manager_based.parkour_g1_ssr.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_env_cfg:G1ParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourAmpRunnerCfg",
    },
)

gym.register(
    id="G1_23DoF-Parkour-SSR-Play",
    entry_point="robolab.tasks.manager_based.parkour_g1_ssr.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_env_cfg:G1ParkourEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourAmpRunnerCfg",
    },
)
