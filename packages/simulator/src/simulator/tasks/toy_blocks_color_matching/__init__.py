import gymnasium as gym


gym.register(
    id="HCIS-ToyBlocksColorMatching-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_color_matching_env_cfg:ToyBlocksColorMatchingEnvCfg",
    },
)

# Demonstrations that leave blocks without a box of their color on the table (matching.py, mode "skip"); 4 envs.
gym.register(
    id="HCIS-ToyBlocksColorMatching-Skip-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_color_matching_env_cfg:ToyBlocksColorMatchingSkipEnvCfg",
    },
)
