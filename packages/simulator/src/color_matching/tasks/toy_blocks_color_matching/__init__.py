import gymnasium as gym

TASK_IDS = {
    "mixed": "HCIS-ToyBlocksColorMatching-SingleArm-v0",
    "all_bridge": "HCIS-ToyBlocksColorMatching-AllBridge-SingleArm-v0",
}
"""The task's environment per shape set (``layout.BLOCK_SHAPES``)."""

gym.register(
    id="HCIS-ToyBlocksColorMatching-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_color_matching_env_cfg:ToyBlocksColorMatchingEnvCfg",
    },
)

gym.register(
    id="HCIS-ToyBlocksColorMatching-AllBridge-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_color_matching_env_cfg:ToyBlocksColorMatchingAllBridgeEnvCfg",
    },
)
