"""Ablation of the evaluation test "in_distribution" (see color_matching_in_distribution_eval.py): the same scenes, with a bridge block in every slot.

Run it as in docs/evaluation.md, with this file as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from color_matching.tasks.toy_blocks_color_matching.eval_env_cfg import ColorMatchingEvalEnvCfg


@configclass
class AllBridgeInDistributionEvalEnvCfg(ColorMatchingEvalEnvCfg):
    setting: str = "in_distribution"
    shapes: str = "all_bridge"


TASK_ID = "HCIS-ToyBlocksColorMatching-AllBridge-InDistribution-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:AllBridgeInDistributionEvalEnvCfg"},
)
