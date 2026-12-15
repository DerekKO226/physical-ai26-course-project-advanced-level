"""Evaluation test "Training" (proposal section 6): 3 different training colors per episode.

Run it as in docs/evaluation.md.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from color_matching.tasks.toy_blocks_color_matching.eval_env_cfg import ColorMatchingEvalEnvCfg


@configclass
class InDistributionEvalEnvCfg(ColorMatchingEvalEnvCfg):
    setting: str = "in_distribution"


TASK_ID = "HCIS-ToyBlocksColorMatching-InDistribution-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:InDistributionEvalEnvCfg"},
)
