"""Evaluation test "Color out of distribution" (proposal section 6): 3 different colors never used in training.

Run it as in docs/evaluation.md.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from color_matching.tasks.toy_blocks_color_matching.eval_env_cfg import ColorMatchingEvalEnvCfg


@configclass
class OodColorEvalEnvCfg(ColorMatchingEvalEnvCfg):
    setting: str = "ood_color"


TASK_ID = "HCIS-ToyBlocksColorMatching-OodColor-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:OodColorEvalEnvCfg"},
)
