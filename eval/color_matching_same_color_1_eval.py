"""Evaluation test "Same color: 1 color" (proposal section 6): 1 training color shared by all three blocks.

Run it as in docs/evaluation.md.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from color_matching.tasks.toy_blocks_color_matching.eval_env_cfg import ColorMatchingEvalEnvCfg


@configclass
class SameColor1EvalEnvCfg(ColorMatchingEvalEnvCfg):
    setting: str = "same_color_1"


TASK_ID = "HCIS-ToyBlocksColorMatching-SameColor1-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:SameColor1EvalEnvCfg"},
)
