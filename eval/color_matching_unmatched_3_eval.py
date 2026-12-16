"""Evaluation test "Unmatched: 3 blocks": 3 different training colors; the boxes have the 2 other training colors
and 1 OOD color, so no block has a box and every block belongs on the table.

Run it as in docs/evaluation.md.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from color_matching.tasks.toy_blocks_color_matching.eval_env_cfg import ColorMatchingEvalEnvCfg


@configclass
class Unmatched3EvalEnvCfg(ColorMatchingEvalEnvCfg):
    setting: str = "unmatched_3"


TASK_ID = "HCIS-ToyBlocksColorMatching-Unmatched3-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:Unmatched3EvalEnvCfg"},
)
