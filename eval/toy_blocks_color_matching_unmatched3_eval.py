"""No box of its color, three blocks evaluation of Toy Blocks Color Matching, after the test of the same name of the group: three blocks of three
training colors, no box has any of them (the two other training colors and one new color).

A block without a box belongs on the table: at the end it must be in no box and not lifted. The episode is judged when
its 60 s run out, with the other blocks in the boxes of their colors. Positions and light as in the demonstrations. The
colors of episode i are fixed by the seed (``matching.color_case``). Pass this file to rollout.py as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_color_matching.matching import TRAIN_COLOR_SETS
from simulator.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import ToyBlocksColorMatchingEnvCfg


@configclass
class ToyBlocksColorMatchingUnmatched3EvalEnvCfg(ToyBlocksColorMatchingEnvCfg):
    color_sets: list[tuple[str, str, str]] = list(TRAIN_COLOR_SETS)
    color_mode: str = "unmatched_3"


TASK_ID = "Advanced-ToyBlocksColorMatching-Unmatched3-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksColorMatchingUnmatched3EvalEnvCfg"},
)
