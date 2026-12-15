"""Ablation of the evaluation test "same_color_2" (see color_matching_same_color_2_eval.py): the same scenes, with a bridge block in every slot.

Run it as in docs/evaluation.md, with this file as --task.
"""

import gymnasium as gym
from isaaclab.utils import configclass

from color_matching.tasks.toy_blocks_color_matching.eval_env_cfg import ColorMatchingEvalEnvCfg


@configclass
class AllBridgeSameColor2EvalEnvCfg(ColorMatchingEvalEnvCfg):
    setting: str = "same_color_2"
    shapes: str = "all_bridge"


TASK_ID = "HCIS-ToyBlocksColorMatching-AllBridge-SameColor2-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:AllBridgeSameColor2EvalEnvCfg"},
)
