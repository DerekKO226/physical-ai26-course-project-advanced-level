"""Check the task's success condition in the simulator with placements that must pass and must fail.

    python tests/sim/check_success.py --enable_cameras --headless [--shapes all_bridge]

Not a pytest file: it needs Isaac Sim. Exits with status 1 when a case gives the wrong result.
"""

import argparse
import os
import traceback

from isaaclab.app import AppLauncher

from color_matching.layout import BLOCK_SHAPES

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--shapes", choices=sorted(BLOCK_SHAPES), default="mixed", help="Block shape in each slot.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from color_matching.layout import BLOCK_REFERENCE_XY, BLOCKS, BOX_WALL, BOX_XY, BOXES, block_heights  # noqa: E402
from color_matching.planner import EpisodePlan  # noqa: E402
from color_matching.tasks.toy_blocks_color_matching import TASK_IDS  # noqa: E402

TASK_ID = TASK_IDS[args.shapes]
BLOCK_HEIGHT = block_heights(args.shapes)
LEFT, CENTER, RIGHT = BOXES
DIFFERENT = ("red", "blue", "green")
BOX_COLORS = ("red", "blue", "green")

# name, block colors, (box or None for the table, dx, dy, dz) of each block, expected success
CASES = [
    ("every block in its box", DIFFERENT, [(LEFT, 0, 0, 0), (CENTER, 0, 0, 0), (RIGHT, 0, 0, 0)], True),
    ("two blocks swapped", DIFFERENT, [(CENTER, 0, 0, 0), (LEFT, 0, 0, 0), (RIGHT, 0, 0, 0)], False),
    ("one block still on the table", DIFFERENT, [(LEFT, 0, 0, 0), (CENTER, 0, 0, 0), (None, 0, 0, 0)], False),
    ("one block held above the rim", DIFFERENT, [(LEFT, 0, 0, 0), (CENTER, 0, 0, 0), (RIGHT, 0, 0, 0.12)], False),
    ("two blocks share a color", ("red", "red", "green"), [(LEFT, 0.05, 0, 0), (LEFT, -0.05, 0, 0), (RIGHT, 0, 0, 0)], True),
    ("three blocks share a color", ("blue",) * 3, [(CENTER, 0.05, -0.03, 0), (CENTER, -0.05, 0.02, 0), (CENTER, 0.05, 0.03, 0)], True),
    ("one color, one block in another box", ("blue",) * 3, [(CENTER, 0.05, 0, 0), (CENTER, -0.05, 0, 0), (LEFT, 0, 0, 0)], False),
]


class FixedPlan:
    """Stands in for the planner: always the plan of the case being checked."""

    plan = None

    def next(self) -> EpisodePlan:
        return self.plan

    def retry(self, plan) -> None:
        pass


def main() -> bool:
    cfg = parse_env_cfg(TASK_ID, device=args.device, num_envs=1)
    cfg.use_teleop_device("keyboard")
    cfg.recorders = None
    success = cfg.terminations.success
    cfg.terminations.success = None
    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    env.planner = FixedPlan()
    hold = torch.cat([env.scene["robot"].data.default_joint_pos[:, :7], torch.ones(1, 1, device=env.device)], dim=-1)
    passed = True
    with torch.inference_mode():
        for name, colors, places, expected in CASES:
            env.planner.plan = EpisodePlan(colors, BOX_COLORS, tuple(BLOCK_REFERENCE_XY[b] for b in BLOCKS))
            env.reset()
            for block, (box, dx, dy, dz) in zip(BLOCKS, places):
                if box is None:
                    continue
                x, y = BOX_XY[box]
                state = env.scene[block].data.default_root_state.clone()
                state[0, :3] = torch.tensor([x + dx, y + dy, BOX_WALL + BLOCK_HEIGHT[block] / 2 + 0.002 + dz])
                env.scene[block].write_root_state_to_sim(state)
            # A lifted block is judged at once, the others after they have settled.
            for _ in range(1 if any(p[3] for p in places) else 60):
                env.step(hold)
            result = bool(success.func(env, **success.params)[0])
            passed &= result == expected
            print(f"{'ok  ' if result == expected else 'FAIL'} {name}: success={result}")
    env.close()
    return passed


if __name__ == "__main__":
    try:
        ok = main()
    except Exception:
        traceback.print_exc()
        ok = False
    print("All cases correct" if ok else "Some cases are WRONG", flush=True)
    os._exit(0 if ok else 1)  # Isaac Sim's own shutdown would hide the exit status
