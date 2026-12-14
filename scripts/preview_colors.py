"""Save camera images of every color, to confirm before collection that the colors are easy to tell apart.

    python scripts/preview_colors.py --enable_cameras --headless

Writes outputs/preview/<light>_<colors>_<camera>.png for the corners of the recorded light range. The colors
are the RGB values in color_matching/layout.py.
"""

import argparse
import os
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from PIL import Image  # noqa: E402

import color_matching.tasks  # noqa: E402, F401
from color_matching.layout import BLOCK_REFERENCE_XY, BLOCKS  # noqa: E402
from color_matching.planner import EpisodePlan  # noqa: E402
from simulator.utils.scene_factors import env_prims  # noqa: E402

TASK_ID = "HCIS-ToyBlocksColorMatching-SingleArm-v0"
COLOR_SETS = [("red", "orange", "pink"), ("yellow", "green", "cyan"), ("blue", "purple", "brown"), ("white", "pink", "yellow")]
LIGHTS = [(i, t) for i in (4500.0, 5500.0) for t in (5300.0, 5900.0)]
OUTPUT = Path("outputs/preview")


class FixedPlans:
    """Stands in for the planner: the color sets above, one after the other, at the reference positions."""

    def __init__(self):
        self._sets = iter(COLOR_SETS)

    def next(self) -> EpisodePlan:
        colors = next(self._sets)
        return EpisodePlan(colors, colors[::-1], tuple(BLOCK_REFERENCE_XY[b] for b in BLOCKS))

    def retry(self, plan) -> None:
        pass


def main():
    cfg = parse_env_cfg(TASK_ID, device=args.device, num_envs=1)
    cfg.use_teleop_device("keyboard")
    cfg.recorders = None
    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    env.planner = FixedPlans()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for colors in COLOR_SETS:
            env.reset()
            robot = env.scene["robot"]
            hold = torch.cat([robot.data.default_joint_pos[:, :7], torch.ones(1, 1, device=env.device)], dim=-1)
            light = env_prims(env.scene, "light", [0])[0]
            for intensity, temperature in LIGHTS:
                light.GetAttribute("inputs:intensity").Set(intensity)
                light.GetAttribute("inputs:colorTemperature").Set(temperature)
                for _ in range(20):
                    obs = env.step(hold)[0]["policy"]
                for camera in ("front", "wrist"):
                    name = f"{intensity:.0f}_{temperature:.0f}K_{'-'.join(colors)}_{camera}.png"
                    Image.fromarray(obs[camera][0].cpu().numpy()).save(OUTPUT / name)
    print(f"Images written to {OUTPUT}/")
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)  # Isaac Sim can hang on shutdown after an error
    simulation_app.close()
