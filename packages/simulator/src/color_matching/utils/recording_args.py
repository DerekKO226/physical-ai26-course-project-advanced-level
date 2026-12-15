"""Options shared by the recording scripts. Importable before Isaac Sim starts."""

from color_matching.layout import BLOCK_SHAPES
from color_matching.planner import EPISODES_PER_CASE


def add_recording_args(parser) -> None:
    parser.add_argument("--repo_id", help="<hf_user>/<name>: dataset to create or continue. Without it nothing is saved.")
    parser.add_argument("--round", type=int, choices=sorted(EPISODES_PER_CASE), default=1, help="1: 2 episodes per case (120). 2: one more per case (180).")
    parser.add_argument("--num_demos", type=int, help="Stop after saving this many episodes (default: when the round is complete).")
    parser.add_argument("--seed", type=int, help="Seed of the colors, positions and light (default: the current time).")
    parser.add_argument(
        "--shapes", choices=sorted(BLOCK_SHAPES), default="mixed",
        help="Block shape in each slot. mixed: the task (bridge, cylinder, triangle). all_bridge: the ablation.",
    )
    parser.add_argument(
        "--replay_from",
        help="LeRobot dataset directory whose scenes (colors, positions, light) to repeat episode by episode, "
        "instead of planning new ones. Continues after the episodes already in --repo_id. Needs --num_envs 1.",
    )
