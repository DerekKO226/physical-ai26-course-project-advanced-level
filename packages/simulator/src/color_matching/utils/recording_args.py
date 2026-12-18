"""Options shared by the recording scripts. Importable before Isaac Sim starts."""

from color_matching.planner import EPISODES_PER_CASE


def add_recording_args(parser) -> None:
    parser.add_argument("--shared_box_training", action="store_true", help="Separate 24-episode repeated-color training pilot")
    parser.add_argument("--repo_id", help="<hf_user>/<name>: dataset to create or continue. Without it nothing is saved.")
    parser.add_argument("--round", type=int, choices=sorted(EPISODES_PER_CASE), default=1, help="1: 120. 2: 180. 3: 360, start a fresh dataset for all box orders.")
    parser.add_argument("--num_demos", type=int, help="Stop after saving this many episodes (default: when the round is complete).")
    parser.add_argument("--seed", type=int, help="Seed of the colors, positions and light (default: the current time).")
