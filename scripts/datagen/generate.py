"""Record demonstrations with the state machine until the collection round is complete.

    python scripts/datagen/generate.py --enable_cameras --headless \\
        --round 1 --repo_id <hf_user>/toy-blocks-color-matching

Run it again with the same --repo_id to continue. A failed attempt is not saved; its color case is
tried again later with new positions. Ctrl+C stops after closing the dataset.

The ablation with a bridge block in every slot repeats the scenes of the task's dataset episode by episode:

    python scripts/datagen/generate.py --enable_cameras --headless --round 1 --shapes all_bridge \\
        --replay_from datasets/<hf_user>/toy-blocks-color-matching --repo_id <hf_user>/toy-blocks-color-matching-all-bridge

There a failed attempt is tried again with the same scene, at most 3 times.
"""

import argparse
import os
import signal
import traceback

from isaaclab.app import AppLauncher

from color_matching.utils.recording_args import add_recording_args

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_recording_args(parser)
parser.add_argument("--num_envs", type=int, default=1, help="Environments that record in parallel.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch  # noqa: E402

from color_matching.datagen.state_machine.toy_blocks_color_matching import ToyBlocksColorMatchingStateMachine  # noqa: E402
from color_matching.utils.recording import RecordingSession  # noqa: E402


def main():
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    session = RecordingSession(args, method="state_machine")
    env = session.env
    signal.signal(signal.SIGINT, stop)
    machine = ToyBlocksColorMatchingStateMachine()
    with torch.inference_mode():
        machine.setup(env)
        env.reset()
        machine.reset()
        while session.missing and session.saved < (args.num_demos or float("inf")):
            while not machine.is_episode_done and not interrupted:
                env.step(machine.get_action(env))
                machine.advance()
            if interrupted or not simulation_app.is_running():
                break
            session.end_episode(session.success())
            machine.reset()
    session.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)  # Isaac Sim can hang on shutdown after an error
    simulation_app.close()
