"""Record demonstrations with the keyboard, for the motions the state machine handles badly.

    python scripts/teleop.py --enable_cameras \\
        --round 1 --repo_id <hf_user>/toy-blocks-color-matching --num_demos 12

Same dataset, same color cases and same success condition as scripts/datagen/generate.py. The key table is
printed at start: B starts control, N saves the episode, R discards it. N does nothing until every block is in the
box of its color. An episode that reaches the 60 s time limit is discarded.
"""

import argparse
import os
import signal
import time
import traceback

from isaaclab.app import AppLauncher

from color_matching.utils.recording_args import add_recording_args

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_recording_args(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch  # noqa: E402

from color_matching.utils.recording import FPS, RecordingSession  # noqa: E402
from simulator.devices import FrankaKeyboard  # noqa: E402


def wait_for_start(keyboard) -> None:
    """After a reset: forget the old hand target and wait for B."""
    keyboard.reset()
    keyboard._started = False
    print("Press B to start the next episode.")


def main():
    interrupted = False
    pressed = None

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    def press(key):
        nonlocal pressed
        pressed = key

    session = RecordingSession(args, method="teleop")
    env = session.env
    signal.signal(signal.SIGINT, stop)
    keyboard = FrankaKeyboard(env)
    keyboard.add_callback("N", lambda: press("N"))
    keyboard.add_callback("R", lambda: press("R"))
    keyboard.display_controls()

    with torch.inference_mode():
        env.reset()
        wait_for_start(keyboard)
        while session.missing and session.saved < (args.num_demos or float("inf")):
            if interrupted or not simulation_app.is_running():
                break
            start = time.time()
            action = keyboard.advance()
            key, pressed = pressed, None
            if key == "N" and not session.success()[0]:
                print("Not saved: not every block is in the box of its color. Press B to continue or R to discard.")
            elif key:
                session.end_episode(torch.tensor([key == "N"], device=env.device))
                wait_for_start(keyboard)
            elif action is None:
                env.sim.render()
            elif env.step(action)[3][0]:
                print("Time limit reached; episode discarded.")
                wait_for_start(keyboard)
            time.sleep(max(0.0, 1 / FPS - (time.time() - start)))
    session.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)  # Isaac Sim can hang on shutdown after an error
    simulation_app.close()
