"""Run the state machine in an evaluation test, the way rollout runs a policy, and check the outcome log.

    python tests/sim/check_eval_settings.py --enable_cameras --headless --task eval/color_matching_same_color_1_eval.py

Not a pytest file: it needs Isaac Sim, and one test per run. Episodes get counted ids as in rollout, the
success term ends them, and the result of every episode is compared with its line in the outcome log
(status, start positions, light). Saves the first front image of every episode to outputs/eval_check/.
Exits with status 1 when they disagree.
"""

import argparse
import json
import os
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True, help="An eval file in eval/.")
parser.add_argument("--episodes", type=int, default=4)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--episode_length_s", type=float, default=30.0, help="Shorter than the graded 60 s, to save time.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from color_matching.datagen.state_machine.toy_blocks_color_matching import ToyBlocksColorMatchingStateMachine  # noqa: E402
from simulator.tasks.external import resolve_task  # noqa: E402
from simulator.utils.rollout_log import start_factors  # noqa: E402


def main() -> bool:
    task_id = resolve_task(args.task)
    cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
    cfg.use_joint_position_actions()  # as rollout
    cfg.seed = 42
    cfg.episode_length_s = args.episode_length_s
    cfg.recorders = None
    env = gym.make(task_id, cfg=cfg).unwrapped
    log = env.termination_manager.get_term_cfg("outcome_log").func.path
    machine = ToyBlocksColorMatchingStateMachine()
    results, factors, images = {}, {}, []
    with torch.inference_mode():
        machine.setup(env)
        for start in range(0, args.episodes, env.num_envs):
            env._rollout_episode_ids = [start + i for i in range(env.num_envs)]  # what rollout's reset does
            env._rollout_explicit_reset = True
            env.reset()
            env._rollout_explicit_reset = False
            batch = range(min(env.num_envs, args.episodes - start))
            for i, f in zip(batch, start_factors(env.scene, cfg, batch)):
                factors[start + i] = f
            images.append(env.scene["front"].data.output["rgb"][: len(batch), ..., :3].permute(0, 3, 1, 2) / 255)
            machine.reset()
            done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            success = torch.zeros_like(done)
            hold = None
            while not done[: len(batch)].all():
                if machine.is_episode_done:  # keep the last targets until the episode times out
                    action = hold
                else:
                    action = hold = machine.get_action(env)
                    machine.advance()
                _, _, terminated, truncated, _ = env.step(action)
                success |= terminated & ~done
                done |= terminated | truncated
            for i in batch:
                results[start + i] = "succeeded" if success[i] else "failed"
    env.close()

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    logged = {r["episode"]: r for r in lines[1:]}
    ok = lines[0]["setting"] == cfg.setting and set(logged) >= set(results)
    for episode, status in sorted(results.items()):
        record = logged.get(episode)
        same = record is not None and record["status"] == status
        for name, pos in factors[episode]["object_position"].items():
            same &= record is not None and all(abs(a - b) < 2e-3 for a, b in zip(pos, record["factors"]["object_position"][name]))
        same &= record is not None and record["factors"]["lighting"] == factors[episode]["lighting"]
        ok &= same
        detail = f"{record['factors']['object_color']} {record['outcome']} {record['time_s']}" if record else "not logged"
        print(f"{'ok  ' if same else 'FAIL'} episode {episode}: {status}; {detail}")
    os.makedirs("outputs/eval_check", exist_ok=True)
    image = f"outputs/eval_check/{cfg.setting}.png"
    save_image(torch.cat(images)[: args.episodes], image, nrow=4)
    print(f"log {log}, first frames {image}")
    return ok


if __name__ == "__main__":
    try:
        ok = main()
    except Exception:
        traceback.print_exc()
        ok = False
    print("Outcome log agrees" if ok else "Outcome log DISAGREES", flush=True)
    os._exit(0 if ok else 1)  # Isaac Sim's own shutdown would hide the exit status
