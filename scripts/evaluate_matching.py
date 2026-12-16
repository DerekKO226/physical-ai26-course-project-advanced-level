"""Reuse the course rollout loader with a fixed per-episode color schedule.

Example: python scripts/evaluate_matching.py --setting id --output outputs/id.jsonl
    --policy_type=lerobot-smolvla --policy_checkpoint_path=... --device cuda
    --num_envs 1 --headless --enable_cameras --eval_rounds 50 --seed 42
"""
import argparse
import hashlib
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from color_matching.matching_schedule import SETTINGS, scenes, manifest, target_indices
from color_matching.layout import BLOCKS, BOXES, BOX_SIZE, BOX_WALL

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--setting", choices=SETTINGS, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--stride", type=int, default=10)
parser.add_argument("--front_features", action="store_true")
opts, sys.argv[1:] = parser.parse_known_args()
sys.path.insert(0, str(Path(os.environ["COURSE_ROOT"]) / "scripts"))
# The course module parses the remaining arguments and launches Isaac Sim.
import rollout as course
import color_matching.tasks
from color_matching.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import in_boxes, lifted
import torch

args = course.args_cli
import importlib.util
spec = importlib.util.spec_from_file_location("matching_eval_task", str(Path(__file__).resolve().parents[1] / "eval" /
                         f"color_matching_{SETTINGS[opts.setting]}_eval.py"))
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
TASK = module.TASK_ID


class TemporalPolicy(course.LeRobotSyncPolicy):
    def _build_lerobot_features(self, camera_infos):
        result = super()._build_lerobot_features(camera_infos)
        if opts.front_features:
            from color_matching.front import NAMES
            state = result["observation.state"]
            state["names"].extend(NAMES)
            state["shape"] = (len(state["names"]),)
        return result

    def _build_raw_observation(self, obs, env_index):
        raw = super()._build_raw_observation(obs, env_index)
        if opts.front_features:
            from color_matching.front import locate, features, NAMES
            if self.tick == 0:
                self.scene_rgb = locate(raw["front"])
            raw.update(zip(NAMES, features(self.scene_rgb, self.tick)[0].tolist()))
        return raw

    def reset(self):
        self.pending = []
        self.tick = 0
        super().reset()

    def get_action(self, obs):
        if not opts.stride:
            return super().get_action(obs)
        if self.tick % opts.stride == 0:
            raw = self._build_raw_observation(obs, 0)
            batch = self._collate_observations([self._prepare_observation(raw)])
            self.pending.append(self.policy.predict_action_chunk(batch))
        action = torch.stack([chunk[:, 0] for chunk in self.pending]).mean(0)
        self.pending = [chunk[:, 1:] for chunk in self.pending if chunk.shape[1] > 1]
        self.tick += 1
        return self.postprocessor(action)


def main():
    if args.num_envs != 1 or not 1 <= args.eval_rounds <= 50 or args.seed != 42:
        raise ValueError("Use a single environment, seed 42 and 1..50 episodes")
    if args.policy_language_instruction or args.episode_length_s or args.policy_action_horizon:
        raise ValueError("Instruction, episode length and horizon overrides disabled")
    if opts.output.exists():
        raise FileExistsError(opts.output)
    cfg = course.parse_env_cfg(TASK, device=args.device, num_envs=1)
    cfg.use_joint_position_actions()
    cfg.recorders = None
    cfg.seed = args.seed
    assert cfg.episode_length_s == 60
    plans = scenes(opts.setting, args.seed)
    # Observe geometry inside the success callback, before Isaac Lab auto-resets.
    # Always return the original success predicate unchanged.
    original = cfg.terminations.success.func
    metrics = {}

    def observed(env, margin: float):
        result = original(env, margin=margin)
        blocks = torch.stack([env.scene[b].data.root_pos_w for b in BLOCKS], dim=1)
        boxes = torch.stack([env.scene[b].data.root_pos_w for b in BOXES], dim=1)
        delta = blocks[:, :, None] - boxes[:, None]
        inside = (delta[..., 0].abs() < BOX_SIZE[0]/2 - BOX_WALL - margin)
        inside &= delta[..., 1].abs() < BOX_SIZE[1]/2 - BOX_WALL - margin
        inside &= (delta[..., 2] > BOX_WALL) & (delta[..., 2] < BOX_SIZE[2])
        metrics["inside"] = inside
        if opts.setting == "unmatched_1":
            metrics["table"] = ~in_boxes(env).any(dim=2) & ~lifted(env)
        return result

    cfg.terminations.success.func = observed
    env = course.gym.make(TASK, cfg=cfg).unwrapped
    for _ in range(20):
        course.simulation_app.update()
    with torch.inference_mode():
        obs, _ = course.reset_rollout_round(env, 0)
    camera_infos = course.get_camera_infos(env, obs["policy"])
    assert set(camera_infos) == {"front", "wrist"}
    policy = TemporalPolicy(course.get_policy_type(args.policy_type), args.policy_checkpoint_path,
                            camera_infos, None, args.device)
    if opts.front_features and not opts.stride:
        raise ValueError("Feature clock requires a positive stride")
    if not 0 <= opts.stride <= policy.policy.config.chunk_size:
        raise ValueError("Invalid stride")
    digest = hashlib.sha256((json.dumps(manifest(), sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    successes = 0
    with opts.output.open("x") as out, torch.inference_mode():
        for i in range(args.eval_rounds):
            if i:
                obs, _ = course.reset_rollout_round(env, i)
            assert env.plans[0] == plans[i]
            factors = course.start_factors(env.scene, cfg, [0])[0]
            policy.reset()
            metrics.clear()
            for tick in range(1, env.max_episode_length + 2):
                if not course.simulation_app.is_running():
                    raise RuntimeError("Simulator stopped")
                inp = course.preprocess_obs_dict(obs["policy"], cfg.task_description)
                actions = policy.get_action(inp).to(env.device)
                obs, _, terminated, timed_out, _ = env.step(actions)
                if bool((terminated | timed_out)[0]):
                    break
            else:
                raise RuntimeError("Missing timeout")
            actual = [next((j for j, flag in enumerate(row) if flag), None)
                      for row in metrics["inside"][0].tolist()]
            targets = target_indices(plans[i])
            if opts.setting == "unmatched_1":
                for j, on_table in enumerate(metrics["table"][0].tolist()):
                    if targets[j] == -1 and on_table:
                        actual[j] = -1
            success = bool(terminated[0])
            if success != (actual == targets):
                raise RuntimeError("Termination and placement audit disagree")
            successes += success
            row = dict(episode=i, seed=args.seed, setting=opts.setting, plan=asdict(plans[i]),
                       schedule_sha256=digest, factors=factors, actual=actual, targets=targets,
                       success=success, seconds=tick*env.step_dt, stride=opts.stride,
                       front_features=opts.front_features,
                       checkpoint=args.policy_checkpoint_path, instruction=cfg.task_description)
            print(json.dumps(row), file=out, flush=True)
            print(f"{opts.setting} {successes}/{i+1} boxes={actual} targets={targets}", flush=True)
            if opts.setting == "id" and i + 1 - successes > 10:
                print("ID gate unreachable, ending this exploratory run.", flush=True)
                break
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
    course.simulation_app.close()
