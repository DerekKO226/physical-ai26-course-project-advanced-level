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
parser.add_argument("--matcher", type=Path)
parser.add_argument("--space_releases", action="store_true")
parser.add_argument("--reject_threshold", type=float)
parser.add_argument("--mask_rejected_fingers", action="store_true")
opts, sys.argv[1:] = parser.parse_known_args()
sys.path.insert(0, str(Path(os.environ["COURSE_ROOT"]) / "scripts"))
# The course module parses the remaining arguments and launches Isaac Sim.
import rollout as course
import color_matching.tasks
from color_matching.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import in_boxes, lifted
import torch

args = course.args_cli
if opts.setting in ("unmatched_1", "unmatched_3") and opts.front_features and args.eval_rounds == 50:
    args.num_envs = int(os.environ.get("UNMATCHED_ENVS", "10"))
print(f"Running {opts.setting} with {args.num_envs} environment(s)", flush=True)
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
        # The course helper transfers the whole batch before indexing.
        # Give it one view per slot to avoid N redundant camera batch transfers.
        slot = {k: obs[k][env_index:env_index+1] for k in (*self.camera_keys, "joint_pos")}
        task = obs["task_description"]
        slot["task_description"] = task[env_index] if isinstance(task, (list, tuple)) else task
        raw = super()._build_raw_observation(slot, 0)
        if opts.front_features:
            from color_matching.front import locate, features, NAMES
            if self.tick == 0:
                if opts.matcher:
                    from color_matching.matcher import predict
                    self.scene_rgb[env_index] = predict(self.matcher, raw["front"])
                else:
                    self.scene_rgb[env_index] = locate(raw["front"], opts.reject_threshold)
            raw.update(zip(NAMES, features(self.scene_rgb[env_index], self.tick)[0].tolist()))
            # Ablation only: the open fingers during a skipped carry are out of distribution.
            # Use a nominal half-open input for the arm model, without touching simulation state.
            stage, phase = divmod(self.tick, 540)
            if (opts.mask_rejected_fingers and stage < 3 and 190 <= phase < 460
                    and self.scene_rgb[env_index][1][stage] == -1):
                for joint in self.state_joint_names[-2:]:
                    raw[f"{joint}.pos"] = 0.020
        return raw

    def reset(self):
        self.scene_rgb = {}
        self.previous_shift = None
        self.pending = []
        self.tick = 0
        super().reset()

    def _reference_batch(self, obs):
        host = dict(obs)
        for key in (*self.camera_keys, "joint_pos"):
            host[key] = obs[key].cpu()
        return self._collate_observations([
            self._prepare_observation(self._build_raw_observation(host, j))
            for j in range(args.num_envs)
        ])

    def _gpu_batch(self, obs):
        from color_matching.front import features
        state = obs["joint_pos"].float().clone()
        stage, phase = divmod(self.tick, 540)
        extra = []
        for j in range(args.num_envs):
            scene = self.scene_rgb[j]
            extra.append(features(scene, self.tick)[0].tolist())
            if (opts.mask_rejected_fingers and stage < 3 and 190 <= phase < 460
                    and scene[1][stage] == -1):
                state[j, -2:] = 0.020
        task = obs["task_description"]
        raw = {"observation.state": torch.cat((state, state.new_tensor(extra)), dim=1),
               "task": [task]*args.num_envs if isinstance(task, str) else list(task)}
        for key in self.camera_keys:
            image = obs[key]
            if tuple(image.shape[1:]) != (480, 640, 3):
                raise ValueError("Unexpected camera dimensions")
            raw["observation.images."+key] = image.to(torch.uint8).permute(0,3,1,2).float().contiguous()/255
        prepared = self.preprocessor(raw)
        if args.num_envs > 1:
            for key, value in prepared.items():
                if not torch.is_tensor(value) and not isinstance(value, list):
                    prepared[key] = [value] * args.num_envs
        return prepared

    def _batch(self, obs):
        if (not opts.front_features or os.getenv("GPU_PREPROCESS") != "1"
                or getattr(self, "fallback", False)):
            return self._reference_batch(obs)
        reference = None
        if self.tick in (0, 10, 200, 740, 1280):
            reference = self._reference_batch(obs)
        try:
            candidate = self._gpu_batch(obs)
            if reference is not None:
                if candidate.keys() != reference.keys():
                    raise ValueError("Input keys differ")
                for key, value in reference.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(candidate[key], value, rtol=1e-6, atol=1e-7)
                    elif candidate[key] != value:
                        raise ValueError(f"Metadata differs: {key}")
                print(f"GPU batch verified at tick {self.tick}", flush=True)
            return candidate
        except (AssertionError, TypeError, ValueError, KeyError, RuntimeError) as exc:
            self.fallback = True
            print("GPU batch disabled:", str(exc)[:250], flush=True)
            return reference if reference is not None else self._reference_batch(obs)

    def get_action(self, obs):
        if not opts.stride:
            return super().get_action(obs)
        if self.tick % opts.stride == 0:
            if self.previous_shift is not None:
                obs = dict(obs)
                obs["joint_pos"] = obs["joint_pos"].clone()
                obs["joint_pos"][:, :7] -= self.previous_shift.to(obs["joint_pos"])
            batch = self._batch(obs)
            self.pending.append(self.policy.predict_action_chunk(batch))
        action = torch.stack([chunk[:, 0] for chunk in self.pending]).mean(0)
        self.pending = [chunk[:, 1:] for chunk in self.pending if chunk.shape[1] > 1]
        self.tick += 1
        result = self.postprocessor(action)
        if opts.reject_threshold is not None:
            stage = min((self.tick-1)//540, 2)
            for j in range(args.num_envs):
                if self.scene_rgb[j][1][stage] == -1:
                    result[j, 7] = 1.0
        if opts.space_releases:
            from color_matching.spacing import release_offset, shift
            dx = [release_offset(self.scene_rgb[j][1], self.tick-1) for j in range(args.num_envs)]
            self.previous_shift = None
            if any(dx):
                original = result[:, :7].detach().cpu().numpy()
                delta = [shift(q, x)-q if x else q*0 for q,x in zip(original,dx)]
                self.previous_shift = torch.tensor([d.tolist() for d in delta]).to(result)
                result = result.clone()
                result[:, :7] += self.previous_shift
        return result


def main():
    width = args.num_envs
    if width < 1 or args.eval_rounds % width or not 1 <= args.eval_rounds <= 50 or args.seed != 42:
        raise ValueError("Use full batches, seed 42 and 1..50 episodes")
    if args.policy_language_instruction or args.episode_length_s or args.policy_action_horizon:
        raise ValueError("Instruction, episode length and horizon overrides disabled")
    if opts.output.exists():
        raise FileExistsError(opts.output)
    cfg = course.parse_env_cfg(TASK, device=args.device, num_envs=width)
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
        if opts.setting in ("unmatched_1", "unmatched_3"):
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
    if opts.mask_rejected_fingers and opts.reject_threshold is None:
        raise ValueError("Finger masking requires rejection")
    if opts.reject_threshold is not None and (opts.matcher or not opts.front_features
                                               or not 0 < opts.reject_threshold < 2):
        raise ValueError("Threshold requires RGB frontend without learned scorer")
    if opts.space_releases and not opts.front_features:
        raise ValueError("Spacing requires image-derived destinations")
    if opts.front_features and not opts.stride:
        raise ValueError("Feature clock requires a positive stride")
    if opts.matcher:
        if not opts.front_features:
            raise ValueError("Neural scorer requires the 17D policy")
        from color_matching.matcher import network
        policy.matcher = network().eval()
        policy.matcher.load_state_dict(torch.load(opts.matcher, map_location="cpu", weights_only=True))
    matcher_hash = hashlib.sha256(opts.matcher.read_bytes()).hexdigest() if opts.matcher else None
    if not 0 <= opts.stride <= policy.policy.config.chunk_size:
        raise ValueError("Invalid stride")
    digest = hashlib.sha256((json.dumps(manifest(), sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    successes = 0
    with opts.output.open("x") as out, torch.inference_mode():
        for start in range(0, args.eval_rounds, width):
            if start:
                obs, _ = course.reset_rollout_round(env, start)
            assert list(env.plans) == plans[start:start+width]
            factors = course.start_factors(env.scene, cfg, range(width))
            policy.reset()
            metrics.clear()
            finished = [None] * width
            for tick in range(1, env.max_episode_length + 2):
                if not course.simulation_app.is_running():
                    raise RuntimeError("Simulator stopped")
                inp = course.preprocess_obs_dict(obs["policy"], cfg.task_description)
                actions = policy.get_action(inp).to(env.device)
                obs, _, terminated, timed_out, _ = env.step(actions)
                # Isaac auto-resets slots independently. Freeze each first terminal state.
                for j in torch.where(terminated | timed_out)[0].tolist():
                    if finished[j] is not None:
                        continue
                    i = start + j
                    actual = [next((k for k, flag in enumerate(row) if flag), None)
                              for row in metrics["inside"][j].tolist()]
                    targets = target_indices(plans[i])
                    if opts.setting in ("unmatched_1", "unmatched_3"):
                        for k, on_table in enumerate(metrics["table"][j].tolist()):
                            if targets[k] == -1 and on_table:
                                actual[k] = -1
                    success = bool(terminated[j])
                    if success != (actual == targets):
                        raise RuntimeError("Termination and placement audit disagree")
                    finished[j] = dict(episode=i, seed=args.seed, setting=opts.setting,
                        plan=asdict(plans[i]), schedule_sha256=digest, factors=factors[j],
                        actual=actual, targets=targets, success=success, seconds=tick*env.step_dt,
                        stride=opts.stride, num_envs=width, front_features=opts.front_features,
                        matcher_sha256=matcher_hash, space_releases=opts.space_releases,
                        reject_threshold=opts.reject_threshold,
                        mask_rejected_fingers=opts.mask_rejected_fingers,
                        predicted=policy.scene_rgb[j][1] if opts.front_features else None,
                        checkpoint=args.policy_checkpoint_path,
                        instruction=cfg.task_description)
                if all(finished):
                    break
            else:
                raise RuntimeError("Missing timeout")
            for row in finished:
                successes += row["success"]
                print(json.dumps(row), file=out, flush=True)
                print(f"{opts.setting} {successes}/{row['episode']+1} boxes={row['actual']} targets={row['targets']}", flush=True)
            if opts.setting == "id" and start + width - successes > 10:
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
