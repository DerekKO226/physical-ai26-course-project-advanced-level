"""What the state machine and the keyboard script share: the recording environment and its progress."""

from __future__ import annotations

import time

import gymnasium as gym
import torch
from isaaclab.managers import DatasetExportMode
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
from leisaac.enhance.managers import EnhanceDatasetExportMode
from lerobot.utils.constants import HF_LEROBOT_HOME

import color_matching.tasks  # noqa: F401
from color_matching.planner import EPISODES_PER_CASE, CollectionPlanner, append_log, count_methods, read_recorded_episodes
from simulator.utils.lerobot_recorder import LeRobotRecorderManager

TASK_ID = "HCIS-ToyBlocksColorMatching-SingleArm-v0"
FPS = 60


class RecordingSession:
    """The task environment, recording the episodes that a collection round still misses.

    With a ``repo_id`` the dataset is created, or continued when it exists. Without one nothing is saved.
    """

    def __init__(self, args, method: str):
        self.method, self.round = method, args.round
        self.seed = args.seed if args.seed is not None else int(time.time())
        self.root = HF_LEROBOT_HOME / args.repo_id if args.repo_id else None
        resume = self.root is not None and self.root.exists()
        recorded = read_recorded_episodes(self.root) if resume else []

        cfg = parse_env_cfg(TASK_ID, device=args.device, num_envs=getattr(args, "num_envs", 1))
        cfg.use_teleop_device("keyboard")  # the joint-position action space shared with rollout
        cfg.seed = self.seed
        self._success = cfg.terminations.success
        # An episode ends when the script ends it; the recorder saves the envs whose success term is True then.
        cfg.terminations.success = DoneTerm(func=lambda env: env.save_episode)
        if self.root is None:
            cfg.recorders = None
        else:
            cfg.recorders.dataset_export_mode = (
                EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME if resume else DatasetExportMode.EXPORT_SUCCEEDED_ONLY
            )
            cfg.recorders.dataset_export_dir_path = str(self.root.parent)
        self.env = gym.make(TASK_ID, cfg=cfg).unwrapped
        if self.root is not None:
            del self.env.recorder_manager
            self.env.recorder_manager = LeRobotRecorderManager(cfg.recorders, LeRobotDatasetCfg(repo_id=args.repo_id, fps=FPS), self.env)
            # Write the camera frames in the background; otherwise saving PNGs takes most of the recording time.
            dataset = self.env.recorder_manager._dataset_file_handler._lerobot_dataset
            dataset.start_image_writer(num_threads=8)
            if args.round == 3:
                # Thread writer uses queue.Queue. Block producers before a slow
                # filesystem can accumulate several episodes of raw RGB in RAM.
                queue = dataset.image_writer.queue
                with queue.mutex:
                    queue.maxsize = 128

        self.env.planner = CollectionPlanner(self.seed, EPISODES_PER_CASE[args.round], recorded)
        if getattr(args, "shared_box_training", False):
            from color_matching.planner import SharedBoxPlanner
            if args.repo_id != "local/repeated24" or method != "state_machine":
                raise ValueError("Use a dedicated local/repeated24 state-machine dataset")
            self.env.planner = SharedBoxPlanner(self.seed, recorded)
            self.env.shared_box_training = True
        self.total = len(recorded)
        self.saved = 0
        self.started = time.monotonic()
        methods = "".join(f", {n} by {method}" for method, n in count_methods(self.root).items()) if resume else ""
        print(f"Round {args.round}: {self.total} episode(s) recorded{methods}; {self.env.planner.remaining} to go (seed {self.seed})")

    def success(self) -> torch.Tensor:
        """(num_envs,) bool: the task's own success condition, now."""
        return self._success.func(self.env, **self._success.params)

    def end_episode(self, save: torch.Tensor) -> None:
        """Save the envs in ``save`` (unless the round has enough of their case), then reset every env."""
        env = self.env
        needed = torch.tensor([plan.needed for plan in env.plans], device=env.device)
        env.save_episode[:] = save & needed
        count = int(env.save_episode.sum())
        env.termination_manager.compute()
        env.reset()
        env.save_episode[:] = False
        for _ in range(count if self.root is not None else 0):
            append_log(self.root, self.total, self.method, self.round, self.seed)
            self.total += 1
        self.saved += count
        print(f"Saved {count}/{env.num_envs}; {self.saved} this session, {self.missing} to go")
        if self.saved and self.round == 3:
            seconds = (time.monotonic() - self.started) / self.saved
            print(f"Mean {seconds:.1f} s/demo, estimated remaining {self.missing * seconds / 3600:.2f} h")

    @property
    def missing(self) -> int:
        """Episodes the round still misses, counting the ones being attempted now."""
        return self.env.planner.remaining + sum(plan.needed for plan in self.env.plans)

    def close(self) -> None:
        if self.root is not None:
            self.env.recorder_manager.finalize()
        self.env.close()
