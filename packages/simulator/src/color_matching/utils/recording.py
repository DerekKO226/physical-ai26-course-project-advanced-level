"""What the state machine and the keyboard script share: the recording environment and its progress."""

from __future__ import annotations

import time
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.managers import DatasetExportMode
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
from leisaac.enhance.managers import EnhanceDatasetExportMode
from lerobot.utils.constants import HF_LEROBOT_HOME

from color_matching.tasks.toy_blocks_color_matching import TASK_IDS
from color_matching.planner import (
    CASES,
    EPISODES_PER_CASE,
    CollectionPlanner,
    ReplayPlanner,
    append_log,
    count_methods,
    read_episode_plans,
    read_recorded_episodes,
)
from simulator.utils.lerobot_recorder import LeRobotRecorderManager

FPS = 60


class RecordingSession:
    """The task environment, recording the episodes that a collection round still misses.

    With a ``repo_id`` the dataset is created, or continued when it exists. Without one nothing is saved.
    With ``replay_from`` the scenes are those of that dataset, in its episode order, and the light comes from
    them instead of the randomization.
    """

    def __init__(self, args, method: str):
        self.method, self.round = method, args.round
        self.shapes, replay_from = args.shapes, args.replay_from
        if replay_from and getattr(args, "num_envs", 1) != 1:
            raise SystemExit("--replay_from needs --num_envs 1: parallel envs would save the scenes out of order")
        self.seed = args.seed if args.seed is not None else int(time.time())
        self.root = HF_LEROBOT_HOME / args.repo_id if args.repo_id else None
        resume = self.root is not None and self.root.exists()
        recorded = read_recorded_episodes(self.root) if resume else []

        task_id = TASK_IDS[self.shapes]
        cfg = parse_env_cfg(task_id, device=args.device, num_envs=getattr(args, "num_envs", 1))
        cfg.use_teleop_device("keyboard")  # the joint-position action space shared with rollout
        cfg.seed = self.seed
        self._success = cfg.terminations.success
        # An episode ends when the script ends it; the recorder saves the envs whose success term is True then.
        cfg.terminations.success = DoneTerm(func=lambda env: env.save_episode)
        if replay_from:
            cfg.events.light_conditions = None  # apply_plan sets the light of the source episode
        if self.root is None:
            cfg.recorders = None
        else:
            cfg.recorders.dataset_export_mode = (
                EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME if resume else DatasetExportMode.EXPORT_SUCCEEDED_ONLY
            )
            cfg.recorders.dataset_export_dir_path = str(self.root.parent)
        self.env = gym.make(task_id, cfg=cfg).unwrapped
        if self.root is not None:
            del self.env.recorder_manager
            self.env.recorder_manager = LeRobotRecorderManager(cfg.recorders, LeRobotDatasetCfg(repo_id=args.repo_id, fps=FPS), self.env)
            # Write the camera frames in the background; otherwise saving PNGs takes most of the recording time.
            self.env.recorder_manager._dataset_file_handler._lerobot_dataset.start_image_writer(num_threads=8)

        if replay_from:
            source = read_episode_plans(Path(replay_from))
            # The source's first episodes, as many as the round has: 120 for round 1, 180 for round 2.
            self.env.planner = ReplayPlanner(source[: len(CASES) * EPISODES_PER_CASE[args.round]], start=len(recorded))
        else:
            self.env.planner = CollectionPlanner(self.seed, EPISODES_PER_CASE[args.round], recorded)
        self.total = len(recorded)
        self.saved = 0
        methods = "".join(f", {n} by {method}" for method, n in count_methods(self.root).items()) if resume else ""
        source = f", replaying {replay_from}" if replay_from else ""
        print(
            f"Round {args.round}, shapes {self.shapes}{source}: {self.total} episode(s) recorded{methods}; "
            f"{self.env.planner.remaining} to go (seed {self.seed})"
        )

    def success(self) -> torch.Tensor:
        """(num_envs,) bool: the task's own success condition, now."""
        return self._success.func(self.env, **self._success.params)

    def end_episode(self, save: torch.Tensor) -> None:
        """Save the envs in ``save`` (unless the round has enough of their case), then reset every env."""
        env = self.env
        needed = torch.tensor([plan.needed for plan in env.plans], device=env.device)
        env.save_episode[:] = save & needed
        count = int(env.save_episode.sum())
        saved_plans = [plan for plan, kept in zip(env.plans, env.save_episode.tolist()) if kept]
        env.termination_manager.compute()
        env.reset()
        env.save_episode[:] = False
        for plan in saved_plans if self.root is not None else []:
            append_log(self.root, self.total, self.method, self.round, self.seed, **self._log_extra(plan))
            self.total += 1
        self.saved += count
        print(f"Saved {count}/{env.num_envs}; {self.saved} this session, {self.missing} to go")

    def _log_extra(self, plan) -> dict:
        """Log fields beyond those of the task's own dataset: the shapes, and the source episode of a replay."""
        extra = {} if self.shapes == "mixed" else {"shapes": self.shapes}
        if plan.source_episode is not None:
            extra["source_episode"] = plan.source_episode
        return extra

    @property
    def missing(self) -> int:
        """Episodes the round still misses, counting the ones being attempted now."""
        return self.env.planner.remaining + sum(plan.needed for plan in self.env.plans)

    def close(self) -> None:
        if self.root is not None:
            self.env.recorder_manager.finalize()
        stopped_at = getattr(self.env.planner, "stopped_at", None)
        if stopped_at is not None:
            print(
                f"Stopped: source episode {stopped_at} failed every attempt. It was not skipped, so the episodes stay "
                "paired with the source; the next run tries it again."
            )
        self.env.close()
