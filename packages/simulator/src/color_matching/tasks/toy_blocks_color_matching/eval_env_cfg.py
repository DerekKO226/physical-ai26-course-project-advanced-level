"""Evaluation version of the task: the scenes of ``color_matching.evaluation`` and a log of every episode's outcome.

The eval files in ``eval/`` subclass ``ColorMatchingEvalEnvCfg`` once per test. ``scripts/rollout.py`` of the
course project runs them unchanged and reports the success rate. This log adds what rollout does not record:
the colors and the outcome of every block.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import time
from pathlib import Path

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from color_matching.evaluation import SEED, eval_plan, train_dataset
from color_matching.layout import BLOCKS, BOXES, block_heights
from color_matching.utils.scene_colors import apply_plan
from simulator.utils.domain_randomization import _rollout_episode_id
from simulator.utils.rollout_log import ROLLOUT_LOG_VERSION
from simulator.utils.scene_factors import light_values

from .toy_blocks_color_matching_env_cfg import (
    EventCfg,
    TerminationsCfg,
    ToyBlocksColorMatchingEnvCfg,
    blocks_in_matching_boxes,
    in_boxes,
    inside_boxes,
    lifted,
)



class apply_eval_plan(ManagerTermBase):
    """Reset event: each env gets the scene ``eval_plan(cfg.setting, cfg.seed, episode)`` of its episode.

    The episode is the counted episode id that rollout sets, so an auto-reset after success restores the same
    scene. Outside rollout the episodes are numbered here. Adds ``plans``, ``target_box`` and ``episode_ids``
    to the env.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env.plans = [None] * env.num_envs
        env.episode_ids = [None] * env.num_envs
        env.target_box = torch.zeros(env.num_envs, len(BLOCKS), dtype=torch.long, device=env.device)
        self._next = 0

    def __call__(self, env, env_ids):
        seed = SEED if env.cfg.seed is None else env.cfg.seed
        for env_id in env_ids.tolist():
            episode = _rollout_episode_id(env, env_id)
            if episode is None:
                episode, self._next = self._next, self._next + 1
            env.episode_ids[env_id] = episode
            env.plans[env_id] = eval_plan(env.cfg.setting, seed, episode)
            apply_plan(env, env_id, env.plans[env_id])


class log_outcomes(ManagerTermBase):
    """Termination term that never ends an episode. It writes one line to ``outputs/eval/<time>.jsonl`` per scored
    episode, at the step the episode succeeds or times out: its colors, start positions and light, and every block's
    outcome.

    The header and the ``factors`` are those of the rollout log, so ``store.py compare`` reads this log too.

    Block outcomes: ``correct`` (inside the box of its color, as the success term checks), ``on_table`` (no box has
    its color and it rests on the table, as it should), ``placement_error``
    (in that box, but not inside the 1 cm margin or below the rim), ``wrong_box`` (in another box),
    ``held`` (lifted when the time ran out), ``dropped`` (was lifted, ended outside the boxes),
    ``not_grasped`` (never lifted, outside the boxes).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._lifted = torch.zeros(env.num_envs, len(BLOCKS), dtype=torch.bool, device=env.device)
        self._written: set[int] = set()
        # Rollout scores the episode ids below --eval_rounds; the extra envs of its last round run on unscored.
        rounds = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--eval_rounds=")), None)
        if rounds is None and "--eval_rounds" in sys.argv[:-1]:
            rounds = sys.argv[sys.argv.index("--eval_rounds") + 1]
        self._scored = int(rounds) if rounds and int(rounds) > 0 else None
        checkpoint = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--policy_checkpoint_path=")), None)
        if checkpoint is None and "--policy_checkpoint_path" in sys.argv[:-1]:
            checkpoint = sys.argv[sys.argv.index("--policy_checkpoint_path") + 1]
        self.path = Path("outputs") / "eval" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", buffering=1)
        eval_file = os.path.relpath(inspect.getsourcefile(type(env.cfg)))
        header = {
            "type": "header",
            "version": ROLLOUT_LOG_VERSION,
            "eval_file": eval_file,
            "setting": env.cfg.setting,
            "shapes": env.cfg.shapes,
            "train_dataset": train_dataset(checkpoint),  # None without a checkpoint (e.g. the state machine check)
            "seed": SEED if env.cfg.seed is None else env.cfg.seed,
            "argv": sys.argv,
            "episode_length_s": env.cfg.episode_length_s,
        }
        self._file.write(json.dumps(header) + "\n")
        print(f"[eval] per-episode outcome log: {self.path}", flush=True)

    def reset(self, env_ids=None):
        self._lifted[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env) -> torch.Tensor:
        lifted_now = lifted(env)
        self._lifted |= lifted_now
        success = blocks_in_matching_boxes(env, **env.cfg.terminations.success.params)
        ended = success.clone()
        if env.cfg.terminations.time_out is not None:  # rollout removes it when it runs without a time limit
            ended |= env.episode_length_buf >= env.max_episode_length
        for env_id in ended.nonzero().flatten().tolist():
            episode = env.episode_ids[env_id]
            if episode not in self._written and (self._scored is None or episode < self._scored):
                self._written.add(episode)
                record = self._record(env, env_id, bool(success[env_id]), lifted_now[env_id])
                self._file.write(json.dumps(record) + "\n")
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _record(self, env, env_id: int, success: bool, lifted_now: torch.Tensor) -> dict:
        plan, target = env.plans[env_id], env.target_box[env_id].tolist()
        heights = block_heights(env.cfg.shapes)
        inside = inside_boxes(env, **env.cfg.terminations.success.params)[env_id]
        near = in_boxes(env)[env_id]
        outcomes = {}
        for i, block in enumerate(BLOCKS):
            if target[i] < 0:  # no box has its color: it belongs on the table
                outcomes[block] = "wrong_box" if near[i].any() else "held" if lifted_now[i] else "on_table"
            elif inside[i, target[i]]:
                outcomes[block] = "correct"
            elif near[i].any():
                outcomes[block] = "placement_error" if near[i, target[i]] else "wrong_box"
            elif lifted_now[i]:
                outcomes[block] = "held"
            else:
                outcomes[block] = "dropped" if self._lifted[env_id, i] else "not_grasped"
        return {
            "type": "episode",
            "episode": env.episode_ids[env_id],
            "status": "succeeded" if success else "failed",
            "factors": {
                "object_position": {b: [*xy, heights[b] / 2] for b, xy in zip(BLOCKS, plan.block_xy)},
                "lighting": {n: light_values(env.scene, n, [env_id])[0] for n in env.cfg.recorded_light_names},
                "object_color": dict(zip(BLOCKS + BOXES, plan.block_colors + plan.box_colors)),
            },
            "instruction": env.cfg.task_description,
            "outcome": outcomes,
            "time_s": round(float(env.episode_length_buf[env_id]) * env.step_dt, 3) if success else None,
        }


@configclass
class EvalEventCfg(EventCfg):
    episode_plan = EventTerm(func=apply_eval_plan, mode="reset")


@configclass
class EvalTerminationsCfg(TerminationsCfg):
    outcome_log = DoneTerm(func=log_outcomes)


@configclass
class ColorMatchingEvalEnvCfg(ToyBlocksColorMatchingEnvCfg):
    """The task with the scenes of one test in ``color_matching.evaluation.SETTINGS``; subclasses set ``setting``,
    and ``shapes`` for the all-bridge ablation (the scenes do not depend on it)."""

    events: EvalEventCfg = EvalEventCfg()
    terminations: EvalTerminationsCfg = EvalTerminationsCfg()
    setting: str = "in_distribution"
