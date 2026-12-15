"""Reset event that applies an ``EpisodePlan``: block and box colors, and block positions."""

from __future__ import annotations

import omni.usd
import torch
from isaaclab.managers import ManagerTermBase

from color_matching.layout import BLOCKS, BOXES, COLORS
from color_matching.planner import CollectionPlanner
from simulator.utils.scene_factors import diffuse_shaders, object_prim_path


def set_object_color(scene, name: str, env_id: int, color: str) -> None:
    """Write ``color`` to the object's material, the value the recorder reads back as ``object_color.<name>``."""
    stage = omni.usd.get_context().get_stage()
    for shader in diffuse_shaders(stage, object_prim_path(scene, name, env_id)):
        shader.GetAttribute("inputs:diffuseColor").Set(COLORS[color])


class apply_episode_plan(ManagerTermBase):
    """Set up each env from ``env.planner.next()``.

    Adds to the env: ``planner``; ``plans``, the plan each env is running; ``target_box``, the index in
    ``BOXES`` of the box each block belongs to, shape (num_envs, 3); and ``save_episode``, which the recording
    scripts set for the envs whose episode is kept. The case of an episode that was not kept is queued again.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env.planner = CollectionPlanner(env.cfg.seed or 0)
        env.plans = [None] * env.num_envs
        env.target_box = torch.zeros(env.num_envs, len(BLOCKS), dtype=torch.long, device=env.device)
        env.save_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env, env_ids):
        for env_id in env_ids.tolist():
            if env.plans[env_id] is not None and not env.save_episode[env_id]:
                env.planner.retry(env.plans[env_id])
            env.plans[env_id] = env.planner.next()
            apply_plan(env, env_id, env.plans[env_id])


def apply_plan(env, env_id: int, plan) -> None:
    """Color the blocks and boxes of ``env_id``, set its ``env.target_box`` row and place its blocks."""
    for name, color in zip(BLOCKS + BOXES, plan.block_colors + plan.box_colors):
        set_object_color(env.scene, name, env_id, color)
    # -1: no box has the block's color (evaluation only)
    boxes = plan.box_colors
    env.target_box[env_id] = torch.tensor([boxes.index(c) if c in boxes else -1 for c in plan.block_colors])

    ids = torch.tensor([env_id], device=env.device)
    for name, xy in zip(BLOCKS, plan.block_xy):
        state = env.scene[name].data.default_root_state[ids].clone()
        state[:, :2] = torch.tensor(xy)
        state[:, :3] += env.scene.env_origins[ids]
        env.scene[name].write_root_state_to_sim(state, env_ids=ids)
