"""State machine for the Franka Toy Blocks Color Matching task (the group proposal).

The motion of ``toy_blocks_color_sorting`` with this task's geometry: the fingers close along world y, and every shape
has its own place along the 20 cm side of the box (bridge at the far end, cylinder in the middle, triangle at the near
end). The place depends on the shape only, so a box can take all three blocks without stacking them, although no
demonstration puts two blocks into one box. Constants can be overridden with ``--sm_const NAME=VALUE``.

A block that no box has the color of (``env.sorting_target_bin`` -1) is left out: the arm goes straight on to the next
block that has one. Such an episode ends with the arm moving back to its start pose and holding it, which is also all
it does when no block has a box. All envs share one timeline, so they must leave out the same blocks.
"""

from __future__ import annotations

import math

import torch

from simulator.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import (
    BIN_INSIDE_X,
    BIN_INSIDE_Y,
    BIN_INSIDE_Z,
)
from simulator.tasks.toy_blocks_color_sorting.sorting import BLOCK_NAMES

from .toy_blocks_color_sorting import _FRANKA_REST_JOINT_POS, _GRIPPER_OPEN, _OBJECT_NAMES, ToyBlocksColorSortingStateMachine

# The hand's yaw on top of the block's yaw. The blocks' narrow side is their local y axis, as in the sorting task; pi
# instead of 0 keeps panda_joint7 near -0.8 rad, 0 would take it close to its limit.
_GRASP_YAW_OFFSET = math.pi
_RELEASE_Z_OFFSET = 0.16
_DROP_Y_PER_OBJECT: dict[str, float] = {"bridge": 0.056, "cylinder": 0.010, "triangle": -0.040}
# hover, approach, grasp, lift, move_above_bin, lower, release
_PHASE_DURATIONS = (150, 60, 30, 100, 150, 100, 30)
# After the last block of an episode that left one out: steps back to the start pose, and steps of holding it.
_HOME_STEPS = 150
_HOLD_STEPS = 150


class ToyBlocksColorMatchingStateMachine(ToyBlocksColorSortingStateMachine):
    """Scripted Franka policy that puts the bridge, the cylinder and the triangle into the boxes of their colors."""

    MAX_STEPS: int = 3 * (sum(_PHASE_DURATIONS) + 100) + 100 + _HOME_STEPS + _HOLD_STEPS
    BIN_INSIDE = (BIN_INSIDE_X, BIN_INSIDE_Y, BIN_INSIDE_Z)

    def phase_durations(self) -> tuple[int, ...]:
        return tuple(_PHASE_DURATIONS)

    def grasp_yaw_offset(self, name: str) -> float:
        return _GRASP_YAW_OFFSET

    def drop_xy_offset(self, name: str) -> tuple[float, float]:
        return (0.0, _DROP_Y_PER_OBJECT[name])

    def release_z_offset(self) -> float:
        return _RELEASE_Z_OFFSET

    # --- blocks without a box ---

    def reset(self) -> None:
        super().reset()
        self._active: list[int] | None = None  # blocks to handle (_OBJECT_NAMES index), read at the first step
        self._home_step: int | None = None  # step of the way back, None while blocks are handled
        self._home_from: torch.Tensor | None = None

    def pre_step(self, env) -> None:
        if self._active is not None:
            return
        target = env.sorting_target_bin
        if not bool((target < 0).any()):
            self._active = list(range(len(_OBJECT_NAMES)))
            return
        skipped = target < 0
        if not bool((skipped == skipped[0]).all()):
            raise RuntimeError(f"the envs leave out different blocks: {target.tolist()}; record with --num_envs 4")
        self._active = [i for i, n in enumerate(_OBJECT_NAMES) if not bool(skipped[0, BLOCK_NAMES.index(n)])]
        self._go_to(self._active[0] if self._active else None)

    def _go_to(self, block: int | None) -> None:
        """Start the timeline of ``block`` (None: the way back to the start pose)."""
        self._step_count = 0
        if block is None:
            self._current_object_idx = len(_OBJECT_NAMES)
            self._home_step = 0
        else:
            self._current_object_idx = block
            self._event = block * len(self._phase_names)

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        if self._home_step is not None:
            q = robot.data.joint_pos_target[:, self._arm_joint_ids]
            if self._home_from is None:
                self._home_from = q.clone()
            rest = torch.tensor([_FRANKA_REST_JOINT_POS[robot.data.joint_names[i]] for i in self._arm_joint_ids]).to(q)
            s = min((self._home_step + 1) / _HOME_STEPS, 1.0) if self._active else 1.0
            s = s * s * (3 - 2 * s)  # starts and stops at rest
            arm = (1 - s) * self._home_from + s * rest
            return torch.cat([arm, torch.full((env.num_envs, 1), _GRIPPER_OPEN).to(q)], dim=-1)
        first = self._active[0] if self._active else 0
        if first > 0 and self._step_count == 0 and self._event == first * len(self._phase_names):
            # the sorting state machine does this for block 0: the first hover starts slowly from the start pose
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()
        return super().get_action(env)

    def advance(self) -> None:
        if self._home_step is not None:
            self._home_step += 1
            self._episode_done = self._home_step >= (_HOME_STEPS if self._active else 0) + _HOLD_STEPS
            return
        before = self._current_object_idx
        super().advance()
        if self._active is None or len(self._active) == len(_OBJECT_NAMES):
            return
        if self._episode_done or self._current_object_idx != before:
            self._episode_done = False
            self._go_to(next((b for b in self._active if b > before), None))
