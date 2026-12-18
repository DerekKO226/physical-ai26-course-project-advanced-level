"""State machine for the toy blocks color matching task: bridge, cylinder, triangle, each into the box of its color."""

from __future__ import annotations

import torch
from isaaclab.utils.math import axis_angle_from_quat, quat_inv, quat_mul, quat_unique

from color_matching.layout import BLOCKS, BOX_SIZE, BOXES
from simulator.datagen.state_machine.toy_blocks_collection import ToyBlocksCollectionStateMachine

_OPEN, _CLOSE = 1.0, -1.0
_HAND_TO_TCP = 0.1034  # panda_hand origin to the point between the fingertips
_TRAVEL_Z = 0.20  # height of the TCP while moving sideways
_RELEASE_Z = BOX_SIZE[2] + 0.03
_GRASP_Z = {"bridge_block": 0.030, "cylinder_block": 0.018, "triangle_block": 0.020}

# (target above, TCP height, gripper, steps to move, steps to settle) at 60 Hz; height None is the block's grasp height.
_PHASES = (
    ("block", _TRAVEL_Z, _OPEN, 90, 15),
    ("block", None, _OPEN, 60, 25),
    ("block", None, _CLOSE, 1, 29),
    ("block", _TRAVEL_Z, _CLOSE, 60, 10),
    ("box", _TRAVEL_Z, _CLOSE, 90, 20),
    ("box", _RELEASE_Z, _CLOSE, 45, 25),
    ("box", _RELEASE_Z, _OPEN, 1, 19),
    ("box", _TRAVEL_Z, _OPEN, 40, 10),
)


def _smooth(t: float) -> float:
    """0 to 1 with zero velocity and acceleration at both ends (minimum jerk)."""
    t = min(t, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)


class ToyBlocksColorMatchingStateMachine(ToyBlocksCollectionStateMachine):
    """Moves the hand in straight lines between the waypoints of ``_PHASES``, once per block.

    Reuses ``setup`` and the Jacobian helpers of the course's state machine. The gripper keeps its start
    orientation (pointing down, fingers opening along y), which fits the blocks' fixed rotation.

    The joints are soft, so the hand follows a few centimetres behind; the settling steps let it catch up.
    """

    def setup(self, env) -> None:
        super().setup(env)
        self._down_quat_w = self._ee_quat_w(env.scene["robot"]).clone()

    def reset(self) -> None:
        self._block = self._phase = self._step = 0
        self._goal_w = None
        self._episode_done = False

    def get_action(self, env) -> torch.Tensor:
        target, tcp_z, gripper, steps, _ = _PHASES[self._phase]
        name = BLOCKS[self._block]
        if self._step == 0:
            if self._phase == 0:
                self._block_pos_w = env.scene[name].data.root_pos_w.clone()
            self._start_w = self._ee_pos_w(env.scene["robot"]).clone() if self._goal_w is None else self._goal_w
            if target == "block":
                goal = self._block_pos_w.clone()
            else:
                boxes = torch.stack([env.scene[box].data.root_pos_w for box in BOXES], dim=1)
                target = env.target_box[:, self._block]
                goal = boxes[torch.arange(env.num_envs), target.clamp(min=0)].clone()
                if getattr(env, "shared_box_training", False):
                    prior = (env.target_box[:, :self._block] == target[:, None]).sum(dim=1)
                    goal[:, 0] += torch.where(prior == 1, -0.048, torch.where(prior == 2, 0.052, 0.0))
                goal[target < 0] = self._block_pos_w[target < 0]  # no box has its color (evaluation): put it back
            goal[:, 2] = env.scene.env_origins[:, 2] + (_GRASP_Z[name] if tcp_z is None else tcp_z) + _HAND_TO_TCP
            self._goal_w = goal

        pos_w = torch.lerp(self._start_w, self._goal_w, _smooth((self._step + 1) / steps))
        command = torch.full((env.num_envs, 1), gripper, device=env.device)
        return torch.cat([self._joint_targets(env.scene["robot"], pos_w), command], dim=-1)

    def _joint_targets(self, robot, pos_w: torch.Tensor) -> torch.Tensor:
        """Inverse kinematics for the hand at ``pos_w`` (robot base not rotated: world axes are base axes)."""
        rotation = quat_unique(quat_mul(self._down_quat_w, quat_inv(self._ee_quat_w(robot))))
        error = torch.cat([pos_w - self._ee_pos_w(robot), axis_angle_from_quat(rotation)], dim=-1)
        delta = self._compute_delta_joint_pos(error, self._ee_jacobian_root(robot))
        return self._clamp_arm_joint_pos(robot, self._arm_joint_pos(robot) + delta)

    def advance(self) -> None:
        self._step += 1
        if self._step < sum(_PHASES[self._phase][3:]):
            return
        self._step = 0
        self._phase += 1
        if self._phase == len(_PHASES):
            self._phase = 0
            self._block += 1
            self._episode_done = self._block == len(BLOCKS)
