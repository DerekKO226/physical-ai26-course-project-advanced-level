import math

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

from color_matching import ASSETS_ROOT
from color_matching.layout import (
    BLOCK_HEIGHT,
    BLOCK_REFERENCE_XY,
    BLOCK_SHAPES,
    BLOCKS,
    BOX_SIZE,
    BOX_WALL,
    BOX_XY,
    BOXES,
    block_heights,
)
from color_matching.utils.scene_colors import apply_episode_plan
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaEventCfg,
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import randomize_light_conditions

TABLE_HEIGHT = 0.75
FRONT_CAMERA_EYE = (1.25, 0.0, 0.85)
FRONT_CAMERA_TARGET = (0.43, 0.0, 0.03)


def look_at(eye, target) -> tuple[float, ...]:
    """Rotation (w, x, y, z), opengl convention, of a camera at ``eye`` that looks at ``target``."""
    matrix = create_rotation_matrix_from_view(torch.tensor([eye]), torch.tensor([target]), up_axis="Z")
    return tuple(quat_from_matrix(matrix)[0].tolist())


def static_slab(prim_path: str, size, top_z: float, color, center_x: float = 0.0) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=prim_path,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(center_x, 0.0, top_z - size[2] / 2)),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.8),
        ),
    )


def block_usd(shape: str) -> str:
    return str(ASSETS_ROOT / "objects" / f"{shape}.usda")


def block(name: str) -> RigidObjectCfg:
    """The block in slot ``name``, with the shape of the same name (``ToyBlocksColorMatchingEnvCfg.shapes`` may swap it)."""
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=block_usd(name)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BLOCK_REFERENCE_XY[name], BLOCK_HEIGHT[name] / 2)),
    )


def box(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_ROOT / "objects" / "box.usda")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BOX_XY[name], 0.0)),
    )


@configclass
class ToyBlocksColorMatchingSceneCfg(SingleArmFrankaTaskSceneCfg):
    """A table on a ground plane under one light, with three blocks and three boxes."""

    scene: AssetBaseCfg = static_slab("{ENV_REGEX_NS}/Ground", (10.0, 10.0, 0.1), -TABLE_HEIGHT, (0.25, 0.25, 0.25))
    table: AssetBaseCfg = static_slab("{ENV_REGEX_NS}/Table", (1.2, 1.4, TABLE_HEIGHT), 0.0, (0.18, 0.18, 0.18), center_x=0.35)
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Light",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.6, 0.0, 2.2)),
        spawn=sim_utils.DiskLightCfg(radius=0.6, intensity=5000.0, enable_color_temperature=True, color_temperature=5600.0),
    )

    bridge_block: RigidObjectCfg = block("bridge_block")
    cylinder_block: RigidObjectCfg = block("cylinder_block")
    triangle_block: RigidObjectCfg = block("triangle_block")
    box_left: RigidObjectCfg = box("box_left")
    box_center: RigidObjectCfg = box("box_center")
    box_right: RigidObjectCfg = box("box_right")


def box_offsets(env) -> torch.Tensor:
    """Each block's root relative to each box's root (centre of its underside), shape (num_envs, block, box, 3)."""
    blocks = torch.stack([env.scene[name].data.root_pos_w for name in BLOCKS], dim=1)
    boxes = torch.stack([env.scene[name].data.root_pos_w for name in BOXES], dim=1)
    return blocks.unsqueeze(2) - boxes.unsqueeze(1)


def inside_boxes(env, margin: float) -> torch.Tensor:
    """Whether each block's root is inside each box, shape (num_envs, block, box).

    Within the inner walls shrunk by ``margin`` on each side, above the box floor and below the rim.
    """
    offset = box_offsets(env)
    half_x, half_y = (size / 2 - BOX_WALL - margin for size in BOX_SIZE[:2])
    inside = (offset[..., 0].abs() < half_x) & (offset[..., 1].abs() < half_y)
    return inside & (offset[..., 2] > BOX_WALL) & (offset[..., 2] < BOX_SIZE[2])


LIFTED = 0.02  # a block counts as lifted when its root is this far above its resting height
NEAR_BOX_TOP = BOX_SIZE[2] + 0.05  # a block whose root is lower than this within a box's outer walls is in that box


def in_boxes(env) -> torch.Tensor:
    """Whether each block is in each box at all: within its outer walls, root below NEAR_BOX_TOP.

    Shape (num_envs, block, box).
    """
    offset = box_offsets(env)
    near = (offset[..., 0].abs() < BOX_SIZE[0] / 2) & (offset[..., 1].abs() < BOX_SIZE[1] / 2)
    return near & (offset[..., 2] < NEAR_BOX_TOP)


def lifted(env) -> torch.Tensor:
    """Whether each block is lifted off the table, (num_envs, block)."""
    z = torch.stack([env.scene[name].data.root_pos_w[:, 2] for name in BLOCKS], dim=1) - env.scene.env_origins[:, 2:3]
    heights = block_heights(env.cfg.shapes)
    return z > torch.tensor([heights[name] / 2 for name in BLOCKS], device=env.device) + LIFTED


def blocks_in_matching_boxes(env, margin: float) -> torch.Tensor:
    """Success: every block is inside the box of its own color (``inside_boxes``), per env.

    In evaluation a block's color may have no box (``target_box`` -1). Such a block must rest on the table,
    in no box and not lifted, and the episode is judged when its time runs out, not before.
    """
    target = env.target_box
    inside = inside_boxes(env, margin).gather(2, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    unmatched = target < 0
    on_table = ~in_boxes(env).any(dim=2) & ~lifted(env)
    done = torch.where(unmatched, on_table, inside).all(dim=1)
    return done & (~unmatched.any(dim=1) | (env.episode_length_buf >= env.max_episode_length))


@configclass
class EventCfg(SingleArmFrankaEventCfg):
    episode_plan = EventTerm(func=apply_episode_plan, mode="reset")
    light_conditions = randomize_light_conditions(
        "light",
        intensity_range=(4500.0, 5500.0),
        color_variation=0.0,
        textures=[],
        color_temperature_range=(5300.0, 5900.0),
    )


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(func=blocks_in_matching_boxes, params={"margin": 0.01})


@configclass
class ToyBlocksColorMatchingEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the toy blocks color matching task environment."""

    scene: ToyBlocksColorMatchingSceneCfg = ToyBlocksColorMatchingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up each block and place it into the box of the same color."
    tracked_object_names: list[str] = list(BLOCKS)
    fixed_object_names: list[str] = list(BOXES)
    recorded_light_names: list[str] = ["light"]
    # The recorder writes one object_color.<name> column per key. There are no phrases: the task text never varies.
    object_references: dict[str, dict[str, str]] = {name: {} for name in BLOCKS + BOXES}
    shapes: str = "mixed"
    """Key of ``layout.BLOCK_SHAPES``: the shape of the block in each slot."""

    def __post_init__(self) -> None:
        super().__post_init__()
        heights = block_heights(self.shapes)
        for name, shape in BLOCK_SHAPES[self.shapes].items():
            block_cfg = getattr(self.scene, name)
            block_cfg.spawn.usd_path = block_usd(shape)
            block_cfg.init_state.pos = (*BLOCK_REFERENCE_XY[name], heights[name] / 2)
        self.episode_length_s = 60
        self.viewer.eye = (1.6, 0.9, 1.1)
        self.viewer.lookat = (0.45, 0.0, 0.0)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint.*": 0.04,
        }

        self.scene.front.offset.pos = FRONT_CAMERA_EYE
        self.scene.front.offset.rot = look_at(FRONT_CAMERA_EYE, FRONT_CAMERA_TARGET)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

    def use_joint_position_actions(self) -> None:
        super().use_joint_position_actions()
        # The renderer blends successive images. With the template's 5 re-renders the first frames still show the
        # previous episode's colors.
        self.num_rerenders_on_reset = 60


@configclass
class ToyBlocksColorMatchingAllBridgeEnvCfg(ToyBlocksColorMatchingEnvCfg):
    """Ablation: the task with a bridge block in every slot, so the blocks differ only in color."""

    shapes: str = "all_bridge"
