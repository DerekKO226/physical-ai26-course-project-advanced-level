import math

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

from color_matching import ASSETS_ROOT
from color_matching.layout import BLOCK_HEIGHT, BLOCK_REFERENCE_XY, BLOCKS, BOX_SIZE, BOX_WALL, BOX_XY, BOXES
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


def block(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_ROOT / "objects" / f"{name}.usda")),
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


def blocks_in_matching_boxes(env, margin: float) -> torch.Tensor:
    """Success: every block's root is inside the box of its own color, per env.

    Within the inner walls shrunk by ``margin`` on each side, above the box floor and below the rim.
    """
    blocks = torch.stack([env.scene[name].data.root_pos_w for name in BLOCKS], dim=1)
    boxes = torch.stack([env.scene[name].data.root_pos_w for name in BOXES], dim=1)
    offset = blocks - boxes.gather(1, env.target_box.unsqueeze(-1).expand(-1, -1, 3))  # box root: centre of its underside
    half_x, half_y = (size / 2 - BOX_WALL - margin for size in BOX_SIZE[:2])
    inside = (offset[..., 0].abs() < half_x) & (offset[..., 1].abs() < half_y)
    inside &= (offset[..., 2] > BOX_WALL) & (offset[..., 2] < BOX_SIZE[2])
    return inside.all(dim=1)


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

    def __post_init__(self) -> None:
        super().__post_init__()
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
