"""Objects, colors and start positions of the Toy Blocks Color Matching task (plain Python, no simulator import).

Positions are in metres in the env frame: the robot base is the origin, +x points away from the
robot and the table top is z = 0. Keep ``specs/toy_blocks_color_matching/*.ttl`` in sync with the
colors and the positions here (``tests/test_visual_task_object.py`` checks it).
"""

BLOCKS = ("bridge_block", "cylinder_block", "triangle_block")  # slots (see BLOCK_SHAPES); also the pick order
BOXES = ("box_left", "box_center", "box_right")

# Linear RGB, as written to the materials. The two sets do not overlap.
TRAIN_COLORS = {
    "red": (0.80, 0.02, 0.02),
    "blue": (0.02, 0.08, 0.80),
    "green": (0.02, 0.45, 0.05),
    "yellow": (0.90, 0.70, 0.02),
    "purple": (0.30, 0.03, 0.55),
}
OOD_COLORS = {  # testing only
    "orange": (0.95, 0.25, 0.01),
    "cyan": (0.02, 0.65, 0.75),
    "pink": (0.95, 0.35, 0.55),
    "brown": (0.16, 0.06, 0.02),
    "white": (0.90, 0.90, 0.90),
}
COLORS = {**TRAIN_COLORS, **OOD_COLORS}

SHAPE_HEIGHT = {"bridge_block": 0.048, "cylinder_block": 0.036, "triangle_block": 0.050}
"""Height of each block shape (the USD files of ``scripts/make_assets.py``)."""

# The names in BLOCKS are slots: a start area, a pick order and the dataset columns of one block. A shape set says
# which shape each slot gets. "mixed" is the task; "all_bridge" is the ablation where the three blocks look alike
# except for their color. Its columns keep the slot names, so `object_position.cylinder_block` is the middle slot.
BLOCK_SHAPES = {
    "mixed": {block: block for block in BLOCKS},
    "all_bridge": {block: "bridge_block" for block in BLOCKS},
}


def block_heights(shapes: str = "mixed") -> dict[str, float]:
    """Height of the block in each slot under the shape set ``shapes``."""
    return {block: SHAPE_HEIGHT[shape] for block, shape in BLOCK_SHAPES[shapes].items()}


BLOCK_HEIGHT = block_heights("mixed")
BLOCK_REFERENCE_XY = {"bridge_block": (0.575, 0.2), "cylinder_block": (0.575, 0.0), "triangle_block": (0.575, -0.2)}
BLOCK_RANGE = 0.05  # each block starts within +-5 cm of its reference point
GRID = 3  # cells per side of that square, as in the object_pose spec

BOX_SIZE = (0.20, 0.14, 0.08)  # outside x, y, z
BOX_WALL = 0.005
BOX_XY = {"box_left": (0.35, 0.17), "box_center": (0.35, 0.0), "box_right": (0.35, -0.17)}
