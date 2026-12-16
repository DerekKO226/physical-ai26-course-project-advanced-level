"""scripts/offline_box_choice.py without a policy: grasp frames, the box of each block's color, and the path match."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from color_matching.layout import BLOCKS, BOXES, COLORS

pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("offline_box_choice", Path(__file__).parents[1] / "scripts" / "offline_box_choice.py")
obc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(obc)

ANGLE = {"box_left": 0.45, "box_center": 0.0, "box_right": -0.45}


def episode(index, start, block_colors, box_colors, length=90):
    """Three picks of 30 frames: open, close at frame 10, turn joint1 toward the box of the block's color."""
    rows, gripper, joint1 = [], np.ones(length), np.zeros(length)
    box_of = dict(zip(box_colors, BOXES))
    for k, color in enumerate(block_colors):
        gripper[30 * k + 10 : 30 * k + 25] = -1
        joint1[30 * k + 10 : 30 * k + 30] = np.linspace(0, ANGLE[box_of[color]], 20)
    for f in range(length):
        row = {"episode_index": index, "frame_index": f, "index": start + f, "action": np.r_[joint1[f], np.zeros(6), gripper[f]]}
        for name, color in zip(BLOCKS + BOXES, block_colors + box_colors):
            row[f"object_color.{name}"] = list(COLORS[color])
        rows.append(row)
    return rows


def test_grasps_and_path_match():
    scenes = [
        (("red", "blue", "green"), ("red", "blue", "green")),
        (("red", "blue", "green"), ("green", "red", "blue")),
        (("red", "blue", "green"), ("blue", "green", "red")),
    ] * 2
    frames = pd.DataFrame([row for i, (blocks, boxes) in enumerate(scenes) for row in episode(i, 90 * i, blocks, boxes)])
    found = obc.grasps(frames)
    assert len(found) == 18 and [g["frame"] for g in found[:3]] == [10, 40, 70]
    assert [g["target"] for g in found[3:6]] == ["box_center", "box_right", "box_left"]
    assert found[4]["index"] == 90 + 40

    paths = obc.joint1_paths(frames, found, 20)
    assert obc.nearest_box(paths, found, paths, leave_out=True) == [g["target"] for g in found]
    wrong = paths[[3, 4, 5] * 6]  # every block turns as in episode 1
    chosen = obc.nearest_box(wrong, found, paths, leave_out=False)
    assert chosen == [found[3 + i % 3]["target"] for i in range(18)]
