"""A fake LeRobot dataset with only what planning and verification read: meta/ and the first frames."""

import json

import pandas as pd
import pytest

from color_matching.layout import BLOCK_HEIGHT, BLOCKS, BOXES, COLORS

TASK = "pick up each block and place it into the box of the same color."


def write_dataset(root, plans, light=lambda i: (5000.0, 5600.0)):
    rows = []
    for i, plan in enumerate(plans):
        row = {"episode_index": i, "frame_index": 0, "task_index": 0, "lighting.light": list(light(i))}
        for name, xy in zip(BLOCKS, plan.block_xy):
            row[f"object_position.{name}"] = [*xy, BLOCK_HEIGHT[name] / 2]
        for name, color in zip(BLOCKS + BOXES, plan.block_colors + plan.box_colors):
            row[f"object_color.{name}"] = list(COLORS[color])
        rows.append(row)
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    features = {k: {"dtype": "float32", "shape": [len(v)]} for k, v in rows[0].items() if isinstance(v, list)}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 60, "robot_type": "franka_panda", "features": features}))
    pd.DataFrame({"task_index": [0]}, index=[TASK]).to_parquet(root / "meta" / "tasks.parquet")
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    return root


@pytest.fixture
def make_dataset(tmp_path):
    return lambda plans, **kwargs: write_dataset(tmp_path / "dataset", plans, **kwargs)
