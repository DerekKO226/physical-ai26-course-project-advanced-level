"""train_act_match.static_keep_indices: only the first K frames of an episode's still end are trained on."""

import importlib.util
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("train_act_match", ROOT / "scripts/advanced/train_act_match.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_static_keep(tmp_path):
    # episode 0 moves to its last frame, episode 1 ends with 6 still frames, episode 2 never moves
    a0 = np.arange(5)[:, None] * np.ones((1, 8))
    a1 = np.concatenate([np.arange(4)[:, None] * np.ones((1, 8)), np.full((6, 8), 3.0)])
    a2 = np.zeros((7, 8))
    actions = np.concatenate([a0, a1, a2])
    ep = np.repeat([0, 1, 2], [5, 10, 7])
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.table({"index": np.arange(len(ep)), "episode_index": ep, "action": list(actions)}),
                   tmp_path / "data/chunk-000/file-000.parquet")
    rows = _module().static_keep_indices(str(tmp_path), 2)
    # ep 0: all 5; ep 1: 4 moving frames (still end starts at frame 4: actions 0,1,2,3 then 3 ...) -> frame 3 is the
    # first frame equal to the last action, so the still end starts at frame 3: frames 0-4; ep 2: frames 0-1
    assert rows.tolist() == [0, 1, 2, 3, 4] + [5, 6, 7, 8, 9] + [15, 16]
