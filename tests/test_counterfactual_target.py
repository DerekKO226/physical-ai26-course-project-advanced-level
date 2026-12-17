"""``Counterfactual`` of scripts/advanced/train_act_match.py: only the held block's target decides the action chunk."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
ROOT = Path(__file__).resolve().parents[1]
L, CLOSE, RELEASE = 1500, (300, 800, 1150), (600, 1100, 1450)


@pytest.fixture()
def module():
    spec = importlib.util.spec_from_file_location("train_act_match", ROOT / "scripts/advanced/train_act_match.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _make(module, tmp_path, decouple, share):
    """6 episodes; the arm command of joint 0 after closing on block b is 10 * (box of b)."""
    bins = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]])
    rows = []
    for e, t in enumerate(bins.tolist()):
        a = np.zeros((L, 8), dtype=np.float32)
        a[:, 7] = 1
        for b in range(3):
            a[CLOSE[b] + 1 : RELEASE[b] + 1, 7] = -1
            a[CLOSE[b] + 220 : RELEASE[b], 0] = 10 * t[b]
        rows += [dict(episode_index=e, frame_index=f, **{"observation.state": np.zeros(18, dtype=np.float32), "action": a[f]})
                 for f in range(L)]
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "data/chunk-000/file-000.parquet")
    cf = module.Counterfactual(str(tmp_path), bins, decouple, share, {"mean": np.zeros(8), "std": np.ones(8)})
    return cf, bins


def _batch(cf, bins, e, f):
    rows = torch.nn.functional.one_hot(bins[e], 3).float()[None]
    return torch.tensor([e * L + f]), rows, cf.action[e * L + f : e * L + f + 50][None].clone()


def test_chunk_follows_the_new_target_of_the_held_block(module, tmp_path):
    cf, bins = _make(module, tmp_path, 0.0, 1.0)
    assert (cf.close == CLOSE).all() and (cf.release == RELEASE).all()
    torch.manual_seed(0)
    seen = set()
    for _ in range(40):
        idx, rows, act = _batch(cf, bins, 0, CLOSE[1] + 195)
        new_rows, new_act = cf(idx, rows, act)
        box = int(new_rows[0, 1].argmax())
        seen.add(box)
        assert new_act[0, -1, 0].item() == pytest.approx(10 * box, abs=1e-4)
        assert torch.equal(new_act[0, 0], act[0, 0])  # starts at the current command
        assert torch.equal(new_rows[0, [0, 2]], rows[0, [0, 2]])
        assert torch.equal(new_act[..., 7], act[..., 7])
    assert seen == {0, 1, 2}


def test_unchanged_outside_the_carry_window(module, tmp_path):
    cf, bins = _make(module, tmp_path, 0.0, 1.0)
    for f in (0, CLOSE[0], CLOSE[0] + 201, RELEASE[1] - 10, RELEASE[2] + 1):
        idx, rows, act = _batch(cf, bins, 3, f)
        new_rows, new_act = cf(idx, rows, act)
        assert torch.equal(new_rows, rows) and torch.equal(new_act, act)


def test_decouple_keeps_the_held_block(module, tmp_path):
    cf, bins = _make(module, tmp_path, 1.0, 0.0)
    shared = 0
    for f, held in ((10, 0), (RELEASE[0], 1), (RELEASE[1] + 5, 2)):
        for _ in range(30):
            idx, rows, act = _batch(cf, bins, 4, f)
            new_rows, new_act = cf(idx, rows, act)
            assert torch.equal(new_rows[0, held], rows[0, held]) and torch.equal(new_act, act)
            shared += len(set(new_rows[0].argmax(-1).tolist())) < 3
    assert shared > 30


def test_blocks_without_a_box(module, tmp_path):
    """Episodes 6-8 leave out the bridge, the cylinder, and everything, and are shorter."""
    _make(module, tmp_path, 0.0, 1.0)
    full = pd.read_parquet(tmp_path / "data/chunk-000/file-000.parquet")
    bins = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0], [3, 0, 2], [1, 3, 0], [3, 3, 3]])
    parts, start = [full], [6 * L]
    for e in (6, 7, 8):
        a = [np.zeros((100, 8), dtype=np.float32)]
        a[0][:, 7] = 1
        for b in range(3):
            if bins[e, b] < 3:
                x = np.zeros((400, 8), dtype=np.float32)
                x[:, 7] = 1
                x[21:321, 7] = -1
                x[240:320, 0] = 10 * int(bins[e, b])
                a.append(x)
        a = np.concatenate(a)
        parts.append(pd.DataFrame([dict(episode_index=e, frame_index=f, **{"observation.state": np.zeros(18, dtype=np.float32),
                                        "action": a[f]}) for f in range(len(a))]))
        start.append(start[-1] + len(a))
    table = pd.concat(parts)
    table.to_parquet(tmp_path / "data/chunk-000/file-000.parquet")
    cf = module.Counterfactual(str(tmp_path), bins, 1.0, 1.0, {"mean": np.zeros(8), "std": np.ones(8)})
    assert cf.close[6].tolist() == [-1, 120, 520] and cf.close[7].tolist() == [120, -1, 520] and (cf.close[8] == -1).all()
    torch.manual_seed(0)
    seen = set()
    for e, t, held, none in ((6, 120 + 195, 1, 0), (7, 520 + 195, 2, 1), (0, CLOSE[2] + 195, 2, None)):
        g = (e * L if e < 6 else start[e - 6]) + t
        rows = torch.nn.functional.one_hot(bins[e], 4).float()[None, :, :3]
        act = cf.action[g : g + 50][None].clone()
        for _ in range(40):
            new_rows, new_act = cf(torch.tensor([g]), rows, act)
            box = int(new_rows[0, held].argmax())
            seen.add((e, box))
            assert new_act[0, -1, 0].item() == pytest.approx(10 * box, abs=1e-4)
            if none is not None:
                assert torch.equal(new_rows[0, none], torch.zeros(3))  # "no box" is never changed
            assert (new_rows[0].sum(-1) > 0).sum() == (3 if none is None else 2)
    assert len(seen) == 9
    g = start[2] + 50
    rows = torch.zeros(1, 3, 3)
    new_rows, new_act = cf(torch.tensor([g]), rows, cf.action[g : g + 50][None])
    assert torch.equal(new_rows, rows) and torch.equal(new_act, cf.action[g : g + 50][None])
