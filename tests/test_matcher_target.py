"""Rollout readings of the learned color matcher (MatcherTarget in scripts/rollout.py, ColorMatcher.block_target)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "scripts/rollout.py"


def _matcher_module():
    spec = importlib.util.spec_from_file_location("color_matcher", ROOT / "scripts/advanced/color_matcher.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cm():
    return _matcher_module()


def _matcher_target(cm, tmp_path, **kw):
    tree = ast.parse(ROLLOUT.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MatcherTarget")
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    ns = {"torch": torch, "_Path": Path, "_load_advanced": lambda name: cm, "READ_START": 2, "READ_END": 4,
          "SORTING_PERMS": perms}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROLLOUT), "exec"), ns)  # noqa: S102
    ckpt = tmp_path / "m.pt"
    torch.save({"state_dict": cm.ColorMatcher().state_dict()}, ckpt)
    return ns["MatcherTarget"](str(ckpt), SimpleNamespace(num_envs=1, device="cpu"), **kw)


# bridge and cylinder both belong in bin_2, triangle in bin_1
SAME = torch.tensor([[[0.0, 20.0, 0.0], [0.0, 18.0, 1.0], [20.0, 0.0, 0.0]]])
OBS = {"front": torch.zeros(1, 480, 640, 3, dtype=torch.uint8)}


@pytest.mark.parametrize("soft", [True, False])
def test_per_block_reading_allows_two_blocks_in_one_bin(cm, tmp_path, soft):
    target = _matcher_target(cm, tmp_path, soft=soft, per_block=True)
    target.model.forward = lambda x: SAME
    for _ in range(5):
        out = target(OBS)
    assert torch.allclose(out.view(3, 3), torch.tensor([[0.0, 1, 0], [0, 1, 0], [1, 0, 0]]), atol=1e-4)
    rec = target.record(0, [1, 1, 0])
    assert rec["matcher_target_right"] == [1, 1, 1]
    assert rec["matcher_target_bin"] == {"bridge": "bin_2", "cylinder": "bin_2", "triangle": "bin_1"}
    assert rec["matcher_steps"] == [[1, 1, 0]] * 4


def test_default_reading_stays_one_block_per_bin(cm, tmp_path):
    target = _matcher_target(cm, tmp_path, soft=True)
    target.model.forward = lambda x: SAME
    for _ in range(5):
        out = target(OBS)
    assert torch.equal(out, cm.ColorMatcher.soft_target(SAME))
    rec = target.record(0, [1, 1, 0])
    assert len(set(rec["matcher_target_bin"].values())) == 3 and sum(rec["matcher_target_right"]) == 2
    assert rec["matcher_logits"] == SAME[0].tolist()


def test_no_box_choice(cm, tmp_path):
    m = cm.BlockMatcher(no_box=True)
    img = torch.rand(2, 3, 480, 640)
    logits = m(img)
    assert logits.shape == (2, 3, 4) and torch.equal(logits[..., 3], logits[0, 0, 3].expand(2, 3))
    old = cm.BlockMatcher()
    missing = m.load_state_dict(old.state_dict(), strict=False)
    assert missing.missing_keys == ["no_box_sim"] and not missing.unexpected_keys
    assert torch.allclose(m(img)[..., :3], old(img), atol=1e-5)  # the boxes keep their logits
    assert hasattr(cm.matcher_from_state(m.state_dict()), "no_box_sim")
    assert not hasattr(cm.matcher_from_state(old.state_dict()), "no_box_sim")
    cm.block_loss(m(img), torch.tensor([[0, 3, 1], [3, 3, 3]])).backward()
    assert m.no_box_sim.grad is not None

    target = _matcher_target(cm, tmp_path, soft=True)
    target.model, target.per_block = m, True
    target.reset()
    m.forward = lambda x: torch.tensor([[[0.0, 20, 0, 5], [0.0, 1, 0, 20], [20.0, 0, 0, 5]]])
    for _ in range(5):
        out = target(OBS)
    assert torch.allclose(out.view(3, 3), torch.tensor([[0.0, 1, 0], [0, 0, 0], [1, 0, 0]]), atol=1e-4)
    rec = target.record(0, [1, -1, 0])
    assert rec["matcher_target_right"] == [1, 1, 1] and rec["matcher_target_bin"]["cylinder"] is None
    assert target.record(0, [1, 2, 0])["matcher_target_right"] == [1, 0, 1]
