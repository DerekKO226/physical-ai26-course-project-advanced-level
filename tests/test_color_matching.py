"""Color schedule of Toy Blocks Color Matching (matching.color_case): coverage, balance and the same-color modes.

IsaacLab is not available here: the modules are loaded with minimal stand-ins (as in test_paired_layouts.py).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

TASKS = Path(__file__).resolve().parents[1] / "packages/simulator/src/simulator/tasks"


@pytest.fixture
def matching(monkeypatch):
    stubs = {}
    for name in ("isaaclab", "isaaclab.managers", "isaaclab.utils", "isaaclab.utils.math", "simulator", "simulator.tasks",
                 "simulator.tasks.toy_blocks_color_sorting"):
        stubs[name] = types.ModuleType(name)
    stubs["isaaclab.managers"].EventTermCfg = SimpleNamespace
    stubs["isaaclab.managers"].ManagerTermBase = type("T", (), {"__init__": lambda self, cfg, env: None})
    stubs["isaaclab.utils.math"].quat_apply_inverse = lambda q, v: v
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name, path in (("simulator.tasks.toy_blocks_color_sorting.sorting", TASKS / "toy_blocks_color_sorting/sorting.py"),
                       ("matching_under_test", TASKS / "toy_blocks_color_matching/matching.py")):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


def test_palettes_are_disjoint(matching):
    assert not set(matching.TRAIN_COLORS) & set(matching.NOVEL_COLORS)
    assert len(matching.TRAIN_COLOR_SETS) == len(matching.NOVEL_COLOR_SETS) == 10


def test_180_demonstrations_cover_every_case_three_times_and_every_bin(matching):
    eps = [matching.color_case("distinct", matching.TRAIN_COLOR_SETS, 11, i) for i in range(180)]
    for start in range(0, 180, 60):
        assert len({tuple(b.values()) for b, _ in eps[start:start + 60]}) == 60
    bins = {}
    for blocks, b in eps:
        assert set(blocks.values()) == set(b.values()) and len(set(b.values())) == 3
        order = list(b.values())
        for block, color in blocks.items():
            bins.setdefault((tuple(blocks.values()), block), []).append(order.index(color))
    assert all(sorted(v) == [0, 1, 2] for v in bins.values())


@pytest.mark.parametrize("sets", ["TRAIN_COLOR_SETS", "NOVEL_COLOR_SETS"])
def test_50_distinct_episodes_have_each_color_set_five_times(matching, sets):
    eps = [matching.color_case("distinct", getattr(matching, sets), 42, i) for i in range(50)]
    assert set(Counter(frozenset(b.values()) for b, _ in eps).values()) == {5}


def test_same_color_modes(matching):
    two = [matching.color_case("two_same", matching.TRAIN_COLOR_SETS, 42, i) for i in range(50)]
    assert all(sorted(Counter(b.values()).values()) == [1, 2] for b, _ in two)
    one = [matching.color_case("one_same", matching.TRAIN_COLOR_SETS, 42, i) for i in range(50)]
    assert all(len(set(b.values())) == 1 for b, _ in one)
    assert set(Counter(b["bridge"] for b, _ in one).values()) == {10}
    for blocks, bins in two + one:
        assert len(set(bins.values())) == 3 and set(blocks.values()) <= set(bins.values())
    where = Counter(list(bins.values()).index(blocks["bridge"]) for blocks, bins in one)
    assert len(where) == 3 and min(where.values()) >= 8


def test_recording_counts_episodes_over_envs_and_rollout_uses_the_episode_id(matching):
    env = SimpleNamespace(num_envs=4, device="cpu", cfg=SimpleNamespace(seed=11))
    cfg = SimpleNamespace(params={"color_sets": list(matching.TRAIN_COLOR_SETS), "mode": "distinct"})
    term = matching.assign_matching_colors(cfg, env)
    drawn = [term.draw(i % 4) for i in range(60)]
    assert drawn == [matching.color_case("distinct", matching.TRAIN_COLOR_SETS, 11, i) for i in range(60)]
    assert term.draw(2, None, 5) == drawn[5]


def test_unmatched_modes(matching):
    train = set(matching.TRAIN_COLORS)
    one = [matching.color_case("unmatched_1", matching.TRAIN_COLOR_SETS, 42, i) for i in range(50)]
    three = [matching.color_case("unmatched_3", matching.TRAIN_COLOR_SETS, 42, i) for i in range(50)]
    for eps, lone in ((one, 1), (three, 3)):
        for blocks, bins in eps:
            assert len(set(blocks.values())) == len(set(bins.values())) == 3 and set(blocks.values()) <= train
            assert sum(c not in bins.values() for c in blocks.values()) == lone
    assert all(set(bins.values()) <= train for _, bins in one)
    assert all(len(set(bins.values()) - train) == 1 for _, bins in three)
    cases = Counter((frozenset(b.values()), next(c for c in b.values() if c not in k.values())) for b, k in one)
    assert len(cases) == 30 and max(cases.values()) == 2
    assert set(Counter(frozenset(b.values()) for b, _ in three).values()) == {5}
    where = Counter(next(n for n, c in b.items() if c not in k.values()) for b, k in one)
    assert len(where) == 3 and min(where.values()) >= 8


def test_skip_demonstrations(matching):
    eps = [matching.color_case("skip", matching.TRAIN_COLOR_SETS, 12, i) for i in range(96)]
    left = [tuple(n for n, c in b.items() if c not in k.values()) for b, k in eps]
    assert all(len(set(left[i:i + 4])) == 1 for i in range(0, 96, 4))  # the envs of a round share one timeline
    assert sorted(Counter(left).values()) == [8, 8, 8, 12, 20, 20, 20]
    for (blocks, bins), out in zip(eps, left):
        assert len(set(blocks.values())) == 3 and out
        assert set(blocks.values()) | set(bins.values()) <= set(matching.TRAIN_COLORS)
        assert len(set(bins.values())) == (2 if len(out) == 3 else 3)
    assert len({tuple(b.values()) for (b, _), o in zip(eps, left) if len(o) == 1}) == 60


def test_success_with_a_block_that_has_no_box(matching):
    import torch

    sorting = sys.modules["simulator.tasks.toy_blocks_color_sorting.sorting"]
    n = 5
    body = lambda p: SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor(p), root_quat_w=torch.zeros(n, 4)))
    table = [0.0, 1.0, 0.02]
    scene = {f"bin_{k + 1}": body([[k * 1.0, 0.0, 0.0]] * n) for k in range(3)}
    # env 0 all right, 1 the block without a box is in one, 2 it is held up, 3 before the end, 4 a wrong box for cylinder
    scene["bridge"] = body([table, [2.0, 0.0, 0.02], [0.0, 1.0, 0.2], table, table])
    scene["cylinder"] = body([[1.0, 0.0, 0.02]] * 4 + [[2.0, 0.0, 0.02]])
    scene["triangle"] = body([[0.0, 0.0, 0.02]] * n)
    env = SimpleNamespace(num_envs=n, device="cpu", scene=scene, max_episode_length=3600,
                          episode_length_buf=torch.tensor([3600, 3600, 3600, 3599, 3600]),
                          sorting_target_bin=torch.tensor([[-1, 1, 0]] * n))
    r = {"x_range": (-0.1, 0.1), "y_range": (-0.1, 0.1), "z_range": (0.0, 0.1)}
    assert sorting.all_blocks_sorted(env, **r).tolist() == [True, False, False, False, False]
    assert sorting.blocks_in_bins(env, **r)[3].tolist() == [True, True, True]
    # against a wall: outside the range of success, still within the outer walls; on the table just outside them
    scene["bridge"].data.root_pos_w[0] = torch.tensor([2.11, 0.0, 0.03])
    assert sorting.all_blocks_sorted(env, **r).tolist() == [False] * n
    scene["bridge"].data.root_pos_w[0] = torch.tensor([2.12, 0.0, 0.02])
    assert sorting.all_blocks_sorted(env, **r)[0]
    env.sorting_target_bin = torch.tensor([[2, 1, 0]] * n)  # every block has a box: no waiting for the end
    assert sorting.all_blocks_sorted(env, **r).tolist() == [False, True, False, False, False]
