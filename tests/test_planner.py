from collections import Counter

import pytest

from color_matching.layout import BLOCK_HEIGHT, BLOCK_RANGE, BLOCK_REFERENCE_XY, BLOCKS, OOD_COLORS, TRAIN_COLORS, block_heights
from color_matching.planner import (
    CASES,
    CollectionPlanner,
    ReplayPlanner,
    grid_cell,
    read_episode_plans,
    read_recorded_episodes,
)


def collect(planner):
    plans = []
    while planner.remaining:
        plans.append(planner.next())
    return plans


def test_color_sets_do_not_overlap():
    assert not set(TRAIN_COLORS.values()) & set(OOD_COLORS.values())


def test_round_1_covers_every_case_and_cell():
    plans = collect(CollectionPlanner(seed=0))
    assert len(CASES) == 60 and len(plans) == 120
    assert set(Counter(p.block_colors for p in plans).values()) == {2}
    assert all(sorted(p.box_colors) == sorted(p.block_colors) and len(set(p.box_colors)) == 3 for p in plans)
    for i, block in enumerate(BLOCKS):
        assert all(abs(v - r) <= BLOCK_RANGE for p in plans for v, r in zip(p.block_xy[i], BLOCK_REFERENCE_XY[block]))
        cells = Counter(grid_cell(block, p.block_xy[i]) for p in plans)
        assert len(cells) == 9 and min(cells.values()) >= 13


def test_box_order_does_not_follow_the_blocks():
    plans = collect(CollectionPlanner(seed=0))
    orders = Counter(tuple(p.box_colors.index(c) for c in p.block_colors) for p in plans)
    assert len(orders) == 6


def test_failed_episode_is_planned_again_and_surplus_is_not_needed():
    planner = CollectionPlanner(seed=0)
    failed = planner.next()
    planner.retry(failed)
    assert planner.remaining == 120
    assert Counter(p.block_colors for p in collect(planner))[failed.block_colors] == 2
    surplus = planner.next()
    assert not surplus.needed
    planner.retry(surplus)
    assert planner.remaining == 0


def test_round_2_continues_from_the_dataset(make_dataset):
    first = collect(CollectionPlanner(seed=0))
    recorded = read_recorded_episodes(make_dataset(first[:100]))
    assert [e.block_colors for e in recorded] == [p.block_colors for p in first[:100]]
    assert CollectionPlanner(1, 2, recorded).remaining == 20

    second = collect(CollectionPlanner(1, 3, recorded))
    assert len(second) == 80
    assert set(Counter(p.block_colors for p in first[:100] + second).values()) == {3}


def test_shape_sets():
    assert block_heights("mixed") == BLOCK_HEIGHT == {"bridge_block": 0.048, "cylinder_block": 0.036, "triangle_block": 0.050}
    assert block_heights("all_bridge") == {b: 0.048 for b in BLOCKS}


def source_plans(make_dataset, n=120):
    first = collect(CollectionPlanner(seed=0))[:n]
    return first, read_episode_plans(make_dataset(first, light=lambda i: (4500.0 + i, 5300.0 + i)))


def test_replay_reads_the_scenes_of_the_source(make_dataset):
    first, plans = source_plans(make_dataset)
    assert [p.source_episode for p in plans] == list(range(120))
    for original, read in zip(first, plans):
        assert (read.block_colors, read.box_colors, read.needed) == (original.block_colors, original.box_colors, True)
        assert [v for xy in read.block_xy for v in xy] == pytest.approx([v for xy in original.block_xy for v in xy])
    assert [p.light for p in plans[:2]] == [(4500.0, 5300.0), (4501.0, 5301.0)]


def test_replay_continues_in_order_and_retries_the_same_scene(make_dataset):
    _, plans = source_plans(make_dataset)
    planner = ReplayPlanner(plans, start=100)
    assert planner.remaining == 20
    failed = planner.next()
    assert failed.source_episode == 100
    planner.retry(failed)
    planner.retry(CollectionPlanner(seed=0).next())  # a scene of another planner: ignored
    assert [p.source_episode for p in collect(planner)] == list(range(100, 120))
    surplus = planner.next()
    assert not surplus.needed
    planner.retry(surplus)
    assert planner.remaining == 0 and planner.stopped_at is None


def test_replay_stops_instead_of_skipping_a_scene_that_keeps_failing(make_dataset):
    _, plans = source_plans(make_dataset)
    planner = ReplayPlanner(plans, start=5, max_attempts=3)
    for _ in range(3):
        plan = planner.next()
        assert plan.source_episode == 5
        planner.retry(plan)
    assert planner.remaining == 0 and planner.stopped_at == 5
    assert not planner.next().needed
