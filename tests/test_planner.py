from collections import Counter

from color_matching.layout import BLOCK_RANGE, BLOCK_REFERENCE_XY, BLOCKS, OOD_COLORS, TRAIN_COLORS
from color_matching.planner import CASES, CollectionPlanner, grid_cell, read_recorded_episodes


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
