from collections import Counter
import pytest

from color_matching.matching_schedule import SETTINGS, scenes
from color_matching.layout import TRAIN_COLORS, OOD_COLORS
from color_matching.planner import CollectionPlanner, EpisodePlan, RecordedEpisode


def test_frozen_scenes_and_distractors():
    for setting, n in zip(SETTINGS, [3, 3, 2, 1]):
        plans = scenes(setting)
        assert plans == scenes(setting, 42) and plans != scenes(setting, 43)
        assert len(plans) == 50
        counts = Counter(tuple(sorted(p.block_colors)) for p in plans)
        assert len(counts) == ({1:5,2:20,3:10}[n])
        assert max(counts.values()) - min(counts.values()) <= 1
        for i, p in enumerate(plans):
            assert len(set(p.block_colors)) == n
            assert len(set(p.box_colors)) == 3
            assert set(p.box_colors) <= (OOD_COLORS if setting == "ood" else TRAIN_COLORS).keys()
            assert set(p.block_colors) <= set(p.box_colors)
            assert p.block_xy == scenes(setting)[i].block_xy


def test_reject_unreachable_or_ambiguous_target():
    for colors in (("blue", "green", "yellow"), ("red", "red", "green")):
        with pytest.raises(ValueError):
            EpisodePlan(("red",) * 3, colors, ((0, 0),) * 3).validate_collection()


def test_coverage_after_resume():
    planner = CollectionPlanner(42)
    first = [planner.next() for _ in range(120)]
    recorded = [RecordedEpisode(p.block_colors, p.block_xy, p.box_colors) for p in first]
    second = CollectionPlanner(42, 3, recorded)
    complete = first + [second.next() for _ in range(60)]
    assert len({(p.block_colors, p.box_colors) for p in complete}) == 180
    assert len({tuple(p.box_colors.index(c) for c in p.block_colors) for p in complete}) == 6


def test_full_factorial_after_retry():
    planner = CollectionPlanner(71, 6)
    planner.retry(planner.next())
    plans = [planner.next() for _ in range(360)]
    assert len({(p.block_colors, p.box_colors) for p in plans}) == 360
    assert all(sorted(p.block_colors) == sorted(p.box_colors) for p in plans)
    assert not planner.remaining


def test_shared_box_training():
    from collections import Counter
    from color_matching.planner import SharedBoxPlanner
    planner = SharedBoxPlanner(137)
    planner.retry(planner.next())
    plans = [planner.next() for _ in range(24)]
    assert not planner.remaining and not planner.next().needed
    assert len({(p.block_colors, p.box_colors) for p in plans}) == 24
    assert Counter(len(set(p.block_colors)) for p in plans) == {1: 12, 2: 12}
