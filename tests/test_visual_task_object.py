"""The color axis and the specs, on fake datasets written from the planner's episodes."""

from dataclasses import replace
from pathlib import Path

import pytest
from rdflib import Graph

import color_verification  # noqa: F401
from color_matching.layout import BLOCK_RANGE, BLOCK_REFERENCE_XY, BLOCKS, TRAIN_COLORS
from color_matching.planner import CollectionPlanner
from data_verification import ingest_dataset, verify_store
from data_verification.graph import CP

SPECS = Path(__file__).parents[1] / "specs" / "toy_blocks_color_matching"
COLORS_SPEC = SPECS / "visual_task_object.ttl"


@pytest.fixture
def round_1():
    planner = CollectionPlanner(seed=0)
    return [planner.next() for _ in range(120)]


def verify(root, tmp_path, *specs):
    store, _ = ingest_dataset(root, stores=tmp_path / "stores")
    return verify_store(store, list(specs))


def messages(result):
    return [f.message for c in result.checks for f in c.violations] + [e for c in result.checks for e in c.errors]


def test_round_1_meets_every_spec(round_1, make_dataset, tmp_path):
    light = lambda i: (4600.0 + 400.0 * (i % 3), 5400.0 + 400.0 * (i % 2))  # noqa: E731
    result = verify(make_dataset(round_1, light=light), tmp_path, *sorted(SPECS.glob("*.ttl")))
    assert len(result.checks) == 3 and messages(result) == []


def test_missing_episode_is_reported(round_1, make_dataset, tmp_path):
    missing = "-".join(round_1[-1].block_colors)
    assert messages(verify(make_dataset(round_1[:-1]), tmp_path, COLORS_SPEC)) == [
        f"Color assignment {missing} has 1 episode(s); needs at least 2"
    ]


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda p: {"block_colors": (p.block_colors[0],) * 2 + p.block_colors[2:]}, "have the same color"),
        (lambda p: {"box_colors": ("white", *p.box_colors[1:])}, "no box has the color of"),
        (lambda p: {"block_colors": ("orange", *p.block_colors[1:])}, "outside the training palette"),
    ],
)
def test_scene_that_is_not_a_training_scene_is_reported(round_1, make_dataset, tmp_path, change, expected):
    plans = [replace(round_1[0], **change(round_1[0])), *round_1[1:]]
    assert any(expected in m for m in messages(verify(make_dataset(plans), tmp_path, COLORS_SPEC)))


def test_specs_match_the_layout():
    """The specs repeat the colors and the areas of color_matching/layout.py."""
    graph = Graph().parse(COLORS_SPEC)
    palette = {
        str(graph.value(c, CP.name)): tuple(float(graph.value(c, p)) for p in (CP.colorR, CP.colorG, CP.colorB))
        for c in graph.objects(None, CP.hasPaletteColor)
    }
    assert palette == TRAIN_COLORS

    graph = Graph().parse(SPECS / "object_pose.ttl")
    for block in BLOCKS:
        req = next(r for r, o in graph.subject_objects(CP.hasTaskObject) if str(graph.value(o, CP.name)) == block)
        area = graph.value(req, CP.hasAreaConfiguration)
        values = [float(graph.value(area, p)) for p in (CP.areaXMin, CP.areaXMax, CP.areaYMin, CP.areaYMax)]
        assert values == pytest.approx([v + d for v in BLOCK_REFERENCE_XY[block] for d in (-BLOCK_RANGE, BLOCK_RANGE)])
