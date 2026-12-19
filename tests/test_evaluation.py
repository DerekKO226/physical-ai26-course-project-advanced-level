"""The evaluation tests: their scenes, eval/evaluation.ttl, the SHACL check of outcome logs, the metrics, and compare."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from rdflib import Graph

import color_verification  # noqa: F401
from color_matching.evaluation import EPISODES, SEED, SETTINGS, combinations, eval_plan
from color_matching.layout import BLOCK_HEIGHT, BLOCKS, BOXES, COLORS
from color_matching.planner import CollectionPlanner
from color_verification.evaluation import (
    box_choice,
    box_choice_report,
    check_logs,
    compare_report,
    mcnemar,
    metrics,
    read_log,
    training_counts,
    wilson,
)
from data_verification import compare_store, ingest_dataset
from data_verification.graph import CP

ROOT = Path(__file__).parents[1]
PLAN = ROOT / "eval" / "evaluation.ttl"


def plans(setting, n=EPISODES, seed=SEED):
    return [eval_plan(setting, seed, i) for i in range(n)]


@pytest.mark.parametrize("setting", SETTINGS)
def test_scenes_follow_their_test(setting):
    palette, k, unmatched, fill = SETTINGS[setting]
    scenes = plans(setting)
    assert scenes == plans(setting)  # the same for every model and run
    no_box_colors = [tuple(sorted(set(p.block_colors) - set(p.box_colors))) for p in scenes]
    counts = Counter((tuple(sorted(p.block_colors)), m) for p, m in zip(scenes, no_box_colors))
    assert set(counts) == set(combinations(setting)) and max(counts.values()) - min(counts.values()) <= 1
    for p, m in zip(scenes, no_box_colors):
        assert set(p.block_colors) <= set(palette) and set(p.box_colors) <= set(palette + fill)
        assert len(set(p.block_colors)) == k and len(set(p.box_colors)) == len(BOXES) and len(m) == unmatched


def test_plan_file_matches_the_code():
    graph = Graph().parse(PLAN)
    plan = next(graph.subjects(CP.hasSetting))
    assert (int(graph.value(plan, CP.episodes)), int(graph.value(plan, CP.seed))) == (EPISODES, SEED)
    declared = {}
    for setting in graph.objects(plan, CP.hasSetting):
        palette, fill = ({
            str(graph.value(c, CP.name)): tuple(float(graph.value(c, p)) for p in (CP.colorR, CP.colorG, CP.colorB))
            for c in graph.objects(setting, prop)
        } for prop in (CP.hasPaletteColor, CP.hasFillColor))
        assert all(COLORS[name] == rgb for name, rgb in {**palette, **fill}.items())
        k, unmatched = (int(graph.value(setting, p) or 0) for p in (CP.distinctBlockColors, CP.unmatchedColors))
        declared[str(graph.value(setting, CP.name))] = (tuple(sorted(palette)), k, unmatched, tuple(sorted(fill)))
    assert declared == SETTINGS


def write_log(path, setting, scenes, seed=SEED, outcome=None, length=60.0, box=None, argv=("rollout.py",)):
    header = {"setting": setting, "seed": seed, "argv": list(argv), "episode_length_s": length}
    lines = [{"type": "header", "version": 1, **header}]
    for i, p in enumerate(scenes):
        outcomes = outcome(i) if outcome else {b: "correct" for b in BLOCKS}
        lines.append({
            "type": "episode",
            "episode": i,
            "status": "succeeded" if set(outcomes.values()) <= {"correct", "on_table"} else "failed",
            "factors": {
                "object_position": {b: [*xy, BLOCK_HEIGHT[b] / 2] for b, xy in zip(BLOCKS, p.block_xy)},
                "lighting": {"light": [5000.0, 5600.0]},
                "object_color": dict(zip(BLOCKS + BOXES, p.block_colors + p.box_colors)),
            },
            "outcome": outcomes,
            **({"box": box(i, p)} if box else {}),
            "time_s": 26.0 if set(outcomes.values()) == {"correct"} else None,
        })
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def messages(logs):
    return [f.message for f in check_logs(PLAN, [read_log(p) for p in logs])]


def test_logs_of_every_test_pass(tmp_path):
    logs = [write_log(tmp_path / f"{s}.jsonl", s, plans(s)) for s in SETTINGS]
    assert messages(logs) == []


@pytest.mark.parametrize(
    "setting, change, expected",
    [
        ("in_distribution", lambda s: s[:-1], "49 counted episode(s); every test has 50"),
        ("ood_color", lambda s: [replace(s[0], block_colors=("red", *s[0].block_colors[1:])), *s[1:]], "not a color of its test"),
        ("same_color_1", lambda s: [replace(s[0], block_colors=("red", "red", "blue")), *s[1:]], "the blocks have 2 different color(s)"),
        ("same_color_2", lambda s: [replace(s[0], box_colors=(s[0].box_colors[0],) * 3), *s[1:]], "two boxes have the same color"),
        ("in_distribution", lambda s: [replace(s[0], box_colors=("blue", "green", "yellow")), *s[1:]], "have no box; the test has 0"),
        ("unmatched_1", lambda s: [replace(s[0], box_colors=tuple(sorted(set(s[0].block_colors)))), *s[1:]], "0 block color(s) have no box; the test has 1"),
        ("in_distribution", lambda s: [replace(s[0], box_colors=(*s[0].box_colors[:2], "white")), *s[1:]], "uses 'white', which is not a color"),
        ("in_distribution", lambda s: [s[0]] * 50, "the counts must differ by at most one"),
    ],
)
def test_log_that_breaks_its_test_is_reported(tmp_path, setting, change, expected):
    assert any(expected in m for m in messages([write_log(tmp_path / "log.jsonl", setting, change(plans(setting)))]))


def test_wrong_seed_and_time_limit_are_reported(tmp_path):
    log = write_log(tmp_path / "log.jsonl", "in_distribution", plans("in_distribution"), seed=7, length=10.0)
    assert messages([log]) == ["Episodes of 10.0 s; every test allows 60.0 s", "Seed 7; the tests use seed 42"]


def test_metrics(tmp_path):
    outcomes = [
        {b: "correct" for b in BLOCKS},
        dict(zip(BLOCKS, ("correct", "wrong_box", "not_grasped"))),
        dict(zip(BLOCKS, ("correct", "held", "not_grasped"))),
        dict(zip(BLOCKS, ("placement_error", "dropped", "not_grasped"))),
    ]
    log = write_log(tmp_path / "log.jsonl", "same_color_1", plans("same_color_1", 4), outcome=outcomes.__getitem__)
    m = metrics(read_log(log).runs)
    assert (m.episodes, m.successes, m.blocks, m.in_a_box, m.in_its_box, m.times) == (4, 1, 12, 7, 6, [26.0])
    assert m.failures == Counter({"wrong box": 1, "timeout": 1, "placement error": 1})
    assert (m.in_any_box, m.unmatched, m.on_table) == (7, 0, 0)


def test_metrics_of_blocks_without_a_box(tmp_path):
    scenes = plans("unmatched_1", 2)
    unmatched_block = [next(b for b, c in zip(BLOCKS, p.block_colors) if c not in p.box_colors) for p in scenes]
    outcomes = [  # the unmatched block on the table, then in a box
        {b: "on_table" if b == unmatched_block[0] else "correct" for b in BLOCKS},
        {b: "wrong_box" if b == unmatched_block[1] else "correct" for b in BLOCKS},
    ]
    log = write_log(tmp_path / "log.jsonl", "unmatched_1", scenes, outcome=outcomes.__getitem__)
    m = metrics(read_log(log).runs)
    assert (m.blocks, m.in_a_box, m.in_its_box, m.in_any_box, m.unmatched, m.on_table) == (4, 4, 4, 5, 2, 1)
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)


def test_compare_marks_whether_the_training_data_has_the_assignment(make_dataset, tmp_path):
    planner = CollectionPlanner(seed=0)
    store, _ = ingest_dataset(make_dataset([planner.next() for _ in range(120)]), stores=tmp_path / "stores")
    spec = ROOT / "specs" / "toy_blocks_color_matching" / "visual_task_object.ttl"
    seen = write_log(tmp_path / "seen.jsonl", "in_distribution", plans("in_distribution", 4))
    unseen = write_log(tmp_path / "unseen.jsonl", "same_color_1", plans("same_color_1", 4))
    for log, covered in ((seen, True), (unseen, False)):
        comparison = compare_store(store, [spec], [log], write=False).comparisons[0]
        assert comparison.errors == [] and comparison.axes[0].run_covered == {i: covered for i in range(4)}


def target_boxes(p):
    """Block -> the box of its color in scene ``p`` (every block color has a box)."""
    return {b: BOXES[p.box_colors.index(c)] for b, c in zip(BLOCKS, p.block_colors)}


def test_logs_with_the_box_field_pass(tmp_path):
    log = write_log(tmp_path / "log.jsonl", "in_distribution", plans("in_distribution"), box=lambda i, p: target_boxes(p))
    assert messages([log]) == []


def test_box_choice(tmp_path):
    scenes = plans("in_distribution", 5)
    bridge, cylinder, triangle = BLOCKS

    def box(i, p):
        t = target_boxes(p)
        return [
            t,  # all right
            {**t, cylinder: t[triangle], triangle: t[cylinder]},  # two swapped
            {bridge: t[cylinder], cylinder: t[triangle], triangle: t[bridge]},  # three shifted
            {**t, triangle: t[bridge]},  # two in one box
            {**t, triangle: None},  # not all in a box
        ][i]

    c = box_choice(read_log(write_log(tmp_path / "log.jsonl", "in_distribution", scenes, box=box)).runs)
    assert c.assignments == Counter({k: 1 for k in ("all right", "two swapped", "three shifted", "two in one box", "not all in a box")})
    assert c.per_block == {bridge: (4, 5), cylinder: (3, 5), triangle: (1, 4)}
    assert sum(c.confusion.values()) == 14 and sum(right for right, _ in c.per_position.values()) == 8
    position = {"box_left": "left", "box_center": "center", "box_right": "right"}
    shifted = {(position[target_boxes(scenes[2])[b]], position[box(2, scenes[2])[b]]) for b in BLOCKS}
    assert all(c.confusion[pair] >= 1 for pair in shifted)


@pytest.mark.parametrize("setting", ["same_color_2", "same_color_1"])
def test_box_choice_has_no_assignment_when_blocks_share_a_color(tmp_path, setting):
    scenes = plans(setting)
    log = write_log(tmp_path / "log.jsonl", setting, scenes, box=lambda i, p: dict(zip(BLOCKS, BOXES)))  # one block per box
    c = box_choice(read_log(log).runs)
    assert c.assignments == Counter()
    right = sum(box == target_boxes(p)[b] for p in scenes for b, box in zip(BLOCKS, BOXES))
    assert sum(r for r, _ in c.per_block.values()) == right and sum(n for _, n in c.per_block.values()) == 150


def test_training_counts(make_dataset):
    scenes = plans("in_distribution", 6)
    by_color, by_block = training_counts(make_dataset(scenes))
    assert sum(by_color.values()) == sum(by_block.values()) == 18
    position = {"box_left": "left", "box_center": "center", "box_right": "right"}
    expected = Counter((b, position[box]) for p in scenes for b, box in target_boxes(p).items())
    assert by_block == expected


def test_mcnemar_and_compare(tmp_path):
    scenes = plans("in_distribution", 20)

    def first(n):  # the first n episodes succeed, the others have a block in the wrong box
        return lambda i: {b: "correct" if i < n or b != BLOCKS[0] else "wrong_box" for b in BLOCKS}

    a = write_log(tmp_path / "a.jsonl", "in_distribution", scenes, outcome=first(10))
    b = write_log(
        tmp_path / "b.jsonl", "in_distribution", scenes,
        argv=("rollout.py", "--policy_checkpoint_path", "act", "--policy_action_horizon", "50"),
        outcome=first(5),
    )
    assert mcnemar(read_log(a).runs, read_log(b).runs) == (5, 0, pytest.approx(0.0625))
    assert mcnemar(read_log(a).runs, read_log(a).runs) == (0, 0, 1.0)
    assert read_log(b).policy == "act, action horizon 50"
    text = compare_report(read_log(a), read_log(b))
    assert "p = 0.0625" in text and "act, action horizon 50" in text
    with pytest.raises(ValueError):
        compare_report(read_log(a), read_log(write_log(tmp_path / "c.jsonl", "same_color_1", plans("same_color_1", 2))))


def test_box_choice_report_skips_logs_without_the_field(tmp_path):
    old = write_log(tmp_path / "old.jsonl", "in_distribution", plans("in_distribution", 3))
    new = write_log(tmp_path / "new.jsonl", "in_distribution", plans("in_distribution", 3), box=lambda i, p: target_boxes(p))
    assert box_choice_report([read_log(old)]) == ""
    assert "Episodes by assignment" in box_choice_report([read_log(old), read_log(new)])
