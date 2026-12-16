"""The evaluation tests: their scenes, eval/evaluation.ttl, the SHACL check of outcome logs, the metrics, and compare."""

import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from rdflib import Graph

import color_verification  # noqa: F401
from color_matching.evaluation import EPISODES, SEED, SETTINGS, combinations, eval_plan, train_dataset
from color_matching.layout import BLOCK_HEIGHT, BLOCKS, BOXES, COLORS
from color_matching.planner import CollectionPlanner
from color_verification.evaluation import check_logs, metrics, read_log, report, wilson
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


def write_log(path, setting, scenes, seed=SEED, outcome=None, length=60.0, shapes=None, trained_on=None):
    header = {"setting": setting, "seed": seed, "argv": ["rollout.py"], "episode_length_s": length}
    if shapes:  # logs written before the field existed have none
        header["shapes"] = shapes
    if trained_on:
        header["train_dataset"] = trained_on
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


def test_report_keeps_the_all_bridge_ablation_apart(tmp_path):
    mixed = write_log(tmp_path / "mixed.jsonl", "in_distribution", plans("in_distribution"))
    bridge = write_log(tmp_path / "bridge.jsonl", "in_distribution", plans("in_distribution"), shapes="all_bridge")
    logs = [read_log(mixed), read_log(bridge)]
    assert [(log.shapes, log.group) for log in logs] == [
        ("mixed", "(no checkpoint)"),
        ("all_bridge", "(no checkpoint) (shapes: all_bridge)"),
    ]
    assert messages([mixed, bridge]) == []
    text = report(logs, list(SETTINGS), [])
    assert "## (no checkpoint)\n" in text and "## (no checkpoint) (shapes: all_bridge)\n" in text


def test_report_names_the_training_dataset(tmp_path):
    repo = "taica-physical-ai-2026fw/toy-blocks-color-matching-01-all-bridge"
    known = write_log(tmp_path / "known.jsonl", "in_distribution", plans("in_distribution"), trained_on=repo)
    unknown = write_log(tmp_path / "unknown.jsonl", "in_distribution", plans("in_distribution"), shapes="all_bridge")
    logs = [read_log(known), read_log(unknown)]
    assert [log.train_dataset for log in logs] == [repo, None]
    assert messages([known, unknown]) == []  # the new header field does not upset the spec check
    text = report(logs, list(SETTINGS), [])
    assert f"## (no checkpoint)\n\nTrained on [{repo}](https://huggingface.co/datasets/{repo})\n" in text
    assert "## (no checkpoint) (shapes: all_bridge)\n\nTrained on unknown\n" in text


def test_train_dataset_reads_the_checkpoint(tmp_path):
    repo = "taica-physical-ai-2026fw/toy-blocks-color-matching-01"
    (tmp_path / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": repo}}))
    assert train_dataset(tmp_path) == train_dataset(str(tmp_path)) == repo
    assert train_dataset(tmp_path / "missing") is None
    assert train_dataset("(no checkpoint)") is None
    assert train_dataset(None) is None


def test_run_eval_runs_every_test_with_both_shape_sets():
    script = (ROOT / "scripts" / "run_eval.sh").read_text()
    listed = re.search(r"^SETTINGS=\(([^)]*)\)", script, re.MULTILINE).group(1).split()
    assert listed == list(SETTINGS)
    for prefix in ("", "all_bridge_"):
        assert all((ROOT / "eval" / f"color_matching_{prefix}{setting}_eval.py").is_file() for setting in listed)
