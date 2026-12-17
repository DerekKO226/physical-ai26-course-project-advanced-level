import json
import runpy
from pathlib import Path

from color_matching.matching_schedule import manifest

report = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/summarize_matching.py"))["report"]


def test_separate_thresholds(tmp_path):
    def write(setting, plans, wins):
        with (tmp_path / f"{setting}.jsonl").open("w") as stream:
            for i, plan in enumerate(plans):
                targets = [plan["box_colors"].index(c) if c in plan["box_colors"] else -1 for c in plan["block_colors"]]
                actual = targets if i < wins else [None] * 3
                print(json.dumps(dict(episode=i, setting=setting, seed=42, plan=plan, targets=targets,
                                      actual=actual, success=i < wins, seconds=32 if i < wins and not setting.startswith("unmatched") else 60,
                                      checkpoint="test", stride=10, schedule_sha256="fixed", instruction="test")),
                      file=stream)
    settings = manifest()["settings"]
    for setting, plans in settings.items():
        write(setting, plans, 39 if setting == "one" else 50)
    assert not report(tmp_path)["passed"]
    write("one", settings["one"], 40)
    result = report(tmp_path)
    assert result["passed"]
    assert result["results"]["unmatched_3"]["completion"] is None
    assert result["results"]["unmatched_3"]["left_on_table"] == 1
    assert result["results"]["one"]["completion"] == 0.8
    assert result["results"]["one"]["matching"] == 1
    write("one", settings["one"][:40], 40)
    assert not report(tmp_path)["passed"]
