"""Report four independent 40/50 gates with Wilson intervals. No silent pooling of trials."""
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from color_matching.matching_schedule import SETTINGS, scenes, GATES, target_indices


def summarize(rows, setting):
    plans = scenes(setting)
    if not rows or len(rows) > 50:
        raise ValueError("Expected 1..50 rows")
    correct = placed = 0
    times = []
    for i, row in enumerate(rows):
        if row["episode"] != i or row["setting"] != setting or row["seed"] != 42:
            raise ValueError("Missing or mismatched episode")
        if row["plan"] != json.loads(json.dumps(asdict(plans[i]))):
            raise ValueError("Schedule mismatch")
        targets = target_indices(plans[i])
        actual = row["actual"]
        if len(actual) != 3 or any(x not in (None, 0, 1, 2) and not (x == -1 and t == -1) for x,t in zip(actual, targets)):
            raise ValueError("Invalid placements")
        if row["targets"] != targets or (actual == targets) != row["success"]:
            raise ValueError("Inconsistent result")
        if not 0 < row["seconds"] <= 60.001:
            raise ValueError("Invalid episode duration")
        if row["success"]:
            times.append(row["seconds"])
        correct += sum(a == t and t >= 0 for a, t in zip(actual, targets))
        placed += sum(a in (0,1,2) for a in actual)
    n = len(rows)
    p = len(times) / n
    z = 1.95996398454
    half = z * math.sqrt(p * (1 - p) / n + z*z/(4*n*n))
    interval = [(p + z*z/(2*n) + sign*half)/(1+z*z/n) for sign in (-1, 1)]
    return dict(episodes=n, successes=len(times), rate=p, wilson95=interval,
                matching=correct / placed if placed else None, completion=placed / (3*n),
                mean_success_seconds=mean(times) if times else None,
                passed=(len(times) >= 40 if n == 50 and setting in GATES else None))


def report(root):
    result = {}
    signatures = set()
    for setting in SETTINGS:
        path = root / f"{setting}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        signatures.update((r["checkpoint"], r["stride"], r["schedule_sha256"], r["instruction"],
                           r.get("front_features"), r.get("matcher_sha256"),
                           r.get("space_releases", False), r.get("reject_threshold")) for r in rows)
        result[setting] = summarize(rows, setting)
    if len(signatures) != 1:
        raise ValueError("Missing or inconsistent run identity")
    if "id" in result:
        for key in result.keys() - {"id"}:
            result[key]["gap"] = result["id"]["rate"] - result[key]["rate"]
    return dict(results=result, passed=all(result.get(k, {}).get("passed") for k in GATES))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
