"""Offline audit of paired 50-episode experiments. No simulator or GPU required."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path

CONDITIONS = ("in_distribution", "ood_color", "same_color_2", "same_color_1",
              "unmatched_1", "unmatched_3")
LABELS = {"aligned": "Aligned", "vision": "Vision120", "diverse": "Vision360",
          "turns": "Turns360", "expert": "Aligned360", "repeated": "Repeated24"}


def read(path, setting):
    header, *rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    assert header["seed"] == 42 and header["setting"] == setting
    assert header["episode_length_s"] == 60
    assert [r["episode"] for r in rows] == list(range(50))
    for r in rows:
        assert len(r["outcome"]) == 3
        assert r["status"] in {"succeeded", "failed"}
        assert (r["status"] == "succeeded") == all(
            v in {"correct", "on_table"} for v in r["outcome"].values())
    return rows


def compare(left, right):
    assert len(left) == len(right) == 50
    for a, b in zip(left, right):
        for k in ("episode", "instruction", "factors"):
            assert a[k] == b[k], (a["episode"], k)
    gain = sum(a["status"] == "failed" and b["status"] == "succeeded" for a, b in zip(left, right))
    loss = sum(a["status"] == "succeeded" and b["status"] == "failed" for a, b in zip(left, right))
    n = gain + loss
    # Exact two-sided McNemar test on discordant pairs. Exploratory only.
    p = min(1., 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
    return gain, loss, p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true", help="Require both finalists on all six conditions")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "docs" / "comparisons"
    for setting in CONDITIONS:
        ref = None
        for key, name in LABELS.items():
            path = root / f"{key}_{setting}.jsonl"
            if not path.exists():
                required = (setting == CONDITIONS[0] and key != "repeated") or (
                    args.complete and (key in ("turns", "expert") or
                                       (key == "repeated" and setting in CONDITIONS[2:4])))
                if required:
                    raise FileNotFoundError(path)
                continue
            rows = read(path, setting)
            if key == "repeated":
                ref = read(root / f"expert_{setting}.jsonl", setting)
                ref_name = LABELS["expert"]
            elif ref is None:
                ref = rows
                ref_name = name
            gain, loss, p = compare(ref, rows)
            outcomes = Counter(v for r in rows for v in r["outcome"].values())
            score = sum(r["status"] == "succeeded" for r in rows)
            print(f"{setting} {name} {score}/50 vs {ref_name} +{gain} -{loss} p={p:.4g} {dict(outcomes)}")


if __name__ == "__main__":
    main()
