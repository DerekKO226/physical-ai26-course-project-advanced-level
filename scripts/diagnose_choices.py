"""Separate physical failures and color-choice errors by role, object and target."""
from collections import Counter, defaultdict
from pathlib import Path

from check_pure_results import CONDITIONS, LABELS, read


def summarize(rows):
    counts = defaultdict(Counter)
    for row in rows:
        colors = row["factors"]["object_color"]
        freq = Counter(colors[b] for b in row["outcome"])
        for block, outcome in row["outcome"].items():
            color = colors[block]
            target = next((k for k in ("box_left", "box_center", "box_right") if colors[k] == color), "absent")
            for key in ("all", block, target, f"multiplicity_{freq[color]}"):
                counts[key][outcome] += 1
    return counts


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "docs" / "comparisons"
    print("model,setting,group,objects,correct,wrong_box,placement_error,not_grasped,held,on_table")
    for name in ("expert", "turns", "repeated"):
        for setting in CONDITIONS:
            path = root / f"{name}_{setting}.jsonl"
            if path.exists():
                for key, c in sorted(summarize(read(path, setting)).items()):
                    print(LABELS[name], setting, key, sum(c.values()), c["correct"], c["wrong_box"],
                          c["placement_error"], c["not_grasped"], c["held"], c["on_table"], sep=",")
