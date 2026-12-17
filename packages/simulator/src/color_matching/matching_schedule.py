from dataclasses import asdict
from .evaluation import eval_plan

SETTINGS = dict(id="in_distribution", ood="ood_color", two="same_color_2", one="same_color_1",
                unmatched_1="unmatched_1", unmatched_3="unmatched_3")
GATES = ("id", "ood", "two", "one")


def target_indices(plan):
    return [plan.box_colors.index(c) if c in plan.box_colors else -1 for c in plan.block_colors]


def scenes(setting, seed=42):
    return [eval_plan(SETTINGS[setting], seed, i) for i in range(50)]


def manifest(seed=42):
    return {"seed": seed, "settings": {s: [asdict(p) for p in scenes(s, seed)] for s in SETTINGS}}


if __name__ == "__main__":
    import json
    print(json.dumps(manifest(), sort_keys=True, separators=(",", ":")))
