"""Was the exact color layout of a seen test scene demonstrated? Splits the success of color-matching rollouts by whether
some demonstration has the same block colors (shape by shape) in the same box order.
Usage: .venv/bin/python notes/act/raw/advanced/seen_layouts.py DATASET_DIR LOG.jsonl [...]"""
import ast, glob, json, sys
import pandas as pd
O = ("bridge", "cylinder", "triangle", "bin_1", "bin_2", "bin_3")
files = sorted(glob.glob(sys.argv[1] + "/data/**/*.parquet", recursive=True))
cols = [c for c in pd.read_parquet(files[0]).columns if c.startswith("object_color") or c == "episode_index"]
first = pd.concat(pd.read_parquet(f, columns=cols) for f in files).groupby("episode_index").first()
name = {o: next(c for c in cols if c.split(".")[-1] == o) for o in O}
tree = ast.parse(open("packages/simulator/src/simulator/tasks/toy_blocks_color_sorting/sorting.py").read())
palette = next(ast.literal_eval(n.value) for n in tree.body if getattr(n, "target", None) is not None and getattr(n.target, "id", "") == "PALETTE"
               or isinstance(n, ast.Assign) and n.targets[0].id == "PALETTE")  # the dataset has linear RGB, the logs have names


def color(v):
    hit = [k for k, c in palette.items() if max(abs(a - b) for a, b in zip(c, v)) < 1e-3]
    assert len(hit) == 1, (v, hit)
    return hit[0]


demos = {tuple(color(r[name[o]]) for o in O) for _, r in first.iterrows()}
print(f"{len(first)} demonstrations, {len(demos)} different layouts, e.g. {next(iter(demos))}")
for path in sys.argv[2:]:
    n = {True: [0, 0], False: [0, 0]}
    for e in map(json.loads, open(path)):
        if e.get("type") == "episode":
            q = e["progress"]; key = tuple({**q["block_colors"], **q["bin_colors"]}[o] for o in O)
            n[key in demos][0] += e["status"] == "succeeded"; n[key in demos][1] += 1
    print(path.split("/")[-1], f"layout demonstrated {n[True][0]}/{n[True][1]}, not demonstrated {n[False][0]}/{n[False][1]}")
