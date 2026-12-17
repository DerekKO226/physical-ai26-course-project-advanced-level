"""Check the recording of demonstrations that leave blocks without a box on the table (mode "skip" of the Color Matching
task's matching.py). Last line is "OK" when nothing is wrong.

Per episode: colors constant and from the five training colors, three different block colors; a block with a box of its
color ends in that box, a block without one has not moved; the gripper closes once per block that has a box; arm joint
jumps; the longest static stretch before the way home; the arm holds the start pose at the end. Prints how often each
set of blocks is left out.
Usage (WSL, repo root): .venv/bin/python notes/act/raw/advanced/check_skip.py datasets/local/<ds> [--min_episodes 90]"""
import argparse, glob
from collections import Counter
import numpy as np, pandas as pd

TRAIN = {"red": (0.75, 0.04, 0.04), "yellow": (0.85, 0.65, 0.02), "green": (0.05, 0.50, 0.06), "blue": (0.04, 0.12, 0.80),
         "purple": (0.42, 0.06, 0.62)}
BLOCKS, BINS = ("bridge", "cylinder", "triangle"), ("bin_1", "bin_2", "bin_3")
BIN_XY = np.array([(3.47, 0.70), (3.30, 0.70), (3.13, 0.70)])
TAIL = 300  # frames of the way home (150) and the hold (150)
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--min_episodes", type=int, default=90)
a = ap.parse_args()
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.root}/data/**/*.parquet", recursive=True))], ignore_index=True)
problems, out, lengths = [], Counter(), {}
for e, x in d.groupby("episode_index"):
    bad = lambda m: problems.append(f"episode {e}: {m}")
    name = {}
    for k in BLOCKS + BINS:
        c = np.stack(x[f"object_color.{k}"])
        n = min(TRAIN, key=lambda t: np.abs(np.array(TRAIN[t]) - c[0]).max())
        if np.abs(c - c[0]).max() > 1e-4 or np.abs(np.array(TRAIN[n]) - c[0]).max() > 0.02:
            bad(f"{k}: color changes or is no training color")
        name[k] = n
    if len({name[b] for b in BLOCKS}) != 3:
        bad("two blocks share a color")
    boxes = [name[k] for k in BINS]
    left = tuple(b for b in BLOCKS if name[b] not in boxes)
    out[left] += 1
    lengths.setdefault(left, set()).add(len(x))
    for b in BLOCKS:
        p = np.stack(x[f"object_position.{b}"])
        if b in left:
            if np.abs(p - p[0])[:, :2].max() > 0.01 or (p[:, 2] - p[0, 2]).max() > 0.01:
                bad(f"{b} has no box but moved {np.abs(p - p[0]).max():.3f} m")
        elif np.any(np.abs(p[-1, :2] - BIN_XY[boxes.index(name[b])]) > (0.055, 0.085)):
            bad(f"{b} does not end in its box")
    act, q = np.stack(x["action"]), np.stack(x["observation.state"])[:, :7]
    n = int((np.diff(act[:, 7]) < -0.5).sum())
    if n != 3 - len(left):
        bad(f"the gripper closes {n} times for {3 - len(left)} blocks")
    if np.abs(np.diff(q, axis=0)).max() > 0.05:
        bad(f"joint jump {np.abs(np.diff(q, axis=0)).max():.3f} rad")
    if left:
        if np.abs(q[-50:] - q[-1]).max() > 0.01 or np.abs(q[-1] - np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])).max() > 0.05:
            bad(f"does not hold the start pose at the end: {q[-1].round(3).tolist()}")
    run = best = 0
    still = np.abs(np.diff(q[: -TAIL] if left else q, axis=0)).max(1) < 0.0002 if len(left) < 3 else np.zeros(1, bool)
    for s in still:
        run = run + 1 if s else 0
        best = max(best, run)
    if best > 40:
        bad(f"static for {best} frames before the way home")
print(f"{d.episode_index.nunique()} episodes, {len(d)} frames")
for k, v in sorted(out.items(), key=lambda t: (len(t[0]), t[0])):
    print(f"  no box for {', '.join(k) or 'none'}: {v} episodes, lengths {sorted(lengths[k])}")
if d.episode_index.nunique() < a.min_episodes:
    problems.append(f"fewer than {a.min_episodes} episodes")
print("\n".join(problems) or "OK")
