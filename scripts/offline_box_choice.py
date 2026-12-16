"""Offline decision accuracy: at every grasp of the training data, does the policy turn toward the right box?

    python scripts/offline_box_choice.py --checkpoint $COURSE_ROOT/checkpoints/act-toy-blocks-color-matching-01 \
        --dataset datasets/taica-physical-ai-2026fw/toy-blocks-color-matching-01 [--horizon N] [--episodes N]

Runs in the general shell (source scripts/gen_env.sh); no simulator. A grasp is a frame where the gripper action
(action[7]) goes from open (> 0) to closed (<= 0); the three grasps of an episode are the blocks in pick order. At each
grasp, and ``--offsets`` frames after it, the policy predicts one action chunk from the recorded observation. In the
recorded data the arm lifts the block for about 100 frames before it turns, so a chunk predicted at the grasp itself
may not show the box yet. The first ``--horizon`` values of
panda_joint1 (action[0], the base turn) are matched with the mean joint1 path of the training data toward each of the
three boxes, for that block; the nearest path is the box the policy chose. The box of the block's color comes from
``object_color.*``.

The same match applied to the training data's own paths (each left out of its mean) checks the method: it must find
the right box for nearly all of them at a given offset, or that offset says nothing. Prints the accuracy per
block and per box position for every offset; writes every grasp to
outputs/offline/<checkpoint>.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from color_matching.layout import BLOCKS, BOXES, COLORS

POSITIONS = {"box_left": "left", "box_center": "center", "box_right": "right"}
# Training-only fields of newer LeRobot configs that the installed LeRobot rejects (as scripts/rollout.py strips).
INCOMPATIBLE = ("use_peft", "resize_shape", "crop_ratio", "compile_model", "compile_mode")


def grasps(frames: pd.DataFrame) -> list[dict]:
    """One entry per grasp: episode, block, the global index of its frame, and the box of the block's color."""
    names = {tuple(round(v, 3) for v in rgb): n for n, rgb in COLORS.items()}
    found = []
    for episode, ep in frames.groupby("episode_index"):
        ep = ep.sort_values("frame_index")
        gripper = np.stack(ep["action"].to_numpy())[:, 7]
        starts = np.flatnonzero((gripper[:-1] > 0) & (gripper[1:] <= 0)) + 1
        if len(starts) != len(BLOCKS):
            print(f"episode {episode}: {len(starts)} grasps, not {len(BLOCKS)}; skipped")
            continue
        first = ep.iloc[0]
        colors = {n: names[tuple(round(float(v), 3) for v in first[f"object_color.{n}"])] for n in BLOCKS + BOXES}
        box_of = {colors[b]: b for b in BOXES}
        for block, start in zip(BLOCKS, starts):
            if colors[block] in box_of:
                found.append({
                    "episode": int(episode), "block": block, "index": int(ep.iloc[start]["index"]),
                    "frame": int(start), "target": box_of[colors[block]],
                })
    return found


def joint1_paths(frames: pd.DataFrame, found: list[dict], horizon: int) -> np.ndarray:
    """The recorded joint1 action over ``horizon`` frames from every grasp, the last value repeated at the end."""
    actions = {e: np.stack(ep.sort_values("frame_index")["action"].to_numpy())[:, 0] for e, ep in frames.groupby("episode_index")}
    paths = []
    for g in found:
        path = actions[g["episode"]][g["frame"] : g["frame"] + horizon]
        paths.append(np.pad(path, (0, horizon - len(path)), mode="edge"))
    return np.stack(paths)


def nearest_box(paths: np.ndarray, found: list[dict], reference: np.ndarray, leave_out: bool) -> list[str]:
    """The box whose mean recorded path (for the same block) is nearest to each path."""
    groups = {}
    for i, g in enumerate(found):
        groups.setdefault((g["block"], g["target"]), []).append(i)
    sums = {k: reference[v].sum(0) for k, v in groups.items()}
    chosen = []
    for i, g in enumerate(found):
        best, best_d = None, np.inf
        for box in BOXES:
            members = groups.get((g["block"], box), [])
            n, total = len(members), sums.get((g["block"], box))
            if leave_out and box == g["target"]:
                n, total = n - 1, total - reference[i]
            if n <= 0:
                continue
            d = np.mean((paths[i] - total / n) ** 2)
            if d < best_d:
                best, best_d = box, d
        chosen.append(best)
    return chosen


def load_policy(checkpoint: Path, device: str):
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    if any(k in config for k in INCOMPATIBLE):
        config_path.write_text(json.dumps({k: v for k, v in config.items() if k not in INCOMPATIBLE}, indent=2))
    policy = get_policy_class(config["type"]).from_pretrained(str(checkpoint), local_files_only=True)
    policy.to(device).eval()
    override = {"device_processor": {"device": device}}
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={**override, "rename_observations_processor": {"rename_map": {}}},
        postprocessor_overrides=override,
    )
    return policy, pre, post


def predict(policy, pre, post, dataset, found: list[dict], batch: int) -> np.ndarray:
    """The joint1 values of the action chunk the policy predicts at every grasp."""
    keys = list(policy.config.input_features)
    out = []
    for start in range(0, len(found), batch):
        items = [dataset[g["index"]] for g in found[start : start + batch]]
        obs = {k: torch.stack([item[k] for item in items]) for k in keys}
        obs["task"] = [item["task"] for item in items]
        with torch.inference_mode():
            chunk = post(policy.predict_action_chunk(pre(obs)))
        out.append(chunk[..., 0].float().cpu().numpy())
        print(f"{min(start + batch, len(found))}/{len(found)} grasps", flush=True)
    return np.concatenate(out)


def table(found: list[dict], chosen: list[str], key) -> list[str]:
    right, total = Counter(), Counter()
    for g, c in zip(found, chosen):
        total[key(g)] += 1
        right[key(g)] += c == g["target"]
    return [f"| {k} | {100 * right[k] / total[k]:.1f}% ({right[k]}/{total[k]}) |" for k in total]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--horizon", type=int, help="joint1 values compared (default: the checkpoint's chunk size)")
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 50, 100, 150],
                        help="frames after the grasp at which the policy predicts (default: 0 50 100 150)")
    parser.add_argument("--episodes", type=int, help="use only the first N episodes")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    torch.manual_seed(args.seed)
    frames = pd.concat(pd.read_parquet(p) for p in sorted(args.dataset.glob("data/*/*.parquet")))
    if args.episodes:
        frames = frames[frames["episode_index"] < args.episodes]
    found = grasps(frames)
    policy, pre, post = load_policy(args.checkpoint, args.device)
    horizon = args.horizon or policy.config.chunk_size
    dataset = LeRobotDataset(args.dataset.name, root=args.dataset)

    lines = [f"# Offline box choice: {args.checkpoint.name}, {len(found)} grasps, horizon {horizon}", ""]
    records = []
    for offset in args.offsets:
        at = [{**g, "index": g["index"] + offset, "frame": g["frame"] + offset} for g in found]
        reference = joint1_paths(frames, at, horizon)
        predicted = predict(policy, pre, post, dataset, at, args.batch)[:, :horizon]
        recorded_choice = nearest_box(reference, at, reference, leave_out=True)
        policy_choice = nearest_box(predicted, at, reference, leave_out=False)
        end_error = np.degrees(np.abs(predicted[:, -1] - reference[:, -1]))
        lines += [f"## {offset} frames after the grasp", ""]
        lines += ["| | Recorded paths (check of the method) | Policy |", "|---|---|---|"]
        for key in (lambda g: g["block"], lambda g: POSITIONS[g["target"]], lambda g: "all"):
            recorded, chosen = table(at, recorded_choice, key), table(at, policy_choice, key)
            lines += [f"{r}{c.split('|')[2]}|" for r, c in zip(recorded, chosen)]
        lines += ["", f"joint1 at the end of the horizon, |policy - recorded|: median {np.median(end_error):.1f} deg", ""]
        records += [
            {**g, "offset": offset, "recorded_choice": r, "policy_choice": c, "end_error_deg": float(e)}
            for g, r, c, e in zip(at, recorded_choice, policy_choice, end_error)
        ]
    print("\n".join(lines))

    out = Path("outputs") / "offline" / f"{args.checkpoint.name}-h{horizon}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "horizon": horizon, "grasps": records}, indent=1))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
