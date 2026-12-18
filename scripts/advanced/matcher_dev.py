"""Offline check of ``BlockMatcher`` on the development images of the four color-matching cases (no simulator).

Development images: outputs/cm_dev/{seen,novel,same2,same1}.npz, new block positions with seed 7 (not the evaluation
seed 42), written by preview_color_sorting.py ``--npz``.

    eval: matcher weights of an ACT checkpoint (``model.matcher.*``) or of ``fit``
    fit:  train the matcher alone (matching loss, random_recolor) on a recorded dataset, as a quick preview of what
          train_act_match.py ``--matcher block`` can reach; reports the dev accuracy during training
          ``--init`` starts from trained weights (an ACT checkpoint or a .pt; "no box" weights take the "skip"
          demonstrations' blocks without a box as label 3); ``--hard P``: in a share P of the samples one box is
          recolored to a nearby but different color (hard_negative), and the blocks of that box get "no box"

    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/advanced/matcher_dev.py eval --ckpt outputs/train/JOB/checkpoints/020000/pretrained_model
    .venv/bin/python scripts/advanced/matcher_dev.py fit --root datasets/local/matching_v1 --out outputs/matcher/cm_preview.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CASES = ("seen", "novel", "same2", "same1", "unmatched1", "unmatched3")
DEV = Path("outputs/cm_dev")  # run from the repo root that has the images


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cm = _load("color_matcher")


def dev_sets():
    out = {}
    for c in CASES:
        if not (DEV / f"{c}.npz").exists():
            continue
        d = np.load(DEV / f"{c}.npz")
        x = torch.from_numpy(d["front"]).permute(0, 3, 1, 2).float() / 255
        out[c] = (cm.ColorMatcher.downsample(x), torch.from_numpy(d["target"]).long(), d["blocks"], d["bins"])
    return out


@torch.no_grad()
def report(model, sets, device, verbose=False) -> str:
    model.eval()
    parts = []
    for c, (x, t, blocks, bins) in sets.items():
        logits = torch.cat([model(b.to(device)).cpu() for b in x.split(20)])
        choice = logits.argmax(-1)
        choice[choice == 3] = -1  # "no box", as in the recorded targets
        ok = choice == t
        conf = logits.softmax(-1).max(-1).values
        parts.append(f"{c} {int(ok.all(1).sum())}/{len(ok)} (blocks {ok.float().mean():.3f}, conf {conf.mean():.2f})")
        if verbose:
            for i, j in (~ok).nonzero().tolist():
                parts.append(f"    {c} scene {i} {cm.BLOCKS[j]} {blocks[i, j]}: chose {bins[i, choice[i, j]] if choice[i, j] >= 0 else 'no box'},"
                             f" boxes {'/'.join(bins[i])}, conf {conf[i, j]:.2f}")
    model.train()
    return ("\n" if verbose else " | ").join(parts)


def load_state(path: Path) -> dict:
    if path.is_dir():
        from safetensors.torch import load_file

        k = "model.matcher."
        return {n[len(k):]: v for n, v in load_file(path / "model.safetensors").items() if n.startswith(k)}
    return torch.load(path, map_location="cpu")["state_dict"]


def start_images(root: str, frames: list[int], allow_no_box: bool = False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/" + Path(root).name, root=root)
    x, t, colors = [], [], []
    for e, s in enumerate(ds.meta.episodes["dataset_from_index"]):
        items = [ds[int(s) + f] for f in frames]
        assert all(int(it["episode_index"]) == e for it in items)
        x.append(cm.ColorMatcher.downsample(torch.stack([it["observation.images.front"] for it in items])))
        col = torch.stack([items[0][f"object_color.{k}"] for k in cm.BLOCKS + cm.BINS]).float()
        dist = torch.cdist(col[:3], col[3:])
        if not allow_no_box:
            assert dist.min(1).values.max() < 1e-3, f"episode {e}: a block has no box of its color"
        t.append(torch.where(dist.min(1).values < 1e-3, dist.argmin(1), 3))
        colors.append(col)
    return torch.stack(x), torch.stack(t), torch.stack(colors)


def box_masks() -> torch.Tensor:
    """(3, H / SCALE, W / SCALE) soft masks of the three boxes in the front image (opening and front face), from the
    scene geometry, at the resolution the matcher sees."""
    from PIL import Image, ImageDraw

    def fill(points):
        im = Image.new("L", (cm.W, cm.H))
        px = cm.project(np.array(points))
        c = px.mean(0)
        hull = sorted(px.tolist(), key=lambda p: np.arctan2(p[1] - c[1], p[0] - c[0]))
        ImageDraw.Draw(im).polygon([tuple(p) for p in hull], fill=1)
        return np.asarray(im, dtype=np.float32)

    out = []
    for x, y in cm.CM_BIN_XY.values():
        z = cm.CM_TABLE_Z + 0.001
        rim = fill([(x + i * 0.07, y + j * 0.10, z + 0.08) for i in (-1, 1) for j in (-1, 1)])
        front = fill([(x + i * 0.07, y + 0.10, z + k) for i in (-1, 1) for k in (0.0, 0.08)])
        out.append(np.clip(rim + front, 0, 1))
    return torch.nn.functional.avg_pool2d(torch.tensor(np.stack(out))[None], cm.SCALE)[0]


def color_matrix(th: torch.Tensor, sat: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) hue rotation by th around the gray axis, saturation and brightness scaling (as random_recolor)."""
    eye, gray = torch.eye(3), torch.full((3, 3), 1 / 3)
    k = torch.tensor([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / np.sqrt(3)
    chroma = torch.cos(th)[:, None, None] * (eye - gray) + torch.sin(th)[:, None, None] * k
    return val[:, None, None] * (gray + sat[:, None, None] * chroma)


def hard_negative(img, y, colors, masks, share: float, margin: float = 0.25):
    """In a share of the samples, recolor one box (chosen at random) to a nearby but different color and give the
    blocks that belonged to it "no box" (3). The new color is a hue turn of 0.35-1.2 rad (either way) with some
    saturation / brightness change (brightness only 0.85-1.15: lighting alone makes such changes on equal colors), or (30%) a pale, whitish version; it is drawn from the training colors only and
    kept only if it is at least ``margin`` (material RGB) away from every block's color, so that it is never the
    color of a block in the scene. img (B, 3, h, w) in [0, 1] on the CPU, y (B, 3), colors (B, 6, 3)."""
    b = len(img)
    pick = torch.rand(b) < share
    box = torch.randint(0, 3, (b,))
    pale = torch.rand(b) < 0.3
    th = torch.where(pale, torch.rand(b) * 2 * np.pi,
                     (0.35 + 0.85 * torch.rand(b)) * torch.where(torch.rand(b) < 0.5, -1.0, 1.0))
    sat = torch.where(pale, 0.3 * torch.rand(b), 0.4 + 0.8 * torch.rand(b))
    val = torch.where(pale, 1.0 + 0.6 * torch.rand(b), 0.85 + 0.3 * torch.rand(b))
    m = color_matrix(th, sat, val)
    old = colors[torch.arange(b), 3 + box]  # (B, 3)
    new = torch.einsum("bij,bj->bi", m, old).clamp(0, 1)
    far = torch.cdist(new[:, None], colors[:, :3])[:, 0].min(-1).values >= margin
    use = pick & far
    if not use.any():
        return img, y, 0
    w = masks[box][:, None]  # (B, 1, h, w)
    recolored = torch.einsum("bij,bjhw->bihw", m, img).clamp(0, 1)
    img = torch.where(use[:, None, None, None], img * (1 - w) + recolored * w, img)
    y = torch.where(use[:, None] & (y == box[:, None]), torch.full_like(y, 3), y)
    return img, y, int(use.sum())


def fit(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    if args.init:
        model = cm.matcher_from_state(load_state(args.init)).to(device).train()
    else:
        model = cm.BlockMatcher().to(device).train()
    no_box = hasattr(model, "no_box_sim")
    x, t, colors = start_images(args.root, [int(f) for f in args.frames.split(",")], allow_no_box=no_box)
    masks = box_masks()
    print(f"{len(x)} episodes, device {device}, init {args.init or 'random'}, hard {args.hard}", flush=True)
    sets = dev_sets()
    print("start:", report(model, sets, device), flush=True)
    n_hard = 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    t0, acc, ce_sum = time.time(), 0.0, 0.0
    for step in range(1, args.steps + 1):
        ep = torch.randint(0, len(x), (args.batch,))
        img, y = x[ep, torch.randint(0, x.shape[1], (args.batch,))], t[ep]
        if args.hard > 0:
            img, y, k = hard_negative(img, y, colors[ep], masks, args.hard, args.margin)
            n_hard += k
        img, y = img.to(device), y.to(device)
        (img,) = cm.random_recolor([img], args.recolor)
        logits = model(img)
        loss = cm.block_loss(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        acc += (logits.argmax(-1) == y).all(-1).float().mean().item(); ce_sum += loss.item()
        if step % args.every == 0:
            print(f"step {step} ({time.time() - t0:.0f} s) train ce {ce_sum / args.every:.3f} acc {acc / args.every:.3f} hard {n_hard}"
                  f" | {report(model, sets, device)}", flush=True)
            acc = ce_sum = 0.0
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "args": vars(args)}, args.out)
    print(report(model, sets, device, verbose=True))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("--root", required=True)
    f.add_argument("--out", default="")
    f.add_argument("--frames", default="20,30,40,50,60")
    f.add_argument("--steps", type=int, default=3000)
    f.add_argument("--batch", type=int, default=8)
    f.add_argument("--lr", type=float, default=1e-4)
    f.add_argument("--recolor", type=float, default=0.8)
    f.add_argument("--every", type=int, default=250)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--init", type=Path, default=None, help="start from these matcher weights (ACT checkpoint dir or .pt)")
    f.add_argument("--hard", type=float, default=0.0, help="share of the samples with a box recolored (hard_negative)")
    f.add_argument("--margin", type=float, default=0.25, help="hard_negative: least distance of the new color to every block's")
    args = ap.parse_args()
    if args.cmd == "fit":
        return fit(args)
    model = cm.matcher_from_state(load_state(args.ckpt))
    print(report(model, dev_sets(), "cpu", verbose=True))


if __name__ == "__main__":
    main()
