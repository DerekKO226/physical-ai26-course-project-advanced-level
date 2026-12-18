"""Report figures of the color-matching task (CPU only). Runs that are not finished are left out, so run it again
after every test. Writes to notes/act/figures/:
  training_loss.png  logged training loss of every model
  training_loss_entry.png  the same for three Entry models
  results.png        success per test and model, Wilson 95% CI
  architecture.png / .svg
  rollout_same1.jpg  one same1 scene, v1 and v2 (needs the Windows rollout videos)
  rollout_novel.jpg  one novel scene, v2
  rollout_entry.jpg  one Entry evaluation episode, act_v6
  coverage_*.png     copies from stores/matching_v1/figures
Usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/report_figures.py [loss results arch rollout coverage]"""
import json, re, shutil, sys
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.argv, WANT = sys.argv[:1], set(sys.argv[1:]) or {"loss", "results", "arch", "rollout", "coverage"}
OUT = Path("notes/act/figures")
LOGS = Path("notes/act/raw/advanced/rollouts")
VIDEO = Path("/c/pai/physical-ai26-course-project/outputs/video")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# one fixed color per model in every figure
MODELS = {  # job: (short name, color, rollout tag, first step of its run on the common axis, steps)
    "act_cm_plain_v1": ("plain ACT", "#257de0", "cm_plain", 0, 200_000),
    "act_cm_match_v1": ("v1: matcher + ACT", "#f47230", "cm_match", 0, 200_000),
    "act_cm_match_v1x": ("v1x: v1 + 40k steps", "#6a4ce2", "cm_match1x", 200_000, 40_000),
    "act_cm_match_v2": ("v2: v1 + 40k steps, counterfactual", "#00b894", "cm_match2", 200_000, 40_000),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "svg.fonttype": "none"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def loss_curve(job):
    """(step, loss) as logged every 200 steps; the step text is rounded ("14K"), so steps are counted."""
    p = Path(f"outputs/train_{job}.log")
    if not p.exists():
        return None
    y = [float(x) for x in re.findall(r"step:\S+ smpl:\S+ ep:\S+ epch:\S+ loss:([\d.]+)", p.read_text(errors="ignore"))]
    return np.arange(1, len(y) + 1) * 200, np.array(y)


def smooth(y):
    return np.array([y[max(0, i - 4) : i + 1].mean() for i in range(len(y))])  # mean of the last 1000 steps


def loss_axes(ax, xmax):
    ax.set_yscale("log")
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(0, xmax)
    ax.set_ylabel("training loss (log scale)")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)


def fig_loss_entry():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for job, name, color in (("act_v0", "act_v0: default recording", "#257de0"), ("act_v1", "act_v1: centered on the evaluation", "#f47230"),
                             ("act_v6", "act_v6: final demonstrations", "#00b894")):
        x, y = loss_curve(job)
        ax.plot(x / 1000, smooth(y), color=color, lw=2, label=name, solid_capstyle="round")
        print(f"  {job}: {len(y) * 200} steps, last logged loss {y[-1]:.3f}")
    ax.set_xlabel("training step (thousands)")
    loss_axes(ax, 202)
    save(fig, "training_loss_entry.png")


def finished(job):
    return Path(f"outputs/train/{job}/checkpoints/{MODELS[job][4]:06d}").is_dir()


def fig_loss():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for job, (name, color, _, start, steps) in MODELS.items():
        if not finished(job):
            print("  loss: skip", job, "(not finished)")
            continue
        x, y = loss_curve(job)
        assert len(y) == steps // 200, (job, len(y))  # a resumed run would repeat steps
        y = smooth(y)
        ax.plot((x + start) / 1000, y, color=color, lw=2, label=name, solid_capstyle="round")
        print(f"  {job}: mean of the last 1000 steps {y[-1]:.4f}")
    ax.set_xlabel("training step (thousands); v1x and v2 start from v1 at 200")
    loss_axes(ax, 242)
    save(fig, "training_loss.png")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d * 100, (c + h) / d * 100


def fig_results():
    tests = (("seen", "seen\n3 training colors"), ("novel", "novel\n3 new colors"),
             ("same2", "same2\n2 blocks share a color"), ("same1", "same1\nall blocks one color"))
    got = {}
    for job, (_, _, tag, _, _) in MODELS.items():
        for t, _ in tests:
            p = LOGS / f"{tag}_{t}_s42.jsonl"
            if p.exists():
                e = [x for x in map(json.loads, open(p)) if x.get("type") == "episode"]
                assert len(e) == 50, p
                got[job, t] = sum(x["status"] == "succeeded" for x in e)
    jobs = [j for j in MODELS if any((j, t) in got for t, _ in tests)]
    fig, ax = plt.subplots(figsize=(8.4, 3.5))
    w = 0.8 / len(jobs) if len(jobs) > 2 else 0.26
    for g, (t, _) in enumerate(tests):
        here = [j for j in jobs if (j, t) in got]
        for i, j in enumerate(here):
            k, x = got[j, t], g + (i - (len(here) - 1) / 2) * w
            lo, hi = wilson(k, 50)
            ax.bar(x, k * 2, w * 0.92, color=MODELS[j][1])
            ax.plot([x, x], [lo, hi], color=INK, lw=1)
            ax.text(x, hi + 2, f"{k * 2}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4), [n for _, n in tests])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylabel("success rate (%)")
    handles = [Rectangle((0, 0), 1, 1, color=MODELS[j][1]) for j in jobs]  # in the order of the bars
    ax.legend(handles, [MODELS[j][0] for j in jobs], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(jobs), labelcolor=INK, columnspacing=1.5)
    save(fig, "results.png")


def fig_arch():
    fig, ax = plt.subplots(figsize=(11, 4.7))
    ax.set_xlim(0, 110); ax.set_ylim(0, 47); ax.axis("off")
    FILL = {"in": ("#f3f3f3", "#b5b5b5"), "match": ("#fdeee5", "#f47230"), "act": ("#e8f1fc", "#257de0"), "out": ("#f3f3f3", "#b5b5b5")}

    def box(x, y, w, h, title, body="", kind="in"):
        f, e = FILL[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=f, ec=e, lw=1.2))
        if body:
            ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=9, fontweight="bold")
            ax.text(x + w / 2, y + h - 4.1, body, ha="center", va="top", fontsize=7.8, linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9, fontweight="bold")

    def arrow(*pts):
        for a, b in zip(pts[:-2], pts[1:-1]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=MUTED, lw=1.3, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.3, shrinkA=0, shrinkB=0))

    # BlockMatcher row
    ax.add_patch(Rectangle((20.5, 26), 67, 20.3, fc="none", ec="#f47230", lw=1, ls=(0, (5, 3))))
    ax.text(21.3, 45.4, "BlockMatcher: runs on steps 20-39 of an episode, then its answer stays fixed", fontsize=8.5, va="top", color=INK)
    box(1, 29, 16, 11.5, "Front image", "start of episode\n(arm not yet at\nthe blocks)")
    box(22, 29, 13, 11.5, "Small CNN", "4 conv layers\nhalf resolution", "match")
    box(38, 29, 17, 11.5, "6 fixed windows", "3 blocks, 3 boxes;\nlearned saliency\npicks the pixels", "match")
    box(58, 29, 13.5, 11.5, "Shared MLP", "the same for all\nobjects; one\nembedding each", "match")
    box(74.5, 29, 12, 11.5, "Similarity", "each block:\nsoftmax over\nthe 3 boxes", "match")
    for a, b in ((17, 22), (35, 38), (55, 58), (71.5, 74.5)):
        arrow((a, 34.7), (b, 34.7))
    # ACT row
    box(1, 13.2, 16, 8.6, "Joint positions", "9 values,\nevery step")
    box(1, 1.5, 16, 8.6, "Camera images", "front and wrist,\nevery step")
    box(38, 13.2, 17, 8.6, "State", "9 joints + 9 target\nprobabilities", "act")
    box(38, 1.5, 17, 8.6, "ResNet-18", "image features", "act")
    box(62, 3.5, 22, 16.3, "ACT transformer", "encoder + decoder,\nunchanged;\nCVAE in training only", "act")
    box(90.5, 3.5, 18.5, 16.3, "Action chunk", "100 steps of 7 joint\ntargets + gripper;\ntemporal ensembling", "out")
    arrow((17, 17.5), (38, 17.5)); arrow((17, 5.8), (38, 5.8))
    arrow((55, 17.5), (62, 17.5)); arrow((55, 5.8), (62, 5.8)); arrow((84, 11.6), (90.5, 11.6))
    arrow((80.5, 29), (80.5, 24), (46.5, 24), (46.5, 21.8))
    ax.text(63.5, 23.4, "9 probabilities (3 blocks x 3 boxes)", fontsize=7.8, ha="center", va="top")
    # losses
    ax.text(90, 40.3, "Training loss", fontsize=9, fontweight="bold", va="top")
    ax.text(90, 37.8, "action L1 + 10 x KL\n+ cross-entropy of the\nmatching (recorded colors)", fontsize=7.8, va="top", linespacing=1.35)
    fig.savefig(OUT / "architecture.svg", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    save(fig, "architecture.png")


def fig_rollout():
    import cv2

    def frames(run, ep, fr, crop):
        p = next((VIDEO / run).glob(f"ep{ep:03d}_*.mp4"))
        cap = cv2.VideoCapture(str(p)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
        out = []
        for f in fr:
            i = min(int(round(f * fps)), n - 1) if f is not None else n - 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, im = cap.read(); assert ok, (p, i, n)
            out.append((i / fps, crop(im[:, :, ::-1])))
        print(f"  {p.parent.name}/{p.name}: {n} frames, {fps:.0f} fps, {n / fps:.1f} s")
        return out

    front = lambda im: im[:, im.shape[1] // 2 :]  # the video shows the wrist camera left, the front camera right
    for name, rows, times in (
        ("rollout_same1.jpg", (("v1", "cm_match_same1_s42", 0), ("v2", "cm_match2_same1_s42", 0)), (0.5, 10, 12, 22, 24, 34, None)),
        ("rollout_entry.jpg", (("act_v6", "act_v6_te_s42", 0),), (0.5, 6, 10, 18, 22, 30, None)),
        ("rollout_novel.jpg", (("v2", "cm_match2_novel_s42", 0),), (0.5, 5.5, 10, 17, 22, 29, None)),
    ):
        fig, ax = plt.subplots(len(rows), len(times), figsize=(2.3 * len(times), 1.8 * len(rows) + 0.2), squeeze=False)
        for i, (lab, run, ep) in enumerate(rows):
            for a, (t, im) in zip(ax[i], frames(run, ep, times, front)):
                a.imshow(im); a.set_xticks([]); a.set_yticks([]); a.set_title(f"{t:.1f} s", fontsize=9, pad=2)
            ax[i, 0].set_ylabel(lab, fontsize=12, color=INK)
        fig.tight_layout(pad=0.3)
        fig.savefig(OUT / name, dpi=110, bbox_inches="tight", pad_inches=0.05); plt.close(fig); print("wrote", OUT / name)


def fig_coverage():
    for p in sorted(Path("stores/matching_v1/figures").glob("*.png")):
        shutil.copy(p, OUT / f"coverage_{p.name}"); print("copied", p.name)
    for n in ("object_pose__cm_match2_same1_s42__bridge", "image_augmentation__cm_match2_same1_s42__rect_light"):
        shutil.copy(f"stores/matching_v1/figures/compare/{n}.png", OUT / f"compare_{n}.png")


for k, f in (("loss", fig_loss), ("loss", fig_loss_entry), ("results", fig_results), ("arch", fig_arch), ("rollout", fig_rollout), ("coverage", fig_coverage)):
    if k in WANT:
        f()
