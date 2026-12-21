"""Build the figures of the Advanced Level report that are not copied from a branch.

Run from the repository root in the general shell:
    source scripts/gen_env.sh && python report/scripts/make_figures.py
Plots recorded numbers and existing images only: no model and no simulator. fig_tests, fig_demo and fig_coverage need
the gitignored outputs/ and stores/ of the shared environment and are skipped when those are missing.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report" / "figures"
CHECK = ROOT / "outputs" / "eval_check"
DEMO = ROOT / "outputs" / "videos" / "episode_000.mp4"
COVERAGE = ROOT / "stores" / "toy-blocks-color-matching" / "figures"

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = ["#a8cbf3", "#257de0", "#fbc7ac", "#f47230"]  # ACT, SmolVLA; light and dark: 120 and 360 episodes
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def italic_dataset(label: str) -> str:
    """'ACT w all-bridge v1' -> 'ACT w ' + the dataset name in italics (mathtext; the hyphen stays upright)."""
    model, dataset = label.split(" w ")
    parts = [r"$\mathit{" + part.replace(" ", r"\ ") + "}$" for part in dataset.split("-")]
    return f"{model} w " + "-".join(parts)


def fig_ablation() -> None:
    """Success of the dataset ablation, each policy on the block shapes it was trained on."""
    data = json.loads((ROOT / "report" / "data" / "results.json").read_text())
    n, width = 50, 0.14
    light_act, dark_act, light_vla, dark_vla = COLORS
    styles = [(light_act, ""), (light_act, "/////"), (dark_act, ""), (light_vla, ""), (light_vla, "/////"), (dark_vla, "")]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    for i, (row, (color, hatch)) in enumerate(zip(data["dataset_ablation"], styles, strict=True)):
        x = [t + (i - 2.5) * width for t in range(len(data["tests"]))]
        y = [100 * k / n for k in row["successes"]]
        ci = [wilson(k, n) for k in row["successes"]]
        error = [[max(0, v - 100 * lo) for v, (lo, _) in zip(y, ci, strict=True)],
                 [max(0, 100 * hi - v) for v, (_, hi) in zip(y, ci, strict=True)]]
        edge = {light_act: dark_act, light_vla: dark_vla}.get(color, color) if hatch else color
        ax.bar(x, y, width * 0.88, color=color, hatch=hatch, edgecolor=edge, linewidth=0, label=italic_dataset(row["label"]))
        ax.errorbar(x, y, yerr=error, fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=1.5)
        for xi, v, (_, hi) in zip(x, y, ci, strict=True):
            ax.text(xi, 100 * hi + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(data["tests"])), data["tests"])
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("success (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(ncols=2, frameon=False, fontsize=8, loc="upper right")
    save(fig, "fig_ablation.png")


def fig_architectures() -> None:
    """The three policy designs: plain, ACT with BlockMatcher, SmolVLA with the RGB matcher."""
    gray, orange, blue = ("#f3f3f3", "#b5b5b5"), ("#fdeee6", "#f47230"), ("#e8f0fc", "#257de0")
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-0.5, 54.5)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, text: str, style: tuple[str, str]) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=style[0], ec=style[1],
                                    lw=1.2))
        ax.text(x + w / 2, y + h - 0.9, title, ha="center", va="top", fontsize=8.5, weight="bold")
        ax.text(x + w / 2, y + h - 3.1, text, ha="center", va="top", fontsize=7.5, linespacing=1.25)

    def arrow(*points: tuple[float, float]) -> None:
        for start, end in zip(points[:-2], points[1:-1], strict=True):
            ax.plot(*zip(start, end, strict=True), color=MUTED, lw=1.2, solid_capstyle="round")
        ax.annotate("", points[-1], points[-2], arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.2,
                                                            "shrinkA": 0, "shrinkB": 0})

    ax.text(0, 53.2, "(a) Plain policy: the box choice is hidden inside the action network", fontsize=9, va="center")
    box(0, 44, 22, 7.5, "Images, 9 joint values", "every step; SmolVLA also\nreads the task text", gray)
    box(58, 44, 18, 7.5, "ACT or SmolVLA", "predicts action chunks", blue)
    box(82, 44, 18, 7.5, "Actions", "7 joint targets, gripper", gray)
    arrow((22, 47.7), (58, 47.7))
    arrow((76, 47.7), (82, 47.7))

    rows = [(22, "(b) ACT + BlockMatcher: a learned choice for all three blocks, trained together with ACT",
             "BlockMatcher (learned)", "CNN, 6 fixed windows, one shared\nembedding; each block gets\na softmax over the 3 boxes",
             "images, 9 joints and\n9 probabilities (3 blocks x 3 boxes)", "ACT",
             "otherwise unchanged;\ntemporal ensembling", "Actions", "7 joint targets, gripper", gray),
            (0, "(c) SmolVLA + RGB matcher: a hand-written choice, given for the block in turn",
             "RGB matcher (rule)", "6 fixed regions, normalized RGB;\neach block gets the box with\nthe nearest color",
             "images, text, 9 joints and 8 values\n(target box, image offset, phase)", "SmolVLA",
             "otherwise unchanged;\naverages overlaps", "Spaced release",
             "moves the 2nd and 3rd\nblock in a shared box", orange)]
    for y, caption, matcher, how, inputs, policy, note, last, end, style in rows:
        ax.text(0, y + 19.3, caption, fontsize=9, va="center")
        box(0, y + 8.3, 22, 9.2, "First front image", "start of the episode", gray)
        box(26, y + 8.3, 27, 9.2, matcher, how, orange)
        box(0, y, 22, 7, "Images, joint values", "every step", gray)
        box(26, y, 27, 7, "Policy input", inputs, blue)
        box(58, y, 18, 7, policy, note, blue)
        box(82, y, 18, 7, last, end, style)
        arrow((22, y + 12.9), (26, y + 12.9))
        arrow((39.5, y + 8.3), (39.5, y + 7))
        arrow((22, y + 3.5), (26, y + 3.5))
        arrow((53, y + 3.5), (58, y + 3.5))
        arrow((76, y + 3.5), (82, y + 3.5))
    save(fig, "fig_architectures.png")


def fig_loss_a() -> None:
    """Training loss of the plain policies, each point the mean of 1,000 steps (5 logged values)."""
    runs: dict[str, list[float]] = {}
    with (ROOT / "report" / "data" / "loss_a.csv").open() as f:
        for row in csv.DictReader(f):
            runs.setdefault(row["run"], []).append(float(row["loss"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.5))
    panels = [("ACT", "act_cm", COLORS[:2], [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]),
              ("SmolVLA", "smolvla_cm", COLORS[2:4], [0.001, 0.002, 0.005, 0.01, 0.02, 0.05])]
    for ax, (title, name, colors, ticks) in zip(axes, panels, strict=True):
        for run, label, color in zip(("r1", "r2"), ("120 episodes", "360 episodes"), colors, strict=True):
            values = runs[f"{name}_{run}"]
            y = [sum(values[i:i + 5]) / 5 for i in range(0, len(values), 5)]
            ax.plot(range(1, len(y) + 1), y, color=color, lw=2, label=label, zorder=3 if run == "r1" else 2)
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(left=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("training step (thousands)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("training loss (log scale)")
    fig.subplots_adjust(wspace=0.16)
    save(fig, "fig_loss_a.png")


def fig_tests() -> None:
    """One scene per test. check_eval_settings.py saves a grid of 640 x 480 images with a 2 pixel frame."""
    panels = [("in_distribution", "in_distribution (all-bridge blocks)", 0), ("ood_color", "ood_color", 0),
              ("same_color_2", "same_color_2", 3), ("same_color_1", "same_color_1", 0),
              ("unmatched_1", "unmatched_1", 0), ("unmatched_3", "unmatched_3", 0)]
    fig, axes = plt.subplots(1, 6, figsize=(12, 1.75))
    for ax, (name, title, index) in zip(axes, panels, strict=True):
        left = 2 + index * 642
        ax.imshow(Image.open(CHECK / f"{name}.png").convert("RGB").crop((left + 90, 60, left + 550, 405)))
        ax.set_title(title, fontsize=7.5)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04)
    save(fig, "fig_tests.png")


def fig_demo() -> None:
    """Frames of one demonstration. The video has the front camera on the left and the wrist camera on the right."""
    times = [0.0, 3.8, 8.0, 12.5, 17.0, 21.5, 26.5]
    fig, axes = plt.subplots(2, len(times), figsize=(12, 2.75))
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(times):
            path = Path(tmp) / f"{i}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(DEMO), "-frames:v", "1", str(path)],
                           check=True)
            image = Image.open(path).convert("RGB")
            axes[0, i].imshow(image.crop((0, 0, 640, 480)))
            axes[1, i].imshow(image.crop((640, 0, 1280, 480)))
            axes[0, i].set_title(f"{t:.1f} s", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("front")
    axes[1, 0].set_ylabel("wrist")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "fig_demo.png")


def fig_coverage() -> None:
    names = ["object_pose__bridge_block", "object_pose__cylinder_block", "object_pose__triangle_block",
             "image_augmentation__light"]
    images = [Image.open(COVERAGE / f"{name}.png").convert("RGB") for name in names]
    sheet = Image.new("RGB", (sum(i.width for i in images), images[0].height), "white")
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width
    sheet.save(FIG / "fig_coverage.png")
    print("wrote", FIG / "fig_coverage.png")


if __name__ == "__main__":
    fig_ablation()
    fig_architectures()
    fig_loss_a()
    for needs, build in ((CHECK, fig_tests), (DEMO, fig_demo), (COVERAGE, fig_coverage)):
        if needs.exists():
            build()
        else:
            print("skipped", build.__name__, "- missing", needs)
