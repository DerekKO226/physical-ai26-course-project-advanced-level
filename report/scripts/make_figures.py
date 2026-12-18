"""Build the figures of the Advanced Level report that are not copied from a branch.

Run from the repository root in the general shell:
    source scripts/gen_env.sh && python report/scripts/make_figures.py
Plots recorded numbers and existing images only: no model and no simulator. fig_tests, fig_demo and fig_coverage need
the gitignored outputs/ and stores/ of line A and are skipped when those are missing.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report" / "figures"
CHECK = ROOT / "outputs" / "eval_check"
DEMO = ROOT / "outputs" / "videos" / "episode_000.mp4"
COVERAGE = ROOT / "stores" / "toy-blocks-color-matching" / "figures"

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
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


def fig_success() -> None:
    data = json.loads((ROOT / "report" / "data" / "results.json").read_text())
    series, n, width = data["shared_benchmark"], 50, 0.2
    fig, ax = plt.subplots(figsize=(9, 3.1))
    for i, (row, color) in enumerate(zip(series, COLORS, strict=True)):
        x = [t + (i - 1.5) * width for t in range(len(data["tests"]))]
        y = [100 * k / n for k in row["successes"]]
        ci = [wilson(k, n) for k in row["successes"]]
        error = [[v - 100 * lo for v, (lo, _) in zip(y, ci, strict=True)],
                 [100 * hi - v for v, (_, hi) in zip(y, ci, strict=True)]]
        ax.bar(x, y, width * 0.88, color=color, label=row["label"])
        ax.errorbar(x, y, yerr=[[max(0, e) for e in side] for side in error], fmt="none", ecolor=MUTED,
                    elinewidth=0.8, capsize=1.5)
        for xi, v, (_, hi) in zip(x, y, ci, strict=True):
            ax.text(xi, 100 * hi + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(data["tests"])), data["tests"])
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("success (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(ncols=4, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_success.png")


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
    fig_success()
    for needs, build in ((CHECK, fig_tests), (DEMO, fig_demo), (COVERAGE, fig_coverage)):
        if needs.exists():
            build()
        else:
            print("skipped", build.__name__, "- missing", needs)
