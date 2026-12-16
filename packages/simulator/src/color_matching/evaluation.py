"""The scenes of the evaluation tests, one per counted rollout episode.

The four tests of the proposal (section 6), and two where some block colors have no box: those blocks belong
on the table. A scene depends only on the test, the seed and the episode id, so every model and every
``--num_envs`` sees the same scenes. Keep ``SETTINGS`` in sync with ``eval/evaluation.ttl``.
"""

from __future__ import annotations

import json
import random
from itertools import combinations as subsets
from itertools import combinations_with_replacement
from pathlib import Path
from typing import NamedTuple

from .layout import BLOCK_RANGE, BLOCK_REFERENCE_XY, BLOCKS, BOXES, OOD_COLORS, TRAIN_COLORS
from .planner import EpisodePlan

EPISODES = 50
SEED = 42


class Setting(NamedTuple):
    palette: tuple[str, ...]
    """The colors of the blocks and, but for ``fill``, of the boxes."""
    block_colors: int
    """Number of different colors among the three blocks."""
    unmatched: int = 0
    """How many of those colors no box has. The blocks of such a color belong on the table."""
    fill: tuple[str, ...] = ()
    """Box colors for when the palette has too few colors left that no block has."""


SETTINGS = {
    "in_distribution": Setting(tuple(sorted(TRAIN_COLORS)), 3),
    "ood_color": Setting(tuple(sorted(OOD_COLORS)), 3),
    "same_color_2": Setting(tuple(sorted(TRAIN_COLORS)), 2),
    "same_color_1": Setting(tuple(sorted(TRAIN_COLORS)), 1),
    "unmatched_1": Setting(tuple(sorted(TRAIN_COLORS)), 3, 1),  # one block without a box
    # No block has a box: the boxes take the 2 training colors left and 1 OOD color.
    "unmatched_3": Setting(tuple(sorted(TRAIN_COLORS)), 3, 3, tuple(sorted(OOD_COLORS))),
}


def train_dataset(checkpoint: str | Path | None) -> str | None:
    """The dataset the weights at ``checkpoint`` were trained on: ``dataset.repo_id`` of the ``train_config.json``
    that LeRobot writes next to them. ``None`` without that file."""
    path = Path(checkpoint or "") / "train_config.json"
    return json.loads(path.read_text())["dataset"]["repo_id"] if checkpoint and path.is_file() else None


def combinations(setting: str) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """The color combinations of ``setting``: the block colors as a sorted multiset ("red", "red", "blue") and,
    sorted, the block colors that no box has."""
    palette, k, unmatched, _ = SETTINGS[setting]
    multisets = [c for c in combinations_with_replacement(palette, len(BLOCKS)) if len(set(c)) == k]
    return [(c, m) for c in multisets for m in subsets(sorted(set(c)), unmatched)]


def eval_plan(setting: str, seed: int, episode: int) -> EpisodePlan:
    """The scene of ``episode``. The combinations take turns, so their counts differ by at most one."""
    combos = combinations(setting)
    random.Random(f"{seed}:{setting}").shuffle(combos)
    rng = random.Random(f"{seed}:{setting}:{episode}")
    multiset, unmatched = combos[episode % len(combos)]
    block_colors = tuple(rng.sample(multiset, len(BLOCKS)))
    used = sorted(set(block_colors) - set(unmatched))
    free = [c for c in SETTINGS[setting].palette if c not in block_colors]
    need = len(BOXES) - len(used)
    distractors = rng.sample(free, min(need, len(free)))
    distractors += rng.sample(SETTINGS[setting].fill, need - len(distractors))
    box_colors = tuple(rng.sample(used + distractors, len(BOXES)))
    block_xy = tuple(
        tuple(v + rng.uniform(-BLOCK_RANGE, BLOCK_RANGE) for v in BLOCK_REFERENCE_XY[block]) for block in BLOCKS
    )
    return EpisodePlan(block_colors, box_colors, block_xy)
