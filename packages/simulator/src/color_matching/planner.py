"""Decide the scene of every recorded episode, so that a collection round ends evenly covered.

A case is one assignment of three different training colors to the three blocks (60 in total). The
planner is given the episodes already in the dataset and queues what is still missing, so an
interrupted session, and round 2 all continue from the same state.
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .layout import BLOCK_RANGE, BLOCK_REFERENCE_XY, BLOCKS, GRID, TRAIN_COLORS, COLORS, BOXES

CASES = list(itertools.permutations(TRAIN_COLORS, len(BLOCKS)))
EPISODES_PER_CASE = {1: 2, 2: 3, 3: 6}
"""Round -> episodes per case in the dataset when the round is complete (round 2 adds one to round 1)."""


@dataclass(frozen=True)
class EpisodePlan:
    block_colors: tuple[str, ...]
    """Color of each block, in the order of ``BLOCKS``."""
    box_colors: tuple[str, ...]
    """Color of each box, in the order of ``BOXES``."""
    block_xy: tuple[tuple[float, float], ...]
    needed: bool = True
    """False when the round already has every episode it needs; the episode must not be saved."""

    def validate_collection(self):
        if len(self.box_colors) != 3 or len(set(self.box_colors)) != 3 or not set(self.box_colors) <= COLORS.keys():
            raise ValueError("Each scene needs three distinct, known box colors")
        if len(self.block_colors) != 3 or not set(self.block_colors) <= set(self.box_colors):
            raise ValueError("Every block must have exactly one matching box")


@dataclass(frozen=True)
class RecordedEpisode:
    block_colors: tuple[str, ...]
    block_xy: tuple[tuple[float, float], ...]
    box_colors: tuple[str, ...] = ()


def grid_cell(block: str, xy: tuple[float, float]) -> tuple[int, int]:
    """The cell of ``block``'s start area that contains ``xy``."""
    size = 2 * BLOCK_RANGE / GRID
    return tuple(min(max(int((v - ref + BLOCK_RANGE) / size), 0), GRID - 1) for v, ref in zip(xy, BLOCK_REFERENCE_XY[block]))


class CollectionPlanner:
    def __init__(self, seed: int, episodes_per_case: int = EPISODES_PER_CASE[1], recorded: list[RecordedEpisode] = ()):
        self._rng = random.Random(seed)
        done = Counter(e.block_colors for e in recorded)
        self._queue = [case for case in CASES for _ in range(episodes_per_case - done[case])]
        self._rng.shuffle(self._queue)
        self._orders = Counter((e.block_colors, e.box_colors) for e in recorded if e.box_colors)
        self._destinations = Counter(tuple(e.box_colors.index(c) for c in e.block_colors)
                                     for e in recorded if e.box_colors)
        # Episodes planned per cell: retries count too, so a cell that keeps failing does not block the round.
        self._cells = {b: Counter(grid_cell(b, e.block_xy[i]) for e in recorded) for i, b in enumerate(BLOCKS)}

    @property
    def remaining(self) -> int:
        return len(self._queue)

    def next(self) -> EpisodePlan:
        needed = bool(self._queue)
        case = self._queue.pop(0) if needed else self._rng.choice(CASES)
        # Select randomly among underrepresented layouts without repeating a case's box order.
        choices = list(itertools.permutations(case))
        self._rng.shuffle(choices)
        def priority(order):
            return self._orders[case, order], self._destinations[tuple(order.index(c) for c in case)]
        boxes = min(choices, key=priority)
        if needed:
            self._orders[case, boxes] += 1
            self._destinations[tuple(boxes.index(c) for c in case)] += 1
        plan = EpisodePlan(case, boxes, tuple(self._sample_xy(b) for b in BLOCKS), needed)
        plan.validate_collection()
        return plan

    def retry(self, plan: EpisodePlan) -> None:
        """Queue the case of an episode that was not saved again, with new positions."""
        if plan.needed:
            self._orders[plan.block_colors, plan.box_colors] -= 1
            self._destinations[tuple(plan.box_colors.index(c) for c in plan.block_colors)] -= 1
            self._queue.append(plan.block_colors)

    def _sample_xy(self, block: str) -> tuple[float, float]:
        """A random point in one of the cells of ``block`` with the fewest episodes."""
        counts = self._cells[block]
        cells = list(itertools.product(range(GRID), repeat=2))
        fewest = min(counts[c] for c in cells)
        cell = self._rng.choice([c for c in cells if counts[c] == fewest])
        counts[cell] += 1
        size = 2 * BLOCK_RANGE / GRID
        return tuple(ref - BLOCK_RANGE + (i + self._rng.random()) * size for i, ref in zip(cell, BLOCK_REFERENCE_XY[block]))


class SharedBoxPlanner(CollectionPlanner):
    """Supervised extension only. Never used by the evaluation environment."""

    def __init__(self, seed, recorded=()):
        super().__init__(seed, 0, recorded)
        palette = list(TRAIN_COLORS)
        self._rng.shuffle(palette)
        layouts = []
        for i in range(12):
            match, alternate, distractor = (palette[(i+j) % 5] for j in range(3))
            slot = i % 3
            boxes = [alternate, distractor]
            if i % 2:
                boxes.reverse()
            boxes.insert(slot, match)
            pair = [match] * 3
            pair[(i // 3) % 3] = alternate
            layouts.extend([((match,) * 3, tuple(boxes)), (tuple(pair), tuple(boxes))])
        for e in recorded:
            layouts.remove((e.block_colors, e.box_colors))
        self._queue = layouts
        self._rng.shuffle(self._queue)

    def next(self):
        if not self._queue:
            return super().next()
        blocks, boxes = self._queue.pop()
        plan = EpisodePlan(blocks, boxes, tuple(self._sample_xy(b) for b in BLOCKS))
        plan.validate_collection()
        return plan

    def retry(self, plan):
        if plan.needed:
            self._queue.insert(0, (plan.block_colors, plan.box_colors))


def read_recorded_episodes(dataset_root: Path) -> list[RecordedEpisode]:
    """The block colors and start positions of every episode in a LeRobot v3 dataset (first frames)."""
    import pandas as pd

    names = {tuple(round(v, 3) for v in rgb): name for name, rgb in TRAIN_COLORS.items()}
    columns = [f"{prefix}.{b}" for prefix in ("object_color", "object_position") for b in BLOCKS]
    columns += [f"object_color.{b}" for b in BOXES]
    episodes = {}
    for shard in sorted((dataset_root / "data").glob("**/*.parquet")):
        frames = pd.read_parquet(shard, columns=["episode_index", "frame_index", *columns])
        for _, row in frames[frames["frame_index"] == 0].iterrows():
            episodes[row["episode_index"]] = RecordedEpisode(
                tuple(names[tuple(round(float(v), 3) for v in row[f"object_color.{b}"])] for b in BLOCKS),
                tuple(tuple(float(v) for v in row[f"object_position.{b}"][:2]) for b in BLOCKS),
                tuple(names[tuple(round(float(v), 3) for v in row[f"object_color.{b}"])] for b in BOXES),
            )
    return [episodes[i] for i in sorted(episodes)]


# meta/collection_log.jsonl: one line per saved episode, kept for the state machine / teleoperation ratio.


def log_path(dataset_root: Path) -> Path:
    return dataset_root / "meta" / "collection_log.jsonl"


def append_log(dataset_root: Path, episode: int, method: str, round_: int, seed: int) -> None:
    with log_path(dataset_root).open("a") as file:
        file.write(json.dumps({"episode": episode, "method": method, "round": round_, "seed": seed}) + "\n")


def count_methods(dataset_root: Path) -> Counter:
    path = log_path(dataset_root)
    return Counter(json.loads(line)["method"] for line in path.read_text().splitlines()) if path.is_file() else Counter()
