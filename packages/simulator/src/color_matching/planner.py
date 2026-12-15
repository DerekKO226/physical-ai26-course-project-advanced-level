"""Decide the scene of every recorded episode, so that a collection round ends evenly covered.

A case is one assignment of three different training colors to the three blocks (60 in total). The
planner is given the episodes already in the dataset and queues what is still missing, so an
interrupted session and round 2 continue from the same state.

``ReplayPlanner`` instead repeats the scenes of another dataset episode by episode, for an ablation that changes
only something the plan does not hold (the block shapes).
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .layout import BLOCK_RANGE, BLOCK_REFERENCE_XY, BLOCKS, BOXES, GRID, TRAIN_COLORS

CASES = list(itertools.permutations(TRAIN_COLORS, len(BLOCKS)))
EPISODES_PER_CASE = {1: 2, 2: 3}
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
    light: tuple[float, float] | None = None
    """Intensity and color temperature (K) of the light; None leaves it to the light randomization."""
    source_episode: int | None = None
    """For a replayed scene: its episode in the source dataset."""


@dataclass(frozen=True)
class RecordedEpisode:
    block_colors: tuple[str, ...]
    block_xy: tuple[tuple[float, float], ...]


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
        # Episodes planned per cell: retries count too, so a cell that keeps failing does not block the round.
        self._cells = {b: Counter(grid_cell(b, e.block_xy[i]) for e in recorded) for i, b in enumerate(BLOCKS)}

    @property
    def remaining(self) -> int:
        return len(self._queue)

    def next(self) -> EpisodePlan:
        needed = bool(self._queue)
        case = self._queue.pop(0) if needed else self._rng.choice(CASES)
        boxes = tuple(self._rng.sample(case, len(case)))
        return EpisodePlan(case, boxes, tuple(self._sample_xy(b) for b in BLOCKS), needed)

    def retry(self, plan: EpisodePlan) -> None:
        """Queue the case of an episode that was not saved again, with new positions."""
        if plan.needed:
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


def _first_frames(dataset_root: Path, columns: list[str]):
    """The first frame of every episode of a LeRobot v3 dataset, ``columns`` only, in episode order."""
    import pandas as pd

    rows = {}
    for shard in sorted((dataset_root / "data").glob("**/*.parquet")):
        frames = pd.read_parquet(shard, columns=["episode_index", "frame_index", *columns])
        for _, row in frames[frames["frame_index"] == 0].iterrows():
            rows[int(row["episode_index"])] = row
    return [rows[i] for i in sorted(rows)]


_COLOR_NAMES = {tuple(round(v, 3) for v in rgb): name for name, rgb in TRAIN_COLORS.items()}


def _color(row, name: str) -> str:
    return _COLOR_NAMES[tuple(round(float(v), 3) for v in row[f"object_color.{name}"])]


def _xy(row) -> tuple[tuple[float, float], ...]:
    return tuple(tuple(float(v) for v in row[f"object_position.{b}"][:2]) for b in BLOCKS)


def read_recorded_episodes(dataset_root: Path) -> list[RecordedEpisode]:
    """The block colors and start positions of every episode in a LeRobot v3 dataset (first frames)."""
    columns = [f"{prefix}.{b}" for prefix in ("object_color", "object_position") for b in BLOCKS]
    return [RecordedEpisode(tuple(_color(row, b) for b in BLOCKS), _xy(row)) for row in _first_frames(dataset_root, columns)]


def read_episode_plans(dataset_root: Path) -> list[EpisodePlan]:
    """The scene of every episode in a LeRobot v3 dataset (first frames): block and box colors, block start
    positions and light, with ``source_episode`` set to its episode index."""
    columns = [
        *(f"object_color.{n}" for n in BLOCKS + BOXES),
        *(f"object_position.{b}" for b in BLOCKS),
        "lighting.light",
    ]
    return [
        EpisodePlan(
            tuple(_color(row, b) for b in BLOCKS),
            tuple(_color(row, b) for b in BOXES),
            _xy(row),
            light=tuple(float(v) for v in row["lighting.light"]),
            source_episode=i,
        )
        for i, row in enumerate(_first_frames(dataset_root, columns))
    ]


class ReplayPlanner:
    """Gives the scenes of a source dataset in its episode order, starting at episode ``start``.

    The same interface as ``CollectionPlanner``. An episode that is not saved is tried again with the same scene,
    so episode i of the new dataset stays the scene of episode i of the source. After ``max_attempts`` failures
    of the same scene it gives no more scenes (``remaining`` 0, ``stopped_at`` set) instead of skipping it, so the
    recording ends normally and closes the dataset.
    """

    def __init__(self, plans: list[EpisodePlan], start: int = 0, max_attempts: int = 3):
        self._queue = list(plans[start:])
        self._max_attempts = max_attempts
        self._attempts = Counter()
        self.stopped_at: int | None = None
        """The source episode that failed ``max_attempts`` times, if any."""

    @property
    def remaining(self) -> int:
        return len(self._queue)

    def next(self) -> EpisodePlan:
        if not self._queue:  # done: an extra env still needs a scene, which must not be saved
            return EpisodePlan(CASES[0], CASES[0], tuple(BLOCK_REFERENCE_XY[b] for b in BLOCKS), needed=False)
        plan = self._queue.pop(0)
        self._attempts[plan.source_episode] += 1
        return plan

    def retry(self, plan: EpisodePlan) -> None:
        """Put the scene of an episode that was not saved first in line again. Plans of other planners are ignored."""
        if not plan.needed or plan.source_episode is None:
            return
        if self._attempts[plan.source_episode] >= self._max_attempts:
            self.stopped_at = plan.source_episode
            self._queue.clear()
            return
        self._queue.insert(0, plan)


# meta/collection_log.jsonl: one line per saved episode, kept for the state machine / teleoperation ratio.


def log_path(dataset_root: Path) -> Path:
    return dataset_root / "meta" / "collection_log.jsonl"


def append_log(dataset_root: Path, episode: int, method: str, round_: int, seed: int, **extra) -> None:
    """``extra``: more fields, such as ``source_episode`` and ``shapes`` of a replayed episode."""
    with log_path(dataset_root).open("a") as file:
        file.write(json.dumps({"episode": episode, "method": method, "round": round_, "seed": seed, **extra}) + "\n")


def count_methods(dataset_root: Path) -> Counter:
    path = log_path(dataset_root)
    return Counter(json.loads(line)["method"] for line in path.read_text().splitlines()) if path.is_file() else Counter()
