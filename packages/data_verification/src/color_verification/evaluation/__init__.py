"""The evaluation tests (proposal section 6): check outcome logs against eval/evaluation.ttl and compute the metrics.

Files:
  ontology.ttl  EvaluationPlan, EvaluationSetting, EvaluationLog, EvaluationRun
  shapes.ttl    SHACL rules: is every log a run of its test (seed, time limit, episodes, colors, even combinations)?

An outcome log is written by the eval files (outputs/eval/<time>.jsonl): a header with the test, the seed and
the rollout command, then one line per episode with its colors and the outcome of every block.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from importlib.resources import files
from itertools import combinations as subsets
from itertools import combinations_with_replacement
from pathlib import Path
from urllib.parse import quote

from rdflib import RDF, Graph, Literal, URIRef

from data_verification.graph import CP
from data_verification.verifier import Finding, core_graph, run_shacl

FAILURES = {  # episode failure category <- the first block outcome found, in this order
    "wrong_box": "wrong box",
    "placement_error": "placement error",
    "dropped": "drop during transport",
    "held": "timeout",
    "not_grasped": "grasp failure",
}
IN_A_BOX = ("correct", "placement_error", "wrong_box")
IN_ITS_BOX = ("correct", "placement_error")


def _flag(argv: list[str], name: str) -> str | None:
    """The value of ``--name`` in a command line (``--name v`` or ``--name=v``)."""
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


@dataclass
class EvalLog:
    path: Path
    header: dict
    runs: list[dict] = field(default_factory=list)

    @property
    def setting(self) -> str:
        return self.header["setting"]

    @property
    def checkpoint(self) -> str:
        return _flag(self.header.get("argv", []), "--policy_checkpoint_path") or "(no checkpoint)"

    @property
    def policy(self) -> str:
        """The checkpoint, and the action horizon when the rollout replaced it (``--policy_action_horizon``)."""
        horizon = _flag(self.header.get("argv", []), "--policy_action_horizon")
        return f"{self.checkpoint}, action horizon {horizon}" if horizon else self.checkpoint


def read_log(path: str | Path) -> EvalLog:
    lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return EvalLog(Path(path), lines[0], sorted(lines[1:], key=lambda r: r["episode"]))


def _graph(plan: Graph, logs: list[EvalLog]) -> Graph:
    """The plan, every setting's combinations, and the logs as RDF."""
    data = Graph()
    data += plan
    blocks = len(set(plan.objects(None, CP.blockName)))
    for setting in plan.subjects(RDF.type, CP.EvaluationSetting):
        palette = sorted(str(plan.value(c, CP.name)) for c in plan.objects(setting, CP.hasPaletteColor))
        k = int(plan.value(setting, CP.distinctBlockColors))
        u = int(plan.value(setting, CP.unmatchedColors) or 0)
        for colors in combinations_with_replacement(palette, blocks):
            for unmatched in subsets(sorted(set(colors)), u) if len(set(colors)) == k else ():
                data.add((setting, CP.hasCombination, Literal(_combination(colors, unmatched))))
    for log in logs:
        node = URIRef(f"urn:eval-log:{quote(str(log.path))}")
        data.add((node, RDF.type, CP.EvaluationLog))
        data.add((node, CP.settingName, Literal(log.setting)))
        data.add((node, CP.seed, Literal(int(log.header["seed"]))))
        data.add((node, CP.episodeLengthS, Literal(float(log.header["episode_length_s"]))))
        for record in log.runs:
            run = URIRef(f"{node}/run/{record['episode']}")
            colors = record["factors"]["object_color"]
            block_colors = [colors[b] for b in record["outcome"]]
            box_colors = {c for name, c in colors.items() if name not in record["outcome"]}
            data.add((node, CP.hasEvaluationRun, run))
            data.add((run, RDF.type, CP.EvaluationRun))
            data.add((run, CP["index"], Literal(record["episode"])))
            data.add((run, CP.colorCombination, Literal(_combination(block_colors, set(block_colors) - box_colors))))
            for name, color in colors.items():
                data.add((run, CP.blockColorName if name in record["outcome"] else CP.boxColorName, Literal(color)))
    return data


def _combination(block_colors, unmatched) -> str:
    """E.g. "blue-red-red", or "blue-green-red without red" when no box has the color red."""
    name = "-".join(sorted(block_colors))
    return f"{name} without {'-'.join(sorted(unmatched))}" if unmatched else name


def check_logs(plan_path: str | Path, logs: list[EvalLog]) -> list[Finding]:
    """SHACL findings of the plan and of every log against its test."""
    package = files(__name__)
    ontology = core_graph("ontology", "core.ttl")
    ontology.parse(data=package.joinpath("ontology.ttl").read_text(), format="turtle")
    shapes = Graph().parse(data=package.joinpath("shapes.ttl").read_text(), format="turtle")
    return run_shacl(_graph(Graph().parse(plan_path), logs), {"evaluation": shapes}, ontology, path_prefix=False)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class Metrics:
    episodes: int
    successes: int
    blocks: int
    """Blocks whose color a box has: they belong in a box."""
    in_a_box: int
    """Of those, the blocks in a box."""
    in_its_box: int
    """Blocks in the box of their color."""
    in_any_box: int
    """Blocks in a box, the unmatched ones included."""
    unmatched: int
    """Blocks whose color no box has: they belong on the table."""
    on_table: int
    """Of those, the blocks left on the table."""
    times: list[float]
    failures: Counter
    per_color: dict[str, tuple[int, int]]
    """Block color -> (blocks of it in the box of their color, blocks of it in a box)."""

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes if self.episodes else 0.0


def metrics(runs: list[dict]) -> Metrics:
    """The proposal's metrics over ``runs``: success, color matching, placement, time, failure categories, and how
    often a block whose color no box has is left on the table."""
    outcomes = []  # (block color, outcome, whether a box has its color) of every block
    for r in runs:
        colors = r["factors"]["object_color"]
        box_colors = {c for name, c in colors.items() if name not in r["outcome"]}
        outcomes += [(colors[b], o, colors[b] in box_colors) for b, o in r["outcome"].items()]
    failures = Counter(
        next(name for key, name in FAILURES.items() if key in r["outcome"].values())
        for r in runs
        if r["status"] != "succeeded"
    )
    per_color = {}
    for color in sorted({c for c, _, _ in outcomes}):
        mine = [o for c, o, _ in outcomes if c == color]
        per_color[color] = (sum(o in IN_ITS_BOX for o in mine), sum(o in IN_A_BOX for o in mine))
    return Metrics(
        episodes=len(runs),
        successes=sum(r["status"] == "succeeded" for r in runs),
        blocks=sum(has_box for *_, has_box in outcomes),
        in_a_box=sum(o in IN_A_BOX for _, o, has_box in outcomes if has_box),
        in_its_box=sum(o in IN_ITS_BOX for _, o, _ in outcomes),
        in_any_box=sum(o in IN_A_BOX for _, o, _ in outcomes),
        unmatched=sum(not has_box for *_, has_box in outcomes),
        on_table=sum(o == "on_table" for _, o, _ in outcomes),
        times=[r["time_s"] for r in runs if r["status"] == "succeeded"],
        failures=failures,
        per_color=per_color,
    )


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}% ({n}/{d})" if d else "-"


def report(logs: list[EvalLog], settings: list[str], findings: list[Finding]) -> str:
    """Markdown tables per checkpoint: the main metrics, the failure categories and the matching per color."""
    lines = []
    invalid = {node.split("/run/")[0] for f in findings if f.severity == "Violation" for node in f.focus_nodes}
    if findings:
        lines += ["## Spec findings", ""]
        lines += [f"- **{f.severity}** {f.message} ({len(f.focus_nodes)} node(s))" for f in findings] + [""]
    for checkpoint in sorted({log.policy for log in logs}):
        mine = {log.setting: log for log in logs if log.policy == checkpoint}
        results = {s: metrics(mine[s].runs) for s in settings if s in mine}
        base = results.get(settings[0])
        lines += [f"## {checkpoint}", ""]
        lines += [
            "| Test | Episodes | Success (95% CI) | Gap | Color matching | Placement | Left on the table | Time (s) "
            "| Follows the test |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for setting, m in results.items():
            low, high = wilson(m.successes, m.episodes)
            gap = f"{100 * (base.success_rate - m.success_rate):+.1f} pt" if base and setting != settings[0] else "-"
            time = f"{sum(m.times) / len(m.times):.1f}" if m.times else "-"
            valid = "no" if f"urn:eval-log:{quote(str(mine[setting].path))}" in invalid else "yes"
            lines.append(
                f"| {setting} | {m.episodes} | {100 * m.success_rate:.1f}% [{100 * low:.1f}, {100 * high:.1f}] | {gap} "
                f"| {_pct(m.in_its_box, m.in_any_box)} | {_pct(m.in_a_box, m.blocks)} | {_pct(m.on_table, m.unmatched)} "
                f"| {time} | {valid} |"
            )
        lines += ["", "Failed episodes by cause:", "", "| Test | " + " | ".join(FAILURES.values()) + " |"]
        lines.append("|---|" + "---|" * len(FAILURES))
        for setting, m in results.items():
            lines.append(f"| {setting} | " + " | ".join(str(m.failures[n]) for n in FAILURES.values()) + " |")
        lines += ["", "Color matching per block color (chance with three boxes: 33%):", ""]
        lines += ["| Test | Color | Color matching |", "|---|---|---|"]
        for setting, m in results.items():
            lines += [f"| {setting} | {c} | {_pct(right, placed)} |" for c, (right, placed) in m.per_color.items()]
        lines.append("")
    return "\n".join(lines)


# ---- Box choice (logs with a ``box`` field) -----------------------------------------------------------------------

POSITIONS = {"box_left": "left", "box_center": "center", "box_right": "right"}
ASSIGNMENTS = ("all right", "two swapped", "three shifted", "two in one box", "not all in a box")


@dataclass
class BoxChoice:
    """Where the blocks went, over the blocks that ended in a box and whose color a box has."""

    per_block: dict[str, tuple[int, int]]
    """Block (also the pick step) -> (blocks in the box of their color, blocks in a box)."""
    per_position: dict[str, tuple[int, int]]
    """Position of the box of the block's color -> (blocks in it, blocks in a box)."""
    confusion: Counter
    """(position of the box of the block's color, position of the box it is in) -> blocks."""
    assignments: Counter
    """Episodes per kind of assignment, of those whose blocks each have a box of their own."""


def has_boxes(runs: list[dict]) -> bool:
    return bool(runs) and all("box" in r for r in runs)


def _target_boxes(colors: dict[str, str], blocks) -> dict[str, str | None]:
    """Block -> the box of its color, or None."""
    by_color = {c: name for name, c in colors.items() if name not in blocks}
    return {b: by_color.get(colors[b]) for b in blocks}


def box_choice(runs: list[dict]) -> BoxChoice:
    """Which box every block went into, per pick step, per position and per kind of assignment."""
    per_block, per_position = Counter(), Counter()
    placed_block, placed_position = Counter(), Counter()
    confusion, assignments = Counter(), Counter()
    for r in runs:
        blocks = list(r["outcome"])
        target = _target_boxes(r["factors"]["object_color"], blocks)
        chosen = r["box"]
        for b in blocks:
            if target[b] is None or chosen[b] is None:
                continue
            right = chosen[b] == target[b]
            placed_block[b] += 1
            per_block[b] += right
            placed_position[POSITIONS[target[b]]] += 1
            per_position[POSITIONS[target[b]]] += right
            confusion[(POSITIONS[target[b]], POSITIONS[chosen[b]])] += 1
        if None in target.values() or len(set(target.values())) < len(blocks):
            continue
        if None in chosen.values():
            kind = "not all in a box"
        elif len(set(chosen.values())) < len(blocks):
            kind = "two in one box"
        else:
            wrong = sum(chosen[b] != target[b] for b in blocks)
            kind = {0: "all right", 2: "two swapped", 3: "three shifted"}[wrong]
        assignments[kind] += 1
    return BoxChoice(
        per_block={b: (per_block[b], n) for b, n in placed_block.items()},
        per_position={p: (per_position[p], placed_position[p]) for p in POSITIONS.values() if placed_position[p]},
        confusion=confusion,
        assignments=assignments,
    )


def training_counts(dataset: str | Path) -> tuple[Counter, Counter]:
    """(block color, box position) and (block, box position) counts of a LeRobot dataset's episodes: the position
    is that of the box with the block's color. Colors are read from ``object_color.*`` of each episode's first frame."""
    import pandas as pd

    from color_matching.layout import BLOCKS, BOXES, COLORS

    names = {tuple(round(v, 3) for v in rgb): name for name, rgb in COLORS.items()}
    frames = pd.concat(pd.read_parquet(p) for p in sorted(Path(dataset).glob("data/*/*.parquet")))
    first = frames[frames["frame_index"] == 0]
    by_color, by_block = Counter(), Counter()
    for _, row in first.iterrows():
        colors = {n: names[tuple(round(float(v), 3) for v in row[f"object_color.{n}"])] for n in BLOCKS + BOXES}
        for b, box in _target_boxes(colors, BLOCKS).items():
            if box is not None:
                by_color[(colors[b], POSITIONS[box])] += 1
                by_block[(b, POSITIONS[box])] += 1
    return by_color, by_block


def mcnemar(a: list[dict], b: list[dict]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test of episode success over the episodes both runs have, paired by episode index.
    Returns (successes of a only, successes of b only, p-value)."""
    success_a = {r["episode"]: r["status"] == "succeeded" for r in a}
    success_b = {r["episode"]: r["status"] == "succeeded" for r in b}
    paired = sorted(success_a.keys() & success_b.keys())
    only_a = sum(success_a[e] and not success_b[e] for e in paired)
    only_b = sum(success_b[e] and not success_a[e] for e in paired)
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n if n else 1.0
    return only_a, only_b, min(1.0, 2 * tail)


def box_choice_report(logs: list[EvalLog], counts: tuple[Counter, Counter] | None = None) -> str:
    """Markdown tables of ``box_choice`` per log that has the ``box`` field, next to the training data's counts."""
    lines = []
    for log in logs:
        if not has_boxes(log.runs):
            continue
        c = box_choice(log.runs)
        lines += [f"## Box choice: {log.policy}, {log.setting}", ""]
        lines += ["Blocks in the box of their color, of those in a box, per block (the pick order):", ""]
        header = "| Block | In its box |" + (" Training episodes per box position (L/C/R) |" if counts else "")
        lines += [header, "|---|---|" + ("---|" if counts else "")]
        for b, (right, placed) in c.per_block.items():
            row = f"| {b} | {_pct(right, placed)} |"
            if counts:
                row += " " + "/".join(str(counts[1][(b, p)]) for p in POSITIONS.values()) + " |"
            lines.append(row)
        lines += ["", "Per position of the box of the block's color (rows) and the box it went into (columns):", ""]
        lines += ["| Box of its color | In its box | " + " | ".join(POSITIONS.values()) + " |", "|---|---|---|---|---|"]
        for p, (right, placed) in c.per_position.items():
            cells = " | ".join(str(c.confusion[(p, q)]) for q in POSITIONS.values())
            lines.append(f"| {p} | {_pct(right, placed)} | {cells} |")
        lines += ["", "Episodes by assignment:", "", "| " + " | ".join(ASSIGNMENTS) + " |", "|---" * len(ASSIGNMENTS) + "|"]
        lines += ["| " + " | ".join(str(c.assignments[k]) for k in ASSIGNMENTS) + " |", ""]
    if counts:
        colors = sorted({color for color, _ in counts[0]})
        lines += ["## Training data: episodes per block color and box position", ""]
        lines += ["| Color | " + " | ".join(POSITIONS.values()) + " |", "|---|---|---|---|"]
        lines += [f"| {k} | " + " | ".join(str(counts[0][(k, p)]) for p in POSITIONS.values()) + " |" for k in colors]
        lines.append("")
    return "\n".join(lines)


def compare_report(a: EvalLog, b: EvalLog) -> str:
    """Success, color matching and McNemar's test of two logs of the same test and seed."""
    if (a.setting, a.header["seed"]) != (b.setting, b.header["seed"]):
        raise ValueError(f"Not the same test and seed: {a.setting}/{a.header['seed']} and {b.setting}/{b.header['seed']}")
    only_a, only_b, p = mcnemar(a.runs, b.runs)
    lines = [f"## Paired comparison: {a.setting}", "", "| Run | Success | Color matching | Successes only here |"]
    lines.append("|---|---|---|---|")
    for log, only in ((a, only_a), (b, only_b)):
        m = metrics(log.runs)
        lines.append(f"| {log.policy} | {_pct(m.successes, m.episodes)} | {_pct(m.in_its_box, m.in_any_box)} | {only} |")
    lines += ["", f"Exact McNemar test over the paired episodes: p = {p:.3g}", ""]
    return "\n".join(lines)
