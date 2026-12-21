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


def _dataset_link(repo_id: str | None) -> str:
    return f"[{repo_id}](https://huggingface.co/datasets/{repo_id})" if repo_id else "unknown"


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
    def shapes(self) -> str:
        """The block shapes of the scenes: ``mixed`` (the task; also logs written before the field existed) or
        ``all_bridge`` (the ablation)."""
        return self.header.get("shapes", "mixed")

    @property
    def train_dataset(self) -> str | None:
        """The dataset the checkpoint was trained on (``dataset.repo_id`` of its ``train_config.json``), if known."""
        return self.header.get("train_dataset")

    @property
    def group(self) -> str:
        """The report section of the log: its checkpoint, and the shapes unless they are the task's own."""
        return self.checkpoint if self.shapes == "mixed" else f"{self.checkpoint} (shapes: {self.shapes})"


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
    """Markdown tables per checkpoint and block shapes (``EvalLog.group``): the main metrics, the failure categories
    and the matching per color."""
    lines = []
    invalid = {node.split("/run/")[0] for f in findings if f.severity == "Violation" for node in f.focus_nodes}
    if findings:
        lines += ["## Spec findings", ""]
        lines += [f"- **{f.severity}** {f.message} ({len(f.focus_nodes)} node(s))" for f in findings] + [""]
    for checkpoint in sorted({log.group for log in logs}):
        mine = {log.setting: log for log in logs if log.group == checkpoint}
        results = {s: metrics(mine[s].runs) for s in settings if s in mine}
        base = results.get(settings[0])
        trained_on = next(iter(mine.values())).train_dataset  # one checkpoint, one training dataset
        lines += [f"## {checkpoint}", "", f"Trained on {_dataset_link(trained_on)}", ""]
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
