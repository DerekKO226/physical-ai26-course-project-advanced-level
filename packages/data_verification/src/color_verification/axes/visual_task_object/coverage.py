"""Episodes per color assignment: which palette color each block has, counted over the 60 cases."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from rdflib import Graph, URIRef

from data_verification.graph import CP, index_literal
from data_verification.verifier import AxisCheck, Finding

COLOR_TOLERANCE = 1e-3
"""Largest difference per channel between a recorded color and its palette color (the recorder stores float32)."""


def rgb(graph: Graph, node) -> tuple[float, ...]:
    return tuple(float(graph.value(node, p)) for p in (CP.colorR, CP.colorG, CP.colorB))


@dataclass
class ColorAssignmentCheck(AxisCheck):
    minimum: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    """Assignment name ("<bridge>-<cylinder>-<triangle>") -> episodes."""

    def lines(self) -> list[str]:
        """The assignments met, in total and per combination of three colors."""
        met = sum(n >= self.minimum for n in self.counts.values())
        lines = [f"{met}/{len(self.counts)} color assignments have at least {self.minimum} episode(s)"]
        groups: dict[str, list[int]] = {}
        for name, count in self.counts.items():
            groups.setdefault(", ".join(sorted(name.split("-"))), []).append(count)
        for colors, counts in sorted(groups.items()):
            met = sum(n >= self.minimum for n in counts)
            lines.append(f"  {colors:<24} {sum(counts):>4} episodes, {met}/{len(counts)} assignments met")
        return [*lines, ""]


def check_color_assignments(graph: Graph, dataset: URIRef, axis: str) -> ColorAssignmentCheck:
    """Count the episodes of every assignment; episodes with a color outside the palette are violations."""
    req = next(graph.subjects(CP.minEpisodesPerAssignment))
    palette = {str(graph.value(c, CP.name)): rgb(graph, c) for c in graph.objects(req, CP.hasPaletteColor)}
    blocks = sorted(str(b) for b in graph.objects(req, CP.blockName))

    counts: Counter = Counter()
    unknown = []
    for episode in graph.objects(dataset, CP.hasEpisode):
        recorded = {str(graph.value(c, CP.name)): rgb(graph, c) for c in graph.objects(episode, CP.hasObjectColor)}
        if not set(blocks) <= set(recorded):
            continue  # reported by the SHACL shape
        names = [
            next((n for n, color in palette.items() if max(abs(a - b) for a, b in zip(recorded[block], color)) <= COLOR_TOLERANCE), None)
            for block in blocks
        ]
        if None in names:
            unknown.append(str(episode))
        else:
            counts["-".join(names)] += 1

    result = ColorAssignmentCheck(axis, minimum=int(graph.value(req, CP.minEpisodesPerAssignment)))
    for assignment in graph.objects(req, CP.hasAssignment):
        name = str(graph.value(assignment, CP.name))
        result.counts[name] = counts[name]
        result.derived.add((assignment, CP.episodeCount, index_literal(counts[name])))
        if counts[name] < result.minimum:
            message = f"Color assignment {name} has {counts[name]} episode(s); needs at least {result.minimum}"
            result.findings.append(Finding("Violation", message, [str(assignment)], axis))
    if unknown:
        result.findings.append(Finding("Violation", "Episode uses a block color outside the training palette", sorted(unknown), axis))
    return result
