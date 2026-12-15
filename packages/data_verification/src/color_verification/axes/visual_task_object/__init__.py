"""Visual Task Object axis (STAR-Gen V-OBJ): does the dataset have every assignment of the training colors to the blocks?

Files:
  ontology.ttl  VisualTaskObjectAxis, its requirement, palette colors, color assignments
  shapes.ttl          SHACL rules on the dataset (colors recorded, every block has its box, three different colors; spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has the color names of the blocks)
  coverage.py         episodes per color assignment (verify), and per rollout run (compare)

Rollout runs are read from the outcome log of the eval files (outputs/eval/), whose factors include object_color:
the color name of every block and box. The course's rollout log has no colors.

The colors are read from the object_color.<name> columns by the Object Properties verifier, which ingests them for every dataset.
"""

from __future__ import annotations

from itertools import permutations

from rdflib import RDF, BNode, Graph, Literal, URIRef

from data_verification.graph import CP
from data_verification.spec_template import value_type_errors
from data_verification.rollout_log import RolloutLog
from data_verification.verifier import AxisCheck, AxisComparison, Verifier

from .coverage import check_color_assignments, compare_color_assignments


class VisualTaskObjectVerifier(Verifier):
    name = "visual_task_object"
    axis_class = CP.VisualTaskObjectAxis
    package = __name__

    def spec_errors(self, spec: Graph) -> list[str]:
        errors = value_type_errors(spec, [CP.colorR, CP.colorG, CP.colorB], [CP.minEpisodesPerAssignment], lambda n: spec.value(n, CP.name))
        if len(list(spec.subjects(RDF.type, CP.ColorMatchingRequirement))) != 1:
            errors.append("Spec must declare exactly one cp:ColorMatchingRequirement")
        return errors

    def derive_spec(self, spec: Graph) -> None:
        """Add one ColorAssignment per way to give the blocks different palette colors."""
        req = next(spec.subjects(RDF.type, CP.ColorMatchingRequirement))
        colors = sorted(str(spec.value(c, CP.name)) for c in spec.objects(req, CP.hasPaletteColor))
        for case in permutations(colors, len(list(spec.objects(req, CP.blockName)))):
            name = "-".join(case)
            assignment = URIRef(f"{req}/assignment/{name}")
            spec.add((req, CP.hasAssignment, assignment))
            spec.add((assignment, RDF.type, CP.ColorAssignment))
            spec.add((assignment, CP.name, Literal(name)))

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_color_assignments(graph, dataset, self.name)

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        for run in log.runs:
            for name, color in run.factors.get("object_color", {}).items():
                node = BNode()
                graph.add((URIRef(f"{rollout}/run/{run.index}"), CP.hasColorName, node))
                graph.add((node, CP.name, Literal(name)))
                graph.add((node, CP.colorName, Literal(str(color))))
        return []

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_color_assignments(graph, rollout, dataset, self.name)
