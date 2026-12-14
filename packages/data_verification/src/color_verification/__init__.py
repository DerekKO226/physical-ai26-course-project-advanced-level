"""Adds the Visual Task Object axis (color combinations) to the course project's data_verification."""

from data_verification import registry

from .axes.visual_task_object import VisualTaskObjectVerifier

registry.VERIFIERS.append(VisualTaskObjectVerifier())
