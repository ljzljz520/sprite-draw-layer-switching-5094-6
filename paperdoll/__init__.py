"""Paper-doll cutout animation: draw-order swap engine and editor."""
from .editor import ActionSegment, EditorError, PaperDollEditor
from .model import Figure, Pose
from .occlusion import ConstraintGraph, CycleError
from .render import SceneEngine, SceneResult
from .timeline import (
    POLICY_POSE,
    POLICY_TIME,
    Timeline,
    build_double_cross_scene,
    build_handoff_scene,
    reverse_playback,
)

__all__ = [
    "ActionSegment", "EditorError", "PaperDollEditor",
    "Figure", "Pose", "ConstraintGraph", "CycleError",
    "SceneEngine", "SceneResult",
    "POLICY_POSE", "POLICY_TIME", "Timeline",
    "build_double_cross_scene", "build_handoff_scene",
    "reverse_playback",
]
