"""Paper-doll cutout animation: draw-order swap engine and editor."""
from .binding import (
    BIND_LEFT,
    BIND_RIGHT,
    POLICY_KEEP_INNER_BRUSH,
    POLICY_SUPPRESS_COVER_TYPE,
    BookBinding,
    RecheckExhausted,
    RecheckGate,
    binding_revealed_gesture,
    match_skeleton_pose,
    triage_page_show_through,
    verify_folded_mockup,
)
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
    "BookBinding", "BIND_LEFT", "BIND_RIGHT",
    "POLICY_KEEP_INNER_BRUSH", "POLICY_SUPPRESS_COVER_TYPE",
    "RecheckGate", "RecheckExhausted", "binding_revealed_gesture",
    "match_skeleton_pose", "verify_folded_mockup",
    "triage_page_show_through",
]
