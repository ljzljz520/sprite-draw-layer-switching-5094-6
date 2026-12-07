"""Paper-doll animation editor: drag interactions, per-segment occlusion
ordering with acyclic validation, SVG/JSON export and provenance.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import Point, segments_intersect
from .model import (
    LEFT_ARM,
    Pose,
    RIGHT_ARM,
)
from .occlusion import (
    Constraint,
    ConstraintGraph,
    CycleError,
    detect_forearm_crossing,
)
from .render import ORDERABLE, SceneEngine, SceneResult
from .timeline import Timeline

Point3 = List[Point]


@dataclass
class ActionSegment:
    seg_id: str
    start: int
    end: int
    front: str
    back: str
    reason: str

    def constraint(self) -> Constraint:
        return Constraint(self.front, self.back, self.start, self.end,
                          f"{self.seg_id}: {self.reason}")


class EditorError(ValueError):
    pass


class PaperDollEditor:
    """Headless editor core.  The web/curses front-ends call these methods;
    every mutating operation records the original values it consumed."""

    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.engine = SceneEngine()
        self.segments: List[ActionSegment] = []
        self.history: List[dict] = []
        self._result: Optional[SceneResult] = None

    # ------------------------------------------------------------------
    def drag_arm_across_torso(self, frame: int, arm_id: str,
                              new_wrist: Point) -> dict:
        """Drag an arm's wrist across the torso.

        When the dragged forearm ends up intersecting the other forearm, a
        new action segment + ordering constraint is created (or the current
        one is updated) and the layer table reflects it on the next resolve.
        """
        pose = self.timeline.poses[frame]
        old = {"wrist": tuple(pose.chain(arm_id)[-1])}
        chain = pose.chain(arm_id)
        chain[-1] = (float(new_wrist[0]), float(new_wrist[1]))
        crossing = detect_forearm_crossing(pose.left_chain,
                                           pose.right_chain)
        segment = None
        if crossing is not None:
            front, detail = self._front_at_crossing(pose, crossing)
            back = LEFT_ARM if front == RIGHT_ARM else RIGHT_ARM
            seg_id = f"seg_{len(self.segments)}"
            segment = ActionSegment(
                seg_id, frame, frame, front, back,
                f"drag {arm_id} wrist to {new_wrist}; {detail}")
            self._replace_or_add(frame, segment)
            self.engine.graph.add(segment.constraint())
        self.history.append({
            "op": "drag_arm_across_torso",
            "frame": frame, "arm": arm_id,
            "old_wrist": old["wrist"], "new_wrist": tuple(new_wrist),
            "crossing": None if crossing is None else
            {"point": crossing.point, "t": crossing.t, "u": crossing.u},
            "segment": None if segment is None else seg_id,
        })
        self._result = None
        return self.history[-1]

    def _front_at_crossing(self, pose, crossing) -> Tuple[str, str]:
        from .occlusion import geometric_winner
        return geometric_winner(pose, crossing)

    def _replace_or_add(self, frame: int, segment: ActionSegment) -> None:
        for i, existing in enumerate(self.segments):
            if existing.start <= frame <= existing.end:
                self.segments[i] = segment
                return
        self.segments.append(segment)

    def set_segment_order(self, seg_id: str, front: str, back: str) -> None:
        """Change the local occlusion order inside one action segment.

        The no-cycle rule is checked immediately; an illegal ordering is
        rejected without mutating state.
        """
        seg = next((s for s in self.segments if s.seg_id == seg_id), None)
        if seg is None:
            raise EditorError(f"unknown segment {seg_id}")
        trial = Constraint(front, back, seg.start, seg.end, seg.reason)
        own = seg.constraint()
        graph = ConstraintGraph()
        for c in self.engine.graph.constraints:
            # keep every external constraint (including ones covering this
            # frame); only this segment's own current rule is replaced
            if (c.front == own.front and c.back == own.back
                    and c.start == own.start and c.end == own.end
                    and c.reason == own.reason):
                continue
            graph.add(c)
        graph.add(trial)
        try:
            graph.check_acyclic(seg.start, ORDERABLE)
        except CycleError as exc:
            raise EditorError(str(exc)) from exc
        seg.front, seg.back = front, back
        self._rebuild_constraints()
        self.history.append({"op": "set_segment_order", "segment": seg_id,
                             "front": front, "back": back})
        self._result = None

    def _rebuild_constraints(self) -> None:
        self.engine.graph.constraints = []
        for seg in self.segments:
            self.engine.graph.add(seg.constraint())

    def validate_acyclic(self, frame: int) -> None:
        self.engine.graph.check_acyclic(frame, ORDERABLE)

    def scrub_count(self) -> int:
        result = self.resolve()
        return self.engine.scrub_count(self.timeline, result.resolutions)

    def no_flashback(self) -> dict:
        result = self.resolve()
        orders = {f: r.order for f, r in result.resolutions.items()}
        crossing_frames = {
            f for f, r in result.resolutions.items()
            if r.crossing is not None}
        return self.engine.no_flashback(orders, crossing_frames)

    # ------------------------------------------------------------------
    def resolve(self) -> SceneResult:
        if self._result is None:
            self._result = self.engine.run(self.timeline)
        return self._result

    def layer_table(self, frame: int) -> List[dict]:
        result = self.resolve()
        res = result.resolutions[frame]
        return [
            {"rank": e.rank, "part": e.part_id,
             "geometric_depth": round(e.depth, 3),
             "source": e.source, "detail": e.detail}
            for e in res.entries
        ]

    def trace_at(self, frame: int, part_id: str) -> dict:
        """Click a part: which geometry/sampling step decided this rank?"""
        result = self.resolve()
        res = result.resolutions[frame]
        entry = next(e for e in res.entries if e.part_id == part_id)
        return {
            "frame": frame, "part": part_id, "rank": entry.rank,
            "source": entry.source, "detail": entry.detail,
            "crossing": None if res.crossing is None else
            {"point": res.crossing.point, "t": round(res.crossing.t, 4),
             "u": round(res.crossing.u, 4)},
            "active_constraints": [
                {"front": c.front, "back": c.back, "reason": c.reason}
                for c in res.active_constraints],
        }

    # ------------------------------------------------------------------
    def export_handoff_frames(self, path: str,
                              frames: Optional[Sequence[int]] = None) -> dict:
        result = self.resolve()
        frames = list(frames) if frames is not None else self.timeline.frames
        payload = {
            "scene": type(self.timeline).__name__,
            "frames": [],
            "brim_coverage": {},
            "source_note": (
                "Each layer-table rank lists its source: 'geometry' = "
                "depth sample at the forearm crossing, 'constraint' = "
                "per-segment acyclic ordering constraint, 'static' = "
                "fixed background depth. Original pose values are kept in "
                "the audit block."),
        }
        for f in frames:
            pose = self.timeline.poses[f]
            res = result.resolutions[f]
            payload["frames"].append({
                "frame": f,
                "order_back_to_front": res.order,
                "layer_table": [
                    {"rank": e.rank, "part": e.part_id,
                     "source": e.source, "detail": e.detail}
                    for e in res.entries],
                "svg": self._svg_frame(pose, res),
            })
            payload["brim_coverage"][f] = self.engine.brim_coverage(pose)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        return {"path": path, "frames": len(payload["frames"])}

    def export_audit(self, path: str) -> None:
        result = self.resolve()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(result.audit, fh, indent=1)

    def export_svg(self, frame: int, path: str) -> None:
        result = self.resolve()
        pose = self.timeline.poses[frame]
        svg = self._svg_frame(pose, result.resolutions[frame])
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(svg)

    def _svg_frame(self, pose, res) -> str:
        parts = self.engine.draw_parts(pose, res)
        out = ['<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400" '
               'viewBox="0 0 400 400">',
               '<rect width="400" height="400" fill="#fbf7f0"/>']
        for part in parts:
            for poly in part.polygons:
                pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly.points)
                out.append(
                    f'<polygon data-part="{poly.part_id}" data-rank="{part.rank}" '
                    f'data-source="{part.source}" points="{pts}" '
                    f'fill="{poly.color}" stroke="#444" stroke-width="1"/>')
        out.append("</svg>")
        return "\n".join(out)
