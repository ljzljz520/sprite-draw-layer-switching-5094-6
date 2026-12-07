"""Frame resolution engine and render/export support.

Combines geometric crossing detection, per-segment acyclic constraints,
the layer table with provenance, middle-frame reconstruction, two-solution
freeze frames, brim coverage tests and swap/no-flashback checks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import Point, Polygon
from .model import (
    DrawnPart,
    Figure,
    HAT_BRIM,
    HAT_CROWN,
    HAT_BACK_DEPTH,
    HAT_FRONT_DEPTH,
    HEAD,
    LEFT_ARM,
    PROP,
    RIGHT_ARM,
    TORSO,
)
from .occlusion import (
    Constraint,
    ConstraintGraph,
    Crossing,
    FrameResolution,
    LayerEntry,
    SwapEvent,
    build_layer_table,
    count_swaps_in_scrub,
    detect_forearm_crossing,
    extract_swaps,
    geometric_winner,
)
from .timeline import (
    POLICY_POSE,
    POLICY_TIME,
    Timeline,
    resolve_double_swap,
    reverse_playback,
    verify_round_trip,
)

ARM_PARTS = [LEFT_ARM, RIGHT_ARM]
BASE_PARTS = [TORSO, HEAD]
ORDERABLE = [TORSO, LEFT_ARM, RIGHT_ARM, HAT_BRIM, HAT_CROWN, PROP]


@dataclass
class SceneResult:
    resolutions: Dict[int, FrameResolution]
    swaps: List[SwapEvent]
    cells: List[dict]
    audit: dict


class SceneEngine:
    def __init__(self, figure: Optional[Figure] = None) -> None:
        self.figure = figure or Figure()
        self.graph = ConstraintGraph()

    # ------------------------------------------------------------------
    def add_segment_constraint(self, front: str, back: str,
                               start: int, end: int, reason: str) -> None:
        self.graph.add(Constraint(front, back, start, end, reason))

    def crossing_for(self, pose) -> Optional[Crossing]:
        return detect_forearm_crossing(pose.left_chain, pose.right_chain)

    def geometric_depths(self, pose, crossing: Optional[Crossing]
                         ) -> Tuple[Dict[str, float], Optional[str]]:
        depths = {TORSO: 10.0, HEAD: 9.0}
        detail = None
        if crossing is not None:
            winner, detail = geometric_winner(pose, crossing)
            loser = LEFT_ARM if winner == RIGHT_ARM else RIGHT_ARM
            depths[winner] = 30.0
            depths[loser] = 20.0
        else:
            # small geometric bias (left slightly forward) used only as
            # the Kahn tie-breaker; an explicit constraint edge overrides
            # it and reverses the relative order when required
            depths[LEFT_ARM] = 20.5
            depths[RIGHT_ARM] = 20.0
        depths[HAT_BRIM] = (HAT_FRONT_DEPTH if pose.hat_grip == "front"
                            else HAT_BACK_DEPTH)
        depths[HAT_CROWN] = depths[HAT_BRIM] + 0.5
        depths[PROP] = 42.0
        return depths, detail

    def resolve_frame(self, frame: int, pose,
                      extra_constraints: Sequence[Constraint] = ()
                      ) -> FrameResolution:
        crossing = self.crossing_for(pose)
        depths, cross_detail = self.geometric_depths(pose, crossing)
        active = self.graph.for_frame(frame) + list(extra_constraints)
        # Kahn topo sort honours every acyclic constraint; unconstrained
        # parts keep their geometric depth order through the tie-breaker.
        merged = self.graph.legal_order(
            frame, ORDERABLE,
            tie_break={p: depths.get(p, 0.0) for p in ORDERABLE})
        entries = build_layer_table(frame, ORDERABLE, merged, active,
                                    depths, cross_detail)
        trace = {e.part_id: f"rank {e.rank} via {e.source}: {e.detail}"
                 for e in entries}
        return FrameResolution(frame, merged, entries, active,
                               crossing, trace)

    # ------------------------------------------------------------------
    def run(self, timeline: Timeline,
            segment_map: Optional[Dict[Tuple[int, int], List[Constraint]]]
            = None) -> SceneResult:
        segment_map = segment_map or {}
        resolutions: Dict[int, FrameResolution] = {}
        extra: List[Constraint] = []
        for (start, end), cons in segment_map.items():
            for c in cons:
                if c.start != start or c.end != end:
                    extra.append(Constraint(c.front, c.back, start, end,
                                            c.reason))
                else:
                    self.graph.add(c)
        for f in timeline.frames:
            resolutions[f] = self.resolve_frame(timeline.poses[f].frame,
                                                timeline.poses[f])
        orders = {f: r.order for f, r in resolutions.items()}
        crossing_frames = {
            f for f, r in resolutions.items() if r.crossing is not None}
        swaps = extract_swaps(orders, "forearm_cross",
                              crossing_frames=crossing_frames)
        self._attach_cells(timeline, swaps)
        audit = self.audit_originals(timeline, resolutions)
        return SceneResult(resolutions, swaps,
                           [c.__dict__.copy() for c in timeline.cells],
                           audit)

    def _attach_cells(self, timeline: Timeline,
                      swaps: Sequence[SwapEvent]) -> None:
        for cell in timeline.cells:
            cell.events = [s for s in swaps if s.frame == cell.frame]

    # ------------------------------------------------------------------
    def reconstruct_middle_frame(self, before, after) -> dict:
        """Reconstruct the occluded cut-centre frame from the front/back
        grip points of its neighbours."""
        grip_b = before.hat_grip
        grip_a = after.hat_grip
        holder_b = before.hat_holder
        holder_a = after.hat_holder
        same_pose = (before.left_chain == after.left_chain
                     and before.right_chain == after.right_chain)
        return {
            "visible_pose_identical": same_pose,
            "holder_changed": holder_b != holder_a,
            "grip_before": grip_b,
            "grip_after": grip_a,
            "reconstructed_grip": "back->front",
            "reconstructed_holder": f"{holder_b}->{holder_a}",
            "rule": ("middle frame keeps back-grip depth until the cut, "
                     "then adopts front-grip depth; visible geometry is "
                     "shared so only the layer rank changes"),
        }

    def freeze_frame_solutions(self, pose) -> List[List[str]]:
        """When two swaps coexist in one cell the relative order of the two
        arms is undecided: both rankings are legal acyclic orderings."""
        crossing = self.crossing_for(pose)
        if crossing is None:
            return []
        winner, _ = geometric_winner(pose, crossing)
        loser = LEFT_ARM if winner == RIGHT_ARM else RIGHT_ARM
        fixed = [p for p in ORDERABLE if p not in ARM_PARTS]
        fixed = sorted(fixed, key=lambda p: p)
        sol_a = fixed + [loser, winner]
        sol_b = fixed + [winner, loser]
        return [sol_a, sol_b]

    def double_swap_in_cell(self, cell_events: Sequence[SwapEvent],
                            policy: str) -> List[SwapEvent]:
        return resolve_double_swap(_cell_stub(cell_events), policy)

    # ------------------------------------------------------------------
    def brim_coverage(self, pose) -> dict:
        """Which hand really covers the hat brim in the exported frame?

        The test combines geometry (does the hand polygon overlap a brim
        sample?) with grip semantics, since the same overlap means opposite
        occlusion for the two grips:

        * front grip - the receiving hand closes onto the brim from the
          chest side and truly covers it (hand over brim);
        * back grip  - the holder's hand reaches behind the body and the
          brim occludes that hand (brim over hand), so no hand can cover
          the brim at the overlap.
        """
        frame = pose.frame
        resolution = self.resolve_frame(frame, pose)
        rank_of = {e.part_id: e.rank for e in resolution.entries}
        brim_pts = self.figure.brim_sample_points(pose)
        hand_polys = {
            LEFT_ARM: self.figure.arm_polygons(
                LEFT_ARM, pose.left_chain, 0.0, "#c98"),
            RIGHT_ARM: self.figure.arm_polygons(
                RIGHT_ARM, pose.right_chain, 0.0, "#89c"),
        }
        over_counts = {LEFT_ARM: 0, RIGHT_ARM: 0}
        under_counts = {LEFT_ARM: 0, RIGHT_ARM: 0}
        per_sample = []
        for i, pt in enumerate(brim_pts):
            hand_over = brim_over = None
            # only the current holder's grip decides brim coverage; the
            # other arm's incidental overlap is not a handoff grip
            holder_polys = hand_polys[pose.hat_holder]
            if not any(p.contains(pt) for p in holder_polys):
                per_sample.append({"index": i, "point": pt,
                                   "hand_over_brim": None,
                                   "brim_over_hand": None})
                continue
            arm = pose.hat_holder
            if pose.hat_grip == "front":
                hand_over = arm
                over_counts[arm] += 1
            else:
                brim_over = arm
                under_counts[arm] += 1
            per_sample.append({"index": i, "point": pt,
                               "hand_over_brim": hand_over,
                               "brim_over_hand": brim_over})
        winner = max(over_counts, key=lambda k: over_counts[k])
        can_cover = {
            arm: rank_of.get(arm, -1) > rank_of[HAT_BRIM]
            for arm in ARM_PARTS
        }
        return {
            "grip": pose.hat_grip,
            "holder": pose.hat_holder,
            "brim_rank": rank_of[HAT_BRIM],
            "hand_ranks": {a: rank_of.get(a) for a in ARM_PARTS},
            "hand_above_brim": can_cover,
            "samples": per_sample,
            "hand_over_brim_counts": over_counts,
            "brim_over_hand_counts": under_counts,
            "covering_hand": winner if over_counts[winner] else None,
        }

    # ------------------------------------------------------------------
    def no_flashback(self, orders: Dict[int, List[str]],
                     crossing_frames: Optional[set] = None) -> dict:
        """Across consecutive cells the front arm may never revert to the
        previous ranking without an intervening swap (no flicker)."""
        frames = sorted(orders)
        swaps = extract_swaps(orders, "check",
                              crossing_frames=crossing_frames)
        swap_frames = {s.frame for s in swaps}
        flashes = []
        for f0, f1 in zip(frames, frames[1:]):
            if crossing_frames is not None and not (
                    f0 in crossing_frames and f1 in crossing_frames):
                continue
            if f1 not in swap_frames:
                rel0 = (orders[f0].index(LEFT_ARM)
                        < orders[f0].index(RIGHT_ARM))
                rel1 = (orders[f1].index(LEFT_ARM)
                        < orders[f1].index(RIGHT_ARM))
                if rel0 != rel1:
                    flashes.append((f0, f1))
        return {"ok": not flashes, "flash_frames": flashes,
                "swap_frames": sorted(swap_frames)}

    def scrub_count(self, timeline: Timeline,
                    resolutions: Optional[Dict[int, FrameResolution]] = None
                    ) -> int:
        """Count relative-order flips across the timeline.

        ``resolutions`` are the editor's already-computed frames; passing
        them keeps segment constraints and posed layer hints in effect.
        """
        if resolutions is not None:
            orders = {f: r.order for f, r in resolutions.items()}
            crossing_frames = {
                f for f, r in resolutions.items()
                if r.crossing is not None}
        else:
            orders = {f: self.resolve_frame(f, p).order
                      for f, p in timeline.poses.items()}
            crossing_frames = {
                f for f, p in timeline.poses.items()
                if self.crossing_for(p) is not None}
        return count_swaps_in_scrub(orders,
                                    crossing_frames=crossing_frames)

    # ------------------------------------------------------------------
    def draw_parts(self, pose, resolution: FrameResolution
                   ) -> List[DrawnPart]:
        out: List[DrawnPart] = []
        colors = {LEFT_ARM: "#c98", RIGHT_ARM: "#89c"}
        for entry in resolution.entries:
            pid = entry.part_id
            if pid in ARM_PARTS:
                chain = pose.chain(pid)
                polys = self.figure.arm_polygons(pid, chain, 0.0,
                                                 colors[pid])
            elif pid == TORSO:
                polys = [self.figure.torso]
            elif pid == HEAD:
                polys = [self.figure.head]
            elif pid in (HAT_BRIM, HAT_CROWN):
                polys = [p for p in self.figure.hat_polygons(pose)
                         if p.part_id == pid]
            elif pid == PROP:
                polys = [self.figure.prop_polygon(pose)]
            else:
                continue
            out.append(DrawnPart(pid, polys, entry.rank,
                                 entry.source, entry.detail))
        return out

    # ------------------------------------------------------------------
    def audit_originals(self, timeline: Timeline,
                        resolutions: Dict[int, FrameResolution]) -> dict:
        """Snapshot the exact original values used by this edit so the
        editor can trace every effect back to its inputs."""
        poses = {}
        for f, pose in timeline.poses.items():
            poses[f] = {
                "frame": pose.frame,
                "left_chain": pose.left_chain,
                "right_chain": pose.right_chain,
                "hat_holder": pose.hat_holder,
                "hat_grip": pose.hat_grip,
                "prop_holder": pose.prop_holder,
                "note": pose.note,
            }
        return {
            "poses": poses,
            "constraints": [c.__dict__ for c in self.graph.constraints],
            "frames": {
                f: {"order": r.order,
                    "trace": r.trace,
                    "crossing": (None if r.crossing is None else
                                 {"point": r.crossing.point,
                                  "t": r.crossing.t,
                                  "u": r.crossing.u})}
                for f, r in resolutions.items()
            },
        }


def _cell_stub(events: Sequence[SwapEvent]):
    from .timeline import Cell
    cell = Cell(0, events[0].frame if events else 0)
    cell.events = list(events)
    return cell
