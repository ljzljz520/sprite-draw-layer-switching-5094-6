"""Occlusion ordering: geometric crossing detection, acyclic constraints,
per-frame layer tables with provenance, and swap-event extraction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import Point, segments_intersect
from .model import (
    ARM_BASE_DEPTH,
    ARM_DEPTH_PER_SEG,
    LAYER_STEP,
    LEFT_ARM,
    RIGHT_ARM,
)

FOREARM_SEG = 1  # elbow -> wrist is segment 1


@dataclass
class Crossing:
    point: Point
    t: float                       # position along left forearm
    u: float                       # position along right forearm


@dataclass(frozen=True)
class Constraint:
    front: str                     # part that must be drawn later (on top)
    back: str
    start: int
    end: int                       # inclusive frame range of this action segment
    reason: str

    def covers(self, frame: int) -> bool:
        return self.start <= frame <= self.end


@dataclass
class SwapEvent:
    frame: int
    part_a: str
    part_b: str
    before_front: str              # which of a/b was in front before
    after_front: str
    segment_id: str
    reason: str


@dataclass
class LayerEntry:
    rank: int
    part_id: str
    depth: float
    source: str                    # "geometry" | "constraint" | "static"
    detail: str


@dataclass
class FrameResolution:
    frame: int
    order: List[str]               # back -> front
    entries: List[LayerEntry]
    active_constraints: List[Constraint]
    crossing: Optional[Crossing]
    trace: Dict[str, str]          # part id -> human readable provenance


class CycleError(ValueError):
    pass


# ----------------------------------------------------------------------
def detect_forearm_crossing(
    left_chain: Sequence[Point], right_chain: Sequence[Point]
) -> Optional[Crossing]:
    """Geometry step: do the two forearm segments intersect on screen?"""
    l_a, l_b = left_chain[FOREARM_SEG], left_chain[FOREARM_SEG + 1]
    r_a, r_b = right_chain[FOREARM_SEG], right_chain[FOREARM_SEG + 1]
    hit = segments_intersect(l_a, l_b, r_a, r_b)
    if hit is None:
        return None
    l_len = max(
        ((l_b[0] - l_a[0]) ** 2 + (l_b[1] - l_a[1]) ** 2) ** 0.5, 1e-12)
    r_len = max(
        ((r_b[0] - r_a[0]) ** 2 + (r_b[1] - r_a[1]) ** 2) ** 0.5, 1e-12)
    t = ((hit[0] - l_a[0]) ** 2 + (hit[1] - l_a[1]) ** 2) ** 0.5 / l_len
    u = ((hit[0] - r_a[0]) ** 2 + (hit[1] - r_a[1]) ** 2) ** 0.5 / r_len
    return Crossing(hit, t, u)


def geometric_winner(pose, crossing: Crossing) -> Tuple[str, str]:
    """Sampling step: which arm's depth sample wins at the crossing.

    Depth is sampled along each forearm at the crossing parameter; the arm
    with the larger depth is geometrically in front.  Layer hints stored on
    the pose bias this sample and are what a swap flips.
    """
    hints = getattr(pose, "layer_hints", {LEFT_ARM: 0.0, RIGHT_ARM: 0.0})

    def depth_at(arm_id: str, chain_param: float) -> float:
        hint = hints.get(arm_id, 0.0)
        return (ARM_BASE_DEPTH + hint
                + ARM_DEPTH_PER_SEG * (FOREARM_SEG + chain_param))

    d_left = depth_at(LEFT_ARM, crossing.t)
    d_right = depth_at(RIGHT_ARM, crossing.u)
    winner = LEFT_ARM if d_left >= d_right else RIGHT_ARM
    detail = (f"depth sample at crossing: left={d_left:.2f} "
              f"(t={crossing.t:.2f}), right={d_right:.2f} "
              f"(u={crossing.u:.2f})")
    return winner, detail


# ----------------------------------------------------------------------
class ConstraintGraph:
    """Acyclic per-segment ordering constraints (edge back -> front)."""

    def __init__(self) -> None:
        self.constraints: List[Constraint] = []

    def add(self, c: Constraint) -> None:
        self.constraints.append(c)

    def for_frame(self, frame: int) -> List[Constraint]:
        return [c for c in self.constraints if c.covers(frame)]

    def check_acyclic(self, frame: int, parts: Sequence[str]) -> None:
        """No-cycle rule: raise CycleError with the offending cycle."""
        edges = {(c.back, c.front) for c in self.for_frame(frame)}
        adj: Dict[str, List[str]] = {p: [] for p in parts}
        for a, b in edges:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, [])
        color: Dict[str, int] = {p: 0 for p in adj}
        stack: List[str] = []

        def visit(node: str) -> None:
            color[node] = 1
            stack.append(node)
            for nxt in adj[node]:
                if color[nxt] == 1:
                    cycle = stack[stack.index(nxt):] + [nxt]
                    raise CycleError("cyclic occlusion order: "
                                     + " > ".join(cycle))
                if color[nxt] == 0:
                    visit(nxt)
            stack.pop()
            color[node] = 2

        for p in list(adj):
            if color[p] == 0:
                visit(p)

    def legal_order(self, frame: int, parts: Sequence[str],
                    tie_break: Optional[Dict[str, float]] = None
                    ) -> List[str]:
        """Kahn topo sort.  Ties resolve by ``tie_break`` depth then id,
        so the same constraints always yield the same legal order."""
        self.check_acyclic(frame, parts)
        edges = {(c.back, c.front) for c in self.for_frame(frame)}
        indeg = {p: 0 for p in parts}
        adj: Dict[str, List[str]] = {p: [] for p in parts}
        for a, b in edges:
            if a not in indeg or b not in indeg:
                continue
            adj[a].append(b)
            indeg[b] += 1
        tie_break = tie_break or {}
        ready = [p for p in parts if indeg[p] == 0]
        order: List[str] = []
        while ready:
            ready.sort(key=lambda p: (tie_break.get(p, 0.0), p))
            node = ready.pop(0)
            order.append(node)
            for nxt in adj[node]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
        return order  # back -> front


# ----------------------------------------------------------------------
def build_layer_table(
    frame: int,
    parts: Sequence[str],
    order: Sequence[str],
    constraints: Sequence[Constraint],
    geometric_depths: Dict[str, float],
    crossing_detail: Optional[str],
) -> List[LayerEntry]:
    """Associate every rank in the table with the source that decided it."""
    constrained = set()
    reasons: Dict[str, str] = {}
    for c in constraints:
        constrained.update((c.front, c.back))
        reasons[c.front] = f"constraint {c.back} < {c.front} ({c.reason})"
        reasons.setdefault(c.back,
                           f"constraint {c.back} < {c.front} ({c.reason})")
    entries: List[LayerEntry] = []
    for rank, part in enumerate(order):
        if part in constrained:
            source = "constraint"
            detail = reasons.get(part, "segment constraint")
        elif part in geometric_depths and crossing_detail:
            source = "geometry"
            detail = crossing_detail
        elif part in geometric_depths:
            source = "geometry"
            detail = f"static depth {geometric_depths[part]:.2f}"
        else:
            source = "static"
            detail = "fixed background order"
        entries.append(LayerEntry(rank, part,
                                  geometric_depths.get(part, 0.0),
                                  source, detail))
    return entries


def extract_swaps(
    orders: Dict[int, List[str]], segment_id: str,
    pair: Tuple[str, str] = (LEFT_ARM, RIGHT_ARM),
    crossing_frames: Optional[set] = None,
) -> List[SwapEvent]:
    """A swap is a frame where the relative order of the two arms flips.

    Frames without a forearm crossing (e.g. arms resting at the sides) are
    not occlusion swaps and are ignored.
    """
    events: List[SwapEvent] = []
    frames = sorted(orders)
    a, b = pair
    for f0, f1 in zip(frames, frames[1:]):
        if crossing_frames is not None and not (
                f0 in crossing_frames and f1 in crossing_frames):
            continue
        o0, o1 = orders[f0], orders[f1]
        if a not in o0 or b not in o0 or a not in o1 or b not in o1:
            continue
        before = a if o0.index(a) > o0.index(b) else b
        after = a if o1.index(a) > o1.index(b) else b
        if before != after:
            events.append(SwapEvent(
                f1, a, b, before, after, segment_id,
                f"order flip between frame {f0} and {f1}"))
    return events


def count_swaps_in_scrub(orders: Dict[int, List[str]],
                         pair: Tuple[str, str] = (LEFT_ARM, RIGHT_ARM),
                         crossing_frames: Optional[set] = None
                         ) -> int:
    """Scrubbing one cell back and forth: every relative-order flip counts,
    including the flip back on reverse playback."""
    return len(extract_swaps(orders, "scrub", pair, crossing_frames))
