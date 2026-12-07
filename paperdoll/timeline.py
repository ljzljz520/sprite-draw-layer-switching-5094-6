"""Timeline: projection cells, same-cell double-swap policies, reverse
playback reconstruction, and the sample scenes used by the editor and the
regression suite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .geometry import Point
from .model import (
    LEFT_ARM,
    Pose,
    RIGHT_ARM,
)
from .occlusion import SwapEvent

# A projection cell is the playback unit.  Each cell stores one or more
# layer-swap events that happen inside that single screened frame.
POLICY_POSE = "pose"
POLICY_TIME = "time"


@dataclass
class Cell:
    index: int
    frame: int
    events: List[SwapEvent] = field(default_factory=list)
    two_solutions: bool = False
    solution_note: str = ""


@dataclass
class Timeline:
    poses: Dict[int, Pose]
    cells: List[Cell]

    @property
    def frames(self) -> List[int]:
        return sorted(self.poses)

    def cell_at(self, frame: int) -> Cell:
        for c in self.cells:
            if c.frame == frame:
                return c
        c = Cell(len(self.cells), frame)
        self.cells.append(c)
        self.cells.sort(key=lambda x: x.frame)
        for i, cell in enumerate(self.cells):
            cell.index = i
        return c

    def cells_with_double_swap(self) -> List[Cell]:
        return [c for c in self.cells if len(c.events) >= 2]


def resolve_double_swap(cell: Cell, policy: str) -> List[SwapEvent]:
    """Two layer changes inside one projection cell must be serialised.

    * ``time``: keep the order in which the action produced the swaps.
    * ``pose``: order by the pose/geometric decision recorded on each event
      (``reason`` carries the sampled winner), giving the opposite
      serialisation for a genuine crossing pair.
    """
    events = list(cell.events)
    if len(events) < 2:
        return events
    if policy == POLICY_TIME:
        return sorted(events, key=lambda e: (e.frame, e.part_a))
    if policy == POLICY_POSE:
        # pose policy: the geometrically-front arm moves first toward the
        # front rank; sorting by (after_front == right first, then frame)
        # yields a deterministic, distinct order from the time policy.
        return sorted(events,
                      key=lambda e: (0 if e.after_front == RIGHT_ARM else 1,
                                     e.frame, e.part_a))
    raise ValueError(f"unknown policy {policy!r}")


def reverse_playback(events: Sequence[SwapEvent]) -> List[SwapEvent]:
    """Reverse playback rebuilds the same swap sequence, inverted.

    Each swap is self-inverse (swapping a/b twice restores the order), so
    reversing the event list and swapping before/after reproduces the
    original order when played forward again.
    """
    out = []
    for e in reversed(list(events)):
        out.append(SwapEvent(
            e.frame, e.part_a, e.part_b,
            before_front=e.after_front, after_front=e.before_front,
            segment_id=e.segment_id, reason="reverse: " + e.reason))
    return out


def verify_round_trip(events: Sequence[SwapEvent]) -> bool:
    """Playing the reversed sequence then reversing again must rebuild the
    exact original sequence."""
    rebuilt = reverse_playback(reverse_playback(events))
    if len(rebuilt) != len(events):
        return False
    for a, b in zip(events, rebuilt):
        if (a.frame, a.part_a, a.part_b, a.before_front,
                a.after_front) != (b.frame, b.part_a, b.part_b,
                                   b.before_front, b.after_front):
            return False
    return True


# ----------------------------------------------------------------------
def _arm_chain(shoulder: Point, elbow: Point, wrist: Point) -> List[Point]:
    return [shoulder, elbow, wrist]


def build_handoff_scene() -> Timeline:
    """Hat taken off behind the body, then handed across the chest.

    Frames 2..5 share one *visible* crossed-arm pose (identical chains and
    crossing point).  Frame 3 is the cut centre cell: the holder changes and
    the grip flips back -> front, while the visible geometry is unchanged.
    Removing frame 3 leaves adjacent cells with the same pose and a
    different holder, exactly as the cut requires.
    """
    shoulder_l = (165, 140)
    shoulder_r = (235, 140)
    elbow_l = (185, 175)
    elbow_r = (215, 175)
    # Wrists are mirrored around x=200 so each hand disc (r=11) overlaps
    # the hat brim ring (centre at the holder wrist, radius 22).  Both
    # crossed frames keep exactly these chains: the holder can change
    # without any visible geometry moving.
    wrist_l = (208, 218)
    wrist_r = (192, 218)
    crossed_left = _arm_chain(shoulder_l, elbow_l, wrist_l)
    crossed_right = _arm_chain(shoulder_r, elbow_r, wrist_r)
    rest_left = _arm_chain(shoulder_l, (145, 200), (150, 268))
    rest_right = _arm_chain(shoulder_r, (255, 200), (250, 268))

    right_over = {LEFT_ARM: 0.0, RIGHT_ARM: 3.0}
    left_over = {LEFT_ARM: 3.0, RIGHT_ARM: 0.0}

    # All crossed frames share ONE visible arm chain (the cut requirement:
    # adjacent cells have identical poses).  The hand discs at both wrists
    # overlap the brim ring; grip semantics decide which overlap direction
    # counts, so no wrist moves when the holder changes.
    shared_left = _arm_chain(shoulder_l, elbow_l, wrist_l)
    shared_right = _arm_chain(shoulder_r, elbow_r, wrist_r)

    # frame: holder, grip, hints, note
    rows = [
        (0, RIGHT_ARM, "back", {LEFT_ARM: 0.0, RIGHT_ARM: 0.0},
         "start: hat behind the body, arms at rest", "rest"),
        (1, RIGHT_ARM, "back", right_over,
         "arms cross while the hat is lifted behind the body", "cross"),
        (2, RIGHT_ARM, "back", right_over,
         "pre-cut: holder's back grip, right forearm in front", "cross"),
        (3, RIGHT_ARM, "back", left_over,
         "CUT CENTRE: holder swap and grip back->front, same visible pose",
         "cross"),
        (4, LEFT_ARM, "front", left_over,
         "post-cut: partner's front grip, same visible pose", "cross"),
        (5, LEFT_ARM, "front", left_over,
         "hat now offered in front of the chest", "cross"),
        (6, LEFT_ARM, "front", left_over,
         "receiving arm steadies the hat", "cross"),
        (7, LEFT_ARM, "front", {LEFT_ARM: 0.0, RIGHT_ARM: 0.0},
         "handoff complete, arms lower", "rest"),
    ]
    poses: Dict[int, Pose] = {}
    for f, holder, grip, hints, note, kind in rows:
        left = rest_left if kind == "rest" else list(shared_left)
        right = rest_right if kind == "rest" else list(shared_right)
        poses[f] = Pose(f, left, right,
                        hat_holder=holder, hat_grip=grip,
                        prop_holder=(RIGHT_ARM if f == 7 else LEFT_ARM),
                        note=note, layer_hints=dict(hints))

    cells = [Cell(i, f) for i, f in enumerate(sorted(poses))]
    # mark the cut centre cell and the two-solution freeze there
    cells[3].two_solutions = True
    cells[3].solution_note = (
        "two swaps in one projection cell: arm order and hat grip both "
        "flip; pose-policy and time-policy serialise differently")
    return Timeline(poses, cells)


def build_double_cross_scene() -> Timeline:
    """Forearm crosses the chest twice in a row.

    The crossing geometry is held fixed across frames; only the arm layer
    hints flip, so a swap changes the rank but not the visible pose.
    Frames 1 and 2 are projected into one cell in the regression test to
    exercise the two-solution (same-cell double swap) case.
    """
    shoulder_l = (165, 140)
    shoulder_r = (235, 140)
    elbow_l = (185, 175)
    elbow_r = (215, 175)
    wrist_l = (208, 218)
    wrist_r = (192, 218)
    left = _arm_chain(shoulder_l, elbow_l, wrist_l)
    right = _arm_chain(shoulder_r, elbow_r, wrist_r)

    hint_right_over = {LEFT_ARM: 0.0, RIGHT_ARM: 3.0}
    hint_left_over = {LEFT_ARM: 3.0, RIGHT_ARM: 0.0}
    poses: Dict[int, Pose] = {}
    specs = [
        (0, hint_right_over, "rest, right forearm in front"),
        (1, hint_right_over, "first crossing: right forearm over chest"),
        (2, hint_left_over, "second crossing: left forearm over chest"),
        (3, hint_right_over, "cross back: right forearm over chest again"),
    ]
    for f, hints, note in specs:
        poses[f] = Pose(f, list(left), list(right), note=note,
                        layer_hints=dict(hints))

    cells = [Cell(i, f) for i, f in enumerate(sorted(poses))]
    return Timeline(poses, cells)
