"""Book binding and page-side show-through (透印) for the layer-swap editor.

A bound album is a sequence of *leaves*.  Every leaf can show through a faint
ghost of the leaf that lies against it after binding; the show-through source
therefore depends on the binding direction, and a double-sided leaf turn makes
a hand on the facing leaf look as if it covered the previous page even though
the on-screen, flat pose cannot reveal the wrong leaf order.

The module models three things the cutout editor needs:

* the leaf sequence, the jacket (front/back cover) registration marks and the
  per-frame handprint ghosts, with the binding-direction-aware show-through
  source for each leaf;
* the mislayering rule (a ghost is never ranked above solid geometry), the
  physical folded-leaf mockup check, and baking (only registration marks may be
  baked; handprint skeletons stay ghosts so reversing the binding can never
  print a隔页 hand as solid);
* the frame-by-frame skeleton pose match the paper-doll animator uses to
  reconstruct the pose behind a 页侧透印, the binding-revealed gesture that
  decides the operator's double-swap choice, the one-shot re-check gate and the
  scheduling gate that prioritises 页侧透印 only once 前后封套印 is in place.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .model import LEFT_ARM, RIGHT_ARM, Pose
from .occlusion import SwapEvent

# Binding directions.  LEFT = bound on the left edge (recto leaves turn right
# to left); RIGHT = bound on the right edge.  Flipping direction changes which
# neighbour shows through onto each leaf.
BIND_LEFT = "left"
BIND_RIGHT = "right"

# Show-through policies: the two sides of the cover dispute.
# SUPPRESS_COVER_TYPE: keep the cover type from ghosting through onto the inner
#   page (压住封面透到里页的字).
# KEEP_INNER_BRUSH: preserve the faint original brushwork of the inner cover
#   (保住内封淡印的原笔).
POLICY_SUPPRESS_COVER_TYPE = "suppress_cover_type"
POLICY_KEEP_INNER_BRUSH = "keep_inner_brush"

# Ghost mark kinds.  Registration marks may be baked into the cover; the
# handprint skeleton may never be baked.
HANDPRINT = "handprint"
COVER_TYPE = "cover_type"
INNER_BRUSH = "inner_brush"
FOLD_LINE = "fold_line"
REGISTRATION_KINDS = (COVER_TYPE, INNER_BRUSH, FOLD_LINE)

# Leaf roles in the bound sequence.
FRONT_COVER = "front_cover"
FRONT_INSIDE = "front_inside"
INTERIOR = "interior"
BACK_INSIDE = "back_inside"
BACK_COVER = "back_cover"

# Deadline handling for the 页侧透印 ticket.
SHORTENED_DEADLINE = "shortened"
DEFERRED = "deferred_to_next_item"


class RecheckExhausted(RuntimeError):
    """The 页侧透印 ticket allows a single supplementary verification only."""


class GhostError(ValueError):
    pass


@dataclass
class GhostMark:
    """One faint show-through mark on a leaf.

    ``rank`` is the draw rank inside the show-through band, which is always
    below the first solid layer (see ``mislayering_violations``).  A baked
    registration mark becomes solid cover ink; a handprint is never baked.
    """

    mark_id: str
    leaf_index: int
    source_leaf: int
    source_frame: Optional[int]
    kind: str
    part_id: Optional[str]
    points: List[Tuple[float, float]]
    rank: float
    baked: bool = False
    note: str = ""

    @property
    def is_handprint(self) -> bool:
        return self.kind == HANDPRINT

    @property
    def solid(self) -> bool:
        return self.baked and self.kind in REGISTRATION_KINDS


@dataclass
class Leaf:
    index: int
    role: str
    frame: Optional[int]                  # interior leaves map to a timeline frame
    show_through_source: Optional[int] = None
    folded_order: int = 0                 # physical stacking order in the mockup


@dataclass
class Mislayering:
    leaf_index: int
    mark_id: str
    ghost_rank: float
    solid_rank: float
    detail: str


@dataclass
class FoldCheck:
    ok: bool
    expected_order: List[int]
    actual_order: List[int]
    mislayerings: List[Mislayering]
    detail: str


# ----------------------------------------------------------------------
def _disc(cx: float, cy: float, r: float, n: int = 12) -> List[Tuple[float, float]]:
    return [(cx + r * math.cos(2 * math.pi * i / n),
             cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _mirrored(points: Sequence[Tuple[float, float]]
              ) -> List[Tuple[float, float]]:
    """Show-through is seen from the back of the leaf, mirror it on x=200."""
    return [(400.0 - x, y) for x, y in points]


def handprint_geometry(pose: Pose, arm_id: str
                       ) -> List[Tuple[float, float]]:
    """The skeleton pose a handprint ghost exposes: wrist disc + forearm line,
    flattened to a polygon-ish point list for the canvas overlay."""
    chain = pose.chain(arm_id)
    elbow, wrist = chain[1], chain[2]
    return _mirrored(_disc(wrist[0], wrist[1], 11) + [elbow, wrist])


class BookBinding:
    """The bound album: leaves, jacket registration marks and show-through."""

    def __init__(self, timeline, direction: str = BIND_LEFT,
                 policy: str = POLICY_KEEP_INNER_BRUSH) -> None:
        self.timeline = timeline
        self.direction = direction
        self.policy = policy
        self.leaves: List[Leaf] = []
        self.marks: List[GhostMark] = []
        self.baked_ids: set = set()
        self._rebuild()

    # ------------------------------------------------------------------
    def _rebuild(self) -> None:
        frames = self.timeline.frames
        roles = [FRONT_COVER, FRONT_INSIDE]
        roles += [INTERIOR] * len(frames)
        roles += [BACK_INSIDE, BACK_COVER]
        self.leaves = [Leaf(i, role,
                            frames[i - 2] if role == INTERIOR else None)
                       for i, role in enumerate(roles)]
        self.marks = []
        self.baked_ids = set()
        self._assign_show_through_sources()
        self._build_marks()

    def _assign_show_through_sources(self) -> None:
        """A leaf shows through the leaf pressed against its back.

        Under left binding the inner face looks toward the next leaf; under
        right binding it looks toward the previous one.  Reversing direction
        therefore flips every leaf's show-through source.
        """
        n = len(self.leaves)
        for leaf in self.leaves:
            neighbour = (leaf.index + 1 if self.direction == BIND_LEFT
                         else leaf.index - 1)
            leaf.show_through_source = (
                neighbour if 0 <= neighbour < n else None)

    def leaf_for_frame(self, frame: int) -> Leaf:
        return next(lf for lf in self.leaves if lf.frame == frame)

    # ------------------------------------------------------------------
    def _add(self, mark: GhostMark) -> None:
        if mark.kind == COVER_TYPE and \
                self.policy == POLICY_SUPPRESS_COVER_TYPE:
            # Side A wins: cover type must not ghost onto the inner page.
            return
        if mark.kind == INNER_BRUSH and \
                self.policy == POLICY_SUPPRESS_COVER_TYPE:
            # Suppressing the cover type never removes the inner brushwork.
            pass
        self.marks.append(mark)

    def _build_marks(self) -> None:
        self.marks = []
        ghost_rank = -100.0
        for leaf in self.leaves:
            src = leaf.show_through_source
            if src is None:
                continue
            source = self.leaves[src]
            # Jacket registration marks (cover type, inner brush, fold line).
            if source.role in (FRONT_COVER, BACK_COVER):
                self._add(GhostMark(
                    f"type_l{leaf.index}", leaf.index, src, None,
                    COVER_TYPE, None, _mirrored(self._cover_type_geom(src)),
                    ghost_rank, note="封面套字透影"))
                ghost_rank -= 1.0
            if source.role in (FRONT_INSIDE, BACK_INSIDE):
                self._add(GhostMark(
                    f"brush_l{leaf.index}", leaf.index, src, None,
                    INNER_BRUSH, None,
                    _mirrored(self._inner_brush_geom(src)),
                    ghost_rank, note="内封淡印原笔"))
                ghost_rank -= 1.0
            self._add(GhostMark(
                f"fold_l{leaf.index}", leaf.index, src, None,
                FOLD_LINE, None,
                _mirrored([(200, 20), (200, 380)]),
                ghost_rank, note="折页线透影"))
            ghost_rank -= 1.0
            # Per-frame handprint ghosts.  An interior leaf borrows the
            # skeleton of the adjacent interior leaf (the隔页 hand); the
            # first/last interior leaf falls back to its own frame so the
            # double-sided turn still exposes a handprint on every leaf.
            if source.role == INTERIOR and source.frame is not None:
                hand_frame = source.frame
            elif leaf.role == INTERIOR and leaf.frame is not None:
                hand_frame = leaf.frame
            else:
                hand_frame = None
            if hand_frame is not None:
                pose = self.timeline.poses[hand_frame]
                for arm_id in (LEFT_ARM, RIGHT_ARM):
                    self._add(GhostMark(
                        f"hand_l{leaf.index}_{arm_id}", leaf.index, src,
                        hand_frame, HANDPRINT, arm_id,
                        handprint_geometry(pose, arm_id), ghost_rank,
                        note="隔页手印（骨架姿态）"))
                    ghost_rank -= 1.0

    @staticmethod
    def _cover_type_geom(leaf: Leaf) -> List[Tuple[float, float]]:
        # A title block sitting on the outer cover.
        return [(120, 60), (280, 60), (280, 96), (120, 96)]

    @staticmethod
    def _inner_brush_geom(leaf: Leaf) -> List[Tuple[float, float]]:
        # Faint brush stroke on the inside cover, kept in its original hand.
        return [(110, 300), (160, 280), (210, 300), (260, 285)]

    # ------------------------------------------------------------------
    def marks_for_leaf(self, leaf_index: int) -> List[GhostMark]:
        return [m for m in self.marks if m.leaf_index == leaf_index]

    def marks_for_frame(self, frame: int) -> List[GhostMark]:
        return self.marks_for_leaf(self.leaf_for_frame(frame).index)

    def handprints_for_frame(self, frame: int) -> List[GhostMark]:
        return [m for m in self.marks_for_frame(frame) if m.is_handprint]

    # ------------------------------------------------------------------
    def set_direction(self, direction: str) -> None:
        """Reverse the binding.  Baked registration is invalidated and every
        ghost is recomputed, so a隔页 handprint can never stay printed solid."""
        if direction not in (BIND_LEFT, BIND_RIGHT):
            raise GhostError(f"unknown binding direction {direction!r}")
        if direction == self.direction:
            return
        self.direction = direction
        self._rebuild()

    def set_policy(self, policy: str) -> None:
        if policy not in (POLICY_SUPPRESS_COVER_TYPE,
                          POLICY_KEEP_INNER_BRUSH):
            raise GhostError(f"unknown show-through policy {policy!r}")
        self.policy = policy
        self.baked_ids = set()
        self._build_marks()

    # ------------------------------------------------------------------
    def bake_cover_ghosts(self) -> List[str]:
        """Bake show-through into the cover to lock registration.

        Only registration marks may be baked; handprint skeletons are always
        rejected so a later binding reversal cannot solidify a隔页 hand.
        """
        baked = []
        for mark in self.marks:
            if mark.is_handprint:
                continue
            if mark.kind in REGISTRATION_KINDS and not mark.baked:
                mark.baked = True
                self.baked_ids.add(mark.mark_id)
                baked.append(mark.mark_id)
        return baked

    def solid_mark_ids(self) -> List[str]:
        return [m.mark_id for m in self.marks if m.solid]

    def handprints_remain_ghosts(self) -> bool:
        return all(not m.baked for m in self.marks if m.is_handprint)


# ----------------------------------------------------------------------
def mislayering_violations(binding: BookBinding,
                           first_solid_rank: int = 0) -> List[Mislayering]:
    """A show-through ghost must sit below every solid layer.

    The flat on-screen pose cannot expose the error; this rank check is the
    post-binding guard against a ghost hand being drawn over the previous page.
    """
    out: List[Mislayering] = []
    for mark in binding.marks:
        if mark.rank >= first_solid_rank:
            out.append(Mislayering(
                mark.leaf_index, mark.mark_id, mark.rank,
                first_solid_rank,
                f"{mark.kind} ghost rank {mark.rank} reaches the solid band "
                f"(first solid rank {first_solid_rank})"))
    return out


def verify_folded_mockup(binding: BookBinding,
                         expected_leaf_order: Sequence[int],
                         first_solid_rank: int = 0) -> FoldCheck:
    """Check the simulated binding against the physical folded-leaf sample.

    Two things must agree with the paper mockup: the physical leaf stacking
    order and the show-through placement (no ghost above solid geometry).
    """
    actual = [lf.index for lf in sorted(binding.leaves,
                                        key=lambda lf: lf.folded_order)]
    order_ok = actual == list(expected_leaf_order)
    mis = mislayering_violations(binding, first_solid_rank)
    ok = order_ok and not mis
    if order_ok and not mis:
        detail = "折页顺序与透影位置均与实体折页样图一致"
    elif not order_ok:
        detail = ("折页顺序与实体样图不符: 期望 "
                  f"{list(expected_leaf_order)} 实测 {actual}")
    else:
        detail = f"折页顺序正确，但存在 {len(mis)} 处透页错层"
    return FoldCheck(ok, list(expected_leaf_order), actual, mis, detail)


# ----------------------------------------------------------------------
@dataclass
class JointMatch:
    arm_id: str
    joint: str
    reference: Tuple[float, float]
    current: Tuple[float, float]
    delta: Tuple[float, float]
    distance: float


@dataclass
class PoseMatch:
    reference_frame: int
    current_frame: int
    joints: List[JointMatch]
    max_distance: float
    matched: bool

    def reference_skeleton(self) -> Dict[str, List[Tuple[float, float]]]:
        """The reference skeleton pose to restore in the GUI."""
        out: Dict[str, List[Tuple[float, float]]] = {}
        for jm in self.joints:
            out.setdefault(jm.arm_id, [None, None, None])
            idx = _JOINT_NAMES.index(jm.joint)
            out[jm.arm_id][idx] = jm.reference
        return out


_JOINT_NAMES = ("shoulder", "elbow", "wrist")


def match_skeleton_pose(reference: Pose, current: Pose,
                        tolerance: float = 2.0) -> PoseMatch:
    """Frame-by-frame comparison against the same exposed paper scene.

    Returns the per-joint deltas the animator needs to restore the skeleton
    pose behind the 页侧透印; ``matched`` is true when every joint is within
    ``tolerance`` pixels of the exposed reference.
    """
    joints: List[JointMatch] = []
    for arm_id in (LEFT_ARM, RIGHT_ARM):
        ref_chain = reference.chain(arm_id)
        cur_chain = current.chain(arm_id)
        for name, rp, cp in zip(_JOINT_NAMES, ref_chain, cur_chain):
            delta = (cp[0] - rp[0], cp[1] - rp[1])
            dist = math.hypot(delta[0], delta[1])
            joints.append(JointMatch(arm_id, name, tuple(rp), tuple(cp),
                                     tuple(round(d, 3) for d in delta),
                                     round(dist, 3)))
    max_distance = max(j.distance for j in joints)
    return PoseMatch(reference.frame, current.frame, joints,
                     round(max_distance, 3), max_distance <= tolerance)


# ----------------------------------------------------------------------
def binding_revealed_gesture(ordered_events: Sequence[SwapEvent]) -> str:
    """Decide the operator's choice from the gesture revealed after binding.

    After the double swap is serialised, the arm that ends in front on the
    last revealed event is the binding-revealed gesture.
    """
    if not ordered_events:
        raise GhostError("no swap events: no gesture is revealed after binding")
    return ordered_events[-1].after_front


class RecheckGate:
    """The 页侧透印 ticket has exactly one supplementary verification."""

    def __init__(self, attempts_allowed: int = 1) -> None:
        self.attempts_allowed = attempts_allowed
        self.attempts = 0

    def recheck(self, fn) -> FoldCheck:
        if self.attempts >= self.attempts_allowed:
            raise RecheckExhausted(
                "页侧透印只剩一次补证，复核机会已用尽")
        self.attempts += 1
        return fn()

    @property
    def remaining(self) -> int:
        return max(0, self.attempts_allowed - self.attempts)


# ----------------------------------------------------------------------
def triage_page_show_through(jacket_implemented: bool,
                             jacket_fold_check_ok: bool,
                             current_deadline: str) -> Dict[str, str]:
    """Prioritise 页侧透印 now, or leave it for the next item.

    The decision is driven entirely by whether 前后封套印 is implemented and
    passes its folded-mockup check.  When prioritised the deadline is
    shortened; otherwise the ticket is deferred to the next item.
    """
    ready = bool(jacket_implemented and jacket_fold_check_ok)
    if ready:
        return {
            "ticket": "页侧透印",
            "decision": "priority_now",
            "deadline": SHORTENED_DEADLINE,
            "reason": "前后封套印已实现且折页样图核对通过，优先办理并缩短期限",
        }
    return {
        "ticket": "页侧透印",
        "decision": DEFERRED,
        "deadline": current_deadline,
        "reason": "前后封套印尚未就绪，留给下一件",
    }
