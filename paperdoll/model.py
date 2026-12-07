"""Paper-doll figure model: torso, head, two jointed arms, hat and prop.

World space is a 400x400 stage.  Arms are three-point chains
(shoulder -> elbow -> wrist); every other part is a static polygon.
Layer hints only bias the *geometric* depth; the authoritative view order
is the per-frame occlusion ordering produced by ``occlusion``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .geometry import Polygon, chain_polygons, fingertip

Point = Tuple[float, float]

TORSO_DEPTH = 10.0
ARM_BASE_DEPTH = 20.0
ARM_DEPTH_PER_SEG = 6.0
ARM_WIDTH = 16.0
HAND_BONUS = 4.0
HAT_BACK_DEPTH = 4.0
HAT_FRONT_DEPTH = 40.0
PROP_DEPTH = 42.0
LAYER_STEP = 5.0
RANK_STEP = 1000.0

LEFT_ARM = "left_arm"
RIGHT_ARM = "right_arm"
TORSO = "torso"
HEAD = "head"
HAT_BRIM = "hat_brim"
HAT_CROWN = "hat_crown"
PROP = "prop"


def _circle(cx: float, cy: float, r: float, n: int = 14) -> List[Point]:
    return [
        (cx + r * math.cos(2 * math.pi * i / n),
         cy + r * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]


@dataclass
class Pose:
    """One keyframe pose.  Arm chains live in world coordinates."""

    frame: int
    left_chain: List[Point]
    right_chain: List[Point]
    hat_holder: str = RIGHT_ARM          # which arm currently holds the hat
    hat_grip: str = "back"               # "front" (chest side) or "back"
    prop_holder: str = LEFT_ARM
    note: str = ""
    # Layer hint applied to each arm's depth samples.  A swap flips the
    # sign; geometry (the crossing point) stays fixed so the visible pose
    # is identical while only the holder/rank changes.
    layer_hints: Dict[str, float] = field(
        default_factory=lambda: {LEFT_ARM: 0.0, RIGHT_ARM: 0.0})

    def chain(self, arm_id: str) -> List[Point]:
        return self.left_chain if arm_id == LEFT_ARM else self.right_chain


@dataclass
class DrawnPart:
    part_id: str
    polygons: List[Polygon]
    rank: int
    source: str
    detail: str

    @property
    def draw_depth(self) -> float:
        return self.rank * RANK_STEP


@dataclass
class Figure:
    torso: Polygon = field(default_factory=lambda: Polygon(
        TORSO,
        [(160, 130), (240, 130), (252, 250), (226, 285),
         (174, 285), (148, 250)],
        TORSO_DEPTH, color="#e8c39e"))
    head: Polygon = field(default_factory=lambda: Polygon(
        HEAD, _circle(200, 85, 30), TORSO_DEPTH - 1, color="#f2d3b1"))

    # ------------------------------------------------------------------
    def arm_polygons(self, arm_id: str, chain: List[Point],
                     layer_hint: float, color: str) -> List[Polygon]:
        polys = chain_polygons(
            arm_id, chain, ARM_WIDTH, ARM_BASE_DEPTH,
            ARM_DEPTH_PER_SEG, color, layer_hint)
        # hand disc at the wrist, slightly in front of the forearm
        wrist = fingertip(chain)
        hand = Polygon(arm_id + "_hand", _circle(wrist[0], wrist[1], 11),
                       ARM_BASE_DEPTH + 2 * ARM_DEPTH_PER_SEG + HAND_BONUS
                       + layer_hint, 2, color)
        polys.append(hand)
        return polys

    def hat_polygons(self, pose: Pose) -> List[Polygon]:
        wrist = fingertip(pose.chain(pose.hat_holder))
        depth = HAT_FRONT_DEPTH if pose.hat_grip == "front" else HAT_BACK_DEPTH
        brim = Polygon(HAT_BRIM, _circle(wrist[0], wrist[1] - 14, 22, 16),
                       depth, color="#5b3a29")
        crown = Polygon(HAT_CROWN,
                        _circle(wrist[0], wrist[1] - 30, 12, 12),
                        depth + 0.5, color="#7a4a30")
        return [brim, crown]

    def prop_polygon(self, pose: Pose) -> Polygon:
        wrist = fingertip(pose.chain(pose.prop_holder))
        cx, cy = wrist[0] + 14, wrist[1] + 6
        star: List[Point] = []
        for i in range(10):
            r = 9 if i % 2 == 0 else 4
            a = -math.pi / 2 + i * math.pi / 5
            star.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return Polygon(PROP, star, PROP_DEPTH, color="#d4a017")

    def brim_sample_points(self, pose: Pose, n: int = 8) -> List[Point]:
        """Evenly spaced test points around the full brim circumference."""
        wrist = fingertip(pose.chain(pose.hat_holder))
        cx, cy, r = wrist[0], wrist[1] - 14, 22
        return [
            (cx + r * math.cos(2 * math.pi * i / n),
             cy + r * math.sin(2 * math.pi * i / n))
            for i in range(n)
        ]
