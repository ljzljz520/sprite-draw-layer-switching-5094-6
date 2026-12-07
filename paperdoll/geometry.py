"""Geometry primitives, arm kinematics and depth sampling.

Every sampling decision records its *source* (which polygon / segment /
sample index produced it) so the editor can trace a visible effect back to
the exact geometry or sampling step that decided it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class Sample:
    """One depth sample taken along a segment."""

    t: float            # 0..1 position along the segment
    point: Point
    source_part: str
    source_seg: int
    source_index: int   # sample index inside that segment
    depth: float        # larger depth = closer to viewer


@dataclass
class Polygon:
    part_id: str
    points: List[Point]
    depth: float
    source_seg: int = -1
    color: str = "#cccccc"

    def contains(self, p: Point) -> bool:
        x, y = p
        inside = False
        n = len(self.points)
        for i in range(n):
            ax, ay = self.points[i]
            bx, by = self.points[(i + 1) % n]
            if (ay > y) != (by > y):
                x_cross = ax + (y - ay) * (bx - ax) / (by - ay)
                if x_cross > x:
                    inside = not inside
        return inside


def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> Optional[Point]:
    """Return the intersection point of two segments, else None."""
    ax1, ay1 = a1
    ax2, ay2 = a2
    bx1, by1 = b1
    bx2, by2 = b2
    d = (ax2 - ax1) * (by2 - by1) - (ay2 - ay1) * (bx2 - bx1)
    if abs(d) < 1e-12:
        return None
    t = ((bx1 - ax1) * (by2 - by1) - (by1 - ay1) * (bx2 - bx1)) / d
    u = ((bx1 - ax1) * (ay2 - ay1) - (by1 - ay1) * (ax2 - ax1)) / d
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return (ax1 + t * (ax2 - ax1), ay1 + t * (ay2 - ay1))
    return None


def segment_polyline_intersections(
    a1: Point, a2: Point, polyline: Sequence[Point]
) -> List[Tuple[float, Point, int]]:
    """Intersections of segment a1-a2 with every edge of a polyline.

    Returns (t along a1-a2, point, index of polyline edge).
    """
    out: List[Tuple[float, Point, int]] = []
    for i in range(len(polyline) - 1):
        hit = segments_intersect(a1, a2, polyline[i], polyline[i + 1])
        if hit is not None:
            t = math.hypot(hit[0] - a1[0], hit[1] - a1[1]) / max(
                math.hypot(a2[0] - a1[0], a2[1] - a1[1]), 1e-12
            )
            out.append((t, hit, i))
    return out


def sample_chain(
    part_id: str,
    chain: Sequence[Point],
    base_depth: float,
    depth_per_seg: float,
    samples_per_seg: int = 5,
    layer_hint: int = 0,
) -> List[Sample]:
    """Depth samples along a jointed chain (upper arm -> forearm -> hand).

    Depth grows toward the end of the chain so that, within one arm,
    the forearm naturally sits over the upper arm. ``layer_hint`` shifts
    the whole arm (this is what an occlusion swap changes).
    """
    samples: List[Sample] = []
    idx = 0
    for seg in range(len(chain) - 1):
        a, b = chain[seg], chain[seg + 1]
        for k in range(samples_per_seg):
            t = k / float(samples_per_seg - 1) if samples_per_seg > 1 else 0.0
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            depth = (
                base_depth
                + layer_hint
                + depth_per_seg * (seg + t)
            )
            samples.append(Sample(t, p, part_id, seg, idx, depth))
            idx += 1
    return samples


def chain_polygons(
    part_id: str,
    chain: Sequence[Point],
    width: float,
    base_depth: float,
    depth_per_seg: float,
    color: str,
    layer_hint: int = 0,
) -> List[Polygon]:
    """Turn each chain segment into a thick quad polygon for raster/SVG draw."""
    polys: List[Polygon] = []
    for seg in range(len(chain) - 1):
        a, b = chain[seg], chain[seg + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy) or 1e-9
        nx, ny = -dy / length * width / 2.0, dx / length * width / 2.0
        pts = [
            (a[0] + nx, a[1] + ny),
            (b[0] + nx, b[1] + ny),
            (b[0] - nx, b[1] - ny),
            (a[0] - nx, a[1] - ny),
        ]
        depth = base_depth + layer_hint + depth_per_seg * (seg + 0.5)
        polys.append(Polygon(part_id, pts, depth, seg, color))
    return polys


def fingertip(chain: Sequence[Point]) -> Point:
    return chain[-1]


def transform_points(points: Sequence[Point], ox: float, oy: float) -> List[Point]:
    return [(x + ox, y + oy) for x, y in points]
