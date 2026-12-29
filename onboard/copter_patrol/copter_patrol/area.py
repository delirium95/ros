"""Where the copter may fly, and the shortest way home inside that area.

Flat geometry in metres, in the local ENU frame: x points east, y points north.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

Point = tuple[float, float]

ROUNDING_M = 0.01


@dataclass(frozen=True)
class Fence:
    corners: tuple[Point, ...]
    ceiling: float       # metres above home
    margin: float = 1.0  # planned legs stay at least this far from the edges

    def contains(self, p: Point) -> bool:
        """Is the point inside? Counts how many edges a ray going east from it crosses."""
        x, y = p
        inside = False
        for (x1, y1), (x2, y2) in self._edges():
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        return inside

    def clearance(self, p: Point) -> float:
        """Metres to the nearest edge; negative outside the fence."""
        distance = min(_point_to_segment(p, a, b) for a, b in self._edges())
        return distance if self.contains(p) else -distance

    def allows(self, a: Point, b: Point, margin: float | None = None) -> bool:
        """May a straight leg from ``a`` to ``b`` be planned?  ``margin``: if not the usual one.

        Two good end points are not enough: in a fence that goes around a building the
        line between them can cut across it. So the whole leg has to keep the margin.
        """
        margin = self.margin if margin is None else margin
        west, east = min(a[0], b[0]) - margin, max(a[0], b[0]) + margin
        south, north = min(a[1], b[1]) - margin, max(a[1], b[1]) + margin
        for c, d in self._edges():
            # Most edges are far away. That is quick to see, and one way home asks thousands of times.
            if (max(c[0], d[0]) < west or min(c[0], d[0]) > east
                    or max(c[1], d[1]) < south or min(c[1], d[1]) > north):
                continue
            # The tolerance is for a leg that runs exactly along the margin.
            if _segment_to_segment(a, b, c, d) < margin - 1e-6:
                return False
        return self.contains(a)

    def _edges(self) -> Iterator[tuple[Point, Point]]:
        return zip(self.corners, (*self.corners[1:], self.corners[0]), strict=True)


def way_home(start: Point, home: Point, waypoints: Sequence[Point], fence: Fence) -> list[Point]:
    """The points to fly through from ``start`` to ``home``, ending with ``home``.

    The straight line home may be blocked, so this is a shortest path (Dijkstra) over the
    route's own waypoints, using only legs the fence allows. A copter that is on a leg of a
    checked route always has a way: it can at least follow the route back.
    """
    margin = fence.margin - ROUNDING_M  # or a leg allowed on the ground by a hair is not in the air
    nodes = [start, home, *waypoints]
    cost = {0: 0.0}
    came_from: dict[int, int] = {}
    queue = [(0.0, 0)]
    while queue:
        so_far, i = heapq.heappop(queue)
        if i == 1:
            break
        if so_far > cost[i]:
            continue  # an older, longer way to the same point
        for j in range(1, len(nodes)):
            total = so_far + math.dist(nodes[i], nodes[j])
            if total < cost.get(j, math.inf) and fence.allows(nodes[i], nodes[j], margin):
                cost[j], came_from[j] = total, i
                heapq.heappush(queue, (total, j))
    if 1 not in came_from:
        raise ValueError(f'no way home from {start} inside the fence')
    path, i = [], 1
    while i != 0:
        path.append(nodes[i])
        i = came_from[i]
    return path[::-1]


def _point_to_segment(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2 if length2 else 0.0
    t = min(1.0, max(0.0, t))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _segment_to_segment(a: Point, b: Point, c: Point, d: Point) -> float:
    def side(p: Point, q: Point, r: Point) -> float:
        """Positive when ``r`` is to the left of the line from ``p`` to ``q``."""
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
        return 0.0  # they cross
    return min(_point_to_segment(a, c, d), _point_to_segment(b, c, d),
               _point_to_segment(c, a, b), _point_to_segment(d, a, b))
