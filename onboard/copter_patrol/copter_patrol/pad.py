"""Turn single sightings of the landing pad into one position worth flying to."""
from __future__ import annotations

from collections import deque
from statistics import median

Vec3 = tuple[float, float, float]

MOST = 200  # sightings to keep while no position arrives to go with them


class PadTracker:
    """The median of the recent sightings.

    One frame can be wrong: a glare, a bad corner, an attitude that was off by a degree. A
    median ignores a few such frames completely, where an average would move towards them.
    And it forgets: once the pad has moved, the old sightings are out within ``window_s``.
    """

    def __init__(self, window_s: float = 1.0, at_least: int = 4, fresh_s: float = 0.5) -> None:
        self._window_s = window_s
        self._at_least = at_least
        self._fresh_s = fresh_s
        self._sightings: deque[tuple[float, Vec3]] = deque(maxlen=MOST)

    def add(self, stamp: float, position: Vec3) -> None:
        self._sightings.append((stamp, position))

    def fix(self, now: float) -> Vec3 | None:
        """Where the pad is, or None when it has not been seen well enough lately."""
        # Both ways: when the clock is set back, the old sightings are in the future.
        recent = [s for s in self._sightings if abs(now - s[0]) <= self._window_s]
        self._sightings = deque(recent, maxlen=MOST)
        if len(recent) < self._at_least or recent[-1][0] < now - self._fresh_s:
            return None
        return tuple(median(axis) for axis in zip(*(position for _, position in recent), strict=True))
