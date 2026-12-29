"""A patrol route from a YAML file, checked before anything takes off.

All coordinates are metres east and north of home, the point the copter takes off from.
Altitudes are above home as well: not above sea level (what a map shows), and not above
the ground under the copter (which PX4 does not know without a rangefinder).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import yaml

from copter_patrol.area import Fence, Point

HOME: Point = (0.0, 0.0)
LOWEST_ALTITUDE = 2.0
BELOW_CEILING = 0.5     # a copter that stops climbing overshoots by up to 0.3 m
SMALLEST_MARGIN = 0.5   # about the size of the copter
MOST_WAYPOINTS = 100    # The way home is worked out in the air, while PX4 waits for the next setpoint.
MOST_CORNERS = 100      # At most like this it takes 30 ms on a laptop, and PX4 waits for a second.


class RouteError(ValueError):
    """The route must not be flown. The message lists every problem found."""


@dataclass(frozen=True)
class Waypoint:
    east: float
    north: float
    hold: float = 0.0  # seconds to stay there

    @property
    def point(self) -> Point:
        return self.east, self.north


@dataclass(frozen=True)
class Route:
    name: str
    altitude: float
    laps: int
    waypoints: tuple[Waypoint, ...]
    fence: Fence

    def __post_init__(self) -> None:
        problems = list(self._problems())
        if problems:
            raise RouteError(f'route "{self.name}": ' + '; '.join(problems))

    @property
    def points(self) -> list[Point]:
        return [w.point for w in self.waypoints]

    def _problems(self):
        if not self.waypoints:
            yield 'no waypoints'
        for what, count, most in (('waypoints', len(self.waypoints), MOST_WAYPOINTS),
                                  ('fence corners', len(self.fence.corners), MOST_CORNERS)):
            if count > most:
                yield f'{count} {what}, at most {most} are allowed'
                return
        if self.laps < 1:
            yield f'laps must be at least 1, got {self.laps}'
        if len(self.fence.corners) < 3:
            yield 'the fence needs at least 3 corners'
            return
        if self.fence.margin < SMALLEST_MARGIN:
            yield f'the fence margin of {self.fence.margin:g} m is less than {SMALLEST_MARGIN:g} m'
        if not LOWEST_ALTITUDE <= self.altitude <= self.fence.ceiling - BELOW_CEILING:
            yield (f'altitude {self.altitude:g} m is not between {LOWEST_ALTITUDE:g} m '
                   f'and {BELOW_CEILING:g} m below the ceiling of {self.fence.ceiling:g} m')
        for i, waypoint in enumerate(self.waypoints, 1):
            if waypoint.hold < 0:
                yield f'waypoint {i} has a negative hold'
        # Every leg that will be flown: out of home, from waypoint to waypoint, and from the
        # last waypoint to the first when there is another lap.
        stops = [('home', HOME), *((f'waypoint {i}', p) for i, p in enumerate(self.points, 1))]
        legs = list(pairwise(stops))
        if self.laps > 1 and len(stops) > 2:
            legs.append((stops[-1], stops[1]))
        for (name_a, a), (name_b, b) in legs:
            if not self.fence.allows(a, b):
                yield (f'the leg from {name_a} to {name_b} leaves the fence '
                       f'or comes closer than {self.fence.margin:g} m to it')


def load_route(path: str | Path) -> Route:
    path = Path(path)
    try:
        return _route(yaml.safe_load(path.read_text(encoding='utf-8')), path.stem)
    except RouteError as e:
        raise RouteError(f'{path}: {e}') from e
    except (UnicodeDecodeError, yaml.YAMLError) as e:
        raise RouteError(f'{path}: not a route file: {e}') from e


def _route(data, name: str) -> Route:
    route = _fields(data, 'route', 'altitude', 'waypoints', 'fence', name=name, laps=1)
    fence = _fields(route['fence'], 'fence', 'corners', 'ceiling', margin=1.0)
    return Route(
        name=str(route['name']),
        altitude=_number(route['altitude'], 'altitude'),
        laps=_whole(route['laps'], 'laps'),
        waypoints=tuple(_waypoint(w, f'waypoint {i}')
                        for i, w in enumerate(_list(route['waypoints'], 'waypoints'), 1)),
        fence=Fence(
            corners=tuple(_corner(c, f'fence corner {i}')
                          for i, c in enumerate(_list(fence['corners'], 'fence corners'), 1)),
            ceiling=_number(fence['ceiling'], 'fence ceiling'),
            margin=_number(fence['margin'], 'fence margin'),
        ),
    )


def _waypoint(value, what: str) -> Waypoint:
    fields = _fields(value, what, 'east', 'north', hold=0.0)
    return Waypoint(**{name: _number(number, f'{what}: {name}') for name, number in fields.items()})


def _corner(value, what: str) -> Point:
    if not isinstance(value, list) or len(value) != 2:
        raise RouteError(f'{what}: expected [east, north], got {value!r}')
    return _number(value[0], what), _number(value[1], what)


def _fields(value, what: str, *needed: str, **optional) -> dict:
    """The fields of one part of the file, and an error for every name nobody knows.

    To ignore it would mean to fly something else than what is written: "margins: 5" with the
    default margin, and "east: 4,9" to 4, because YAML takes the 9 for a field of its own.
    """
    if not isinstance(value, dict):
        raise RouteError(f'{what}: expected fields, got {value!r}')
    for name in needed:
        if name not in value:
            raise RouteError(f'{what}: {name} is missing')
    for name in value:
        if name not in needed and name not in optional:
            raise RouteError(f'{what}: unknown field {name}')
    return {**optional, **value}


def _list(value, what: str) -> list:
    if not isinstance(value, list):
        raise RouteError(f'{what}: expected a list, got {value!r}')
    return value


def _whole(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RouteError(f'{what}: {value!r} is not a whole number')
    return value


def _number(value, what: str) -> float:
    # NaN would slip through every comparison above, and "yes" is True, which is 1 in Python.
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise RouteError(f'{what}: {value!r} is not a usable number')
    return float(value)
