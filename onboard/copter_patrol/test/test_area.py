import math
import random
from itertools import pairwise

import pytest

from copter_patrol.area import Fence, way_home

# The yard: an L around a building in the north-east.
YARD = Fence(corners=((-6, 6), (10, 6), (10, -14), (32, -14), (32, -32), (-6, -32)), ceiling=12)
HOME = (0.0, 0.0)
WAYPOINTS = [(0, -26), (27, -26), (27, -19), (4, -19), (4, -4)]


@pytest.mark.parametrize('point, inside', [
    ((0, 0), True), ((27, -26), True), ((9.9, 5.9), True),
    ((20, 0), False),    # on the building's side of the bend
    ((-7, 0), False), ((0, 7), False), ((0, -33), False), ((33, -20), False),
    ((0, -14), True),    # a ray at the height of a corner must not count it twice
])
def test_contains(point, inside):
    assert YARD.contains(point) is inside


def test_clearance_is_the_distance_to_the_edge_and_negative_outside():
    assert YARD.clearance((0, 0)) == pytest.approx(6)
    assert YARD.clearance((8, 0)) == pytest.approx(2)
    assert YARD.clearance((13, 0)) == pytest.approx(-3)


def test_a_leg_between_two_good_points_may_still_be_forbidden():
    assert YARD.contains((27, -19)) and YARD.contains(HOME)
    assert not YARD.allows((27, -19), HOME)  # it would go through the building


def test_a_leg_must_keep_the_margin():
    assert YARD.allows((-5, 0), (-5, -20))        # exactly 1 m from the edge
    assert not YARD.allows((-5.1, 0), (-5.1, -20))
    assert not YARD.allows((0, 0), (0, 20))       # starts inside, ends outside


@pytest.mark.parametrize('leg', [((-9, -5), (-9, 5)), ((9, 5), (9, -5)),
                                 ((-5, -9), (5, -9)), ((5, 9), (-5, 9))])
def test_a_leg_must_keep_the_margin_on_every_side(leg):
    field = ((-10, -10), (10, -10), (10, 10), (-10, 10))
    assert Fence(field, ceiling=12, margin=0.9).allows(*leg)
    assert not Fence(field, ceiling=12, margin=1.1).allows(*leg)


def test_a_leg_that_only_touches_a_corner_is_forbidden():
    assert not YARD.allows((4, -8), (16, -20))  # passes exactly through (10, -14)


def test_a_leg_outside_is_forbidden_however_far_from_the_fence_it_is():
    assert not YARD.allows((100, 100), (120, 100))


def test_home_in_a_straight_line_when_nothing_is_in_the_way():
    assert way_home((3, -20), HOME, WAYPOINTS, YARD) == [HOME]


def test_way_home_goes_round_the_building():
    path = way_home((27, -19), HOME, WAYPOINTS, YARD)
    assert path[-1] == HOME and len(path) > 1
    stops = [(27, -19), *path]
    assert all(YARD.allows(a, b) for a, b in pairwise(stops))


def test_way_home_is_the_shortest_of_all():
    """Checked against every possible order of waypoints."""
    from itertools import chain, permutations
    start = (27, -23)

    def length(stops):
        return sum(math.dist(a, b) for a, b in pairwise(stops))

    every_way = chain.from_iterable(permutations(WAYPOINTS, n) for n in range(len(WAYPOINTS) + 1))
    allowed = [w for w in ([start, *middle, HOME] for middle in every_way)
               if all(YARD.allows(a, b) for a, b in pairwise(w))]
    assert length([start, *way_home(start, HOME, WAYPOINTS, YARD)]) == pytest.approx(
        min(length(w) for w in allowed))


def test_there_is_a_way_home_from_every_point_of_the_route():
    rng = random.Random(1)
    stops = [HOME, *WAYPOINTS, WAYPOINTS[0]]
    for a, b in pairwise(stops):
        for t in (0, 1, *(rng.random() for _ in range(200))):
            start = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            assert way_home(start, HOME, WAYPOINTS, YARD)[-1] == HOME


def test_a_leg_along_the_margin_has_a_way_home_in_spite_of_rounding():
    """Allowed on the ground by a hair, it must not be forbidden in the air by another hair."""
    fence = Fence(YARD.corners, ceiling=12, margin=1.000001)  # and the leg is 1 m from the edge
    assert fence.allows((-5, 0), (-5, -20))
    rng = random.Random(2)
    for _ in range(300):
        away = rng.uniform(-60, 60)  # home is far from PX4's origin, so positions are rounded
        start = (-5 + away - away, rng.uniform(-20, 0) + away - away)
        assert way_home((start[0] - 1e-9, start[1]), (-5, 0), [(-5, -20)], fence) == [(-5, 0)]


def test_a_smaller_margin_can_be_asked_for():
    assert not YARD.allows((-5.4, 0), (-5.4, -5)) and YARD.allows((-5.4, 0), (-5.4, -5), margin=0.5)
    assert not YARD.allows((-5.6, 0), (-5.6, -5), margin=0.5)


def test_no_way_home_is_an_error_not_a_guess():
    with pytest.raises(ValueError, match='no way home'):
        way_home((20, 0), HOME, WAYPOINTS, YARD)
