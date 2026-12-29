import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from copter_patrol.report import DARK, LIGHT, Flight, draw, measure
from copter_patrol.route import load_route

ROUTE = load_route(Path(__file__).parent.parent / 'routes' / 'yard.yaml')
OFFSET = np.array([0.3, -0.1, 0.2])  # how far PX4's idea of the position is off in these flights


def flown(stops, rate=10.0, speed=3.0):
    """Rows of (t, east, north, up) for a copter that flies through the stops."""
    rows, t = [(0.0, *stops[0])], 0.0
    for a, b in pairwise(stops):
        steps = max(1, int(math.dist(a, b) / speed * rate))
        for i in range(1, steps + 1):
            t += 1 / rate
            rows.append((t, *(np.array(a) + (np.array(b) - np.array(a)) * i / steps)))
    return np.array(rows)


def flight(stops, phases, **changes):
    truth = flown(stops)
    end = truth[-1, 0]
    given = {
        'truth': truth,
        'estimate': truth + np.array([0, *OFFSET]),
        'pad': np.array([[0, 0.05, 0.0, -0.2], [end, 0.05, 0.0, -0.2]]),
        'sightings': np.empty((0, 4)),
        'phases': phases,
        'modes': [(0.0, 'OFFBOARD'), (end - 0.5, 'AUTO.LAND')],
        'armed': [(0.0, True), (end - 0.1, False)],
        'battery': [(0.0, 1.0), (end, 0.62)],
    }
    return Flight(**{**given, **changes})


UP = 6.0
ONE_LAP = [(0, 0, 0), (0, 0, UP), *((*p, UP) for p in ROUTE.points), (0, 0, UP), (0, 0, 0)]


def lap_phases(truth):
    """Which leg is being flown when, from the moment each waypoint is reached."""
    arrivals = [float(truth[np.hypot(truth[:, 1] - e, truth[:, 2] - n).argmin(), 0]) for e, n in ROUTE.points]
    starts = [2.0, *arrivals[:-1]]
    return [(0.0, 'takeoff'), *((t, f'patrol {i}') for i, t in enumerate(starts, 1)),
            (arrivals[-1], 'return'), (arrivals[-1] + 2, 'descend')]


@pytest.fixture
def good():
    return flight(ONE_LAP, lap_phases(flown(ONE_LAP)))


def test_a_good_flight(good):
    result = measure(good, ROUTE)
    assert result['landed'] and result['last_mode'] == 'AUTO.LAND'
    assert result['waypoints_reached'] == 5 and result['worst_miss_m'] < 0.01
    assert result['waypoints_planned'] == 10  # the route asks for two laps
    assert result['end_from_pad_m'] == pytest.approx(0.05)
    assert result['end_from_home_m'] == 0
    assert result['max_altitude_m'] == UP and result['ceiling_clearance_m'] == 12 - UP
    assert result['battery_left'] == 0.62
    assert 3 < result['fence_clearance_m'] < 6
    json.dumps(result)  # nothing numpy in it


def test_the_error_of_the_estimate_is_told_apart_from_the_error_of_the_landing(good):
    result = measure(good, ROUTE)
    assert result['estimate_error_max_m'] == pytest.approx(math.hypot(0.3, 0.1), abs=0.01)


def test_the_camera_is_judged_relative_to_the_copter(good):
    # The camera is perfect here. Its sightings are in PX4's frame, so they are off by exactly
    # as much as PX4 is, and that must not be held against the camera.
    good.sightings = np.array([[t, *(np.array([0.05, 0.0, -0.2]) + OFFSET)] for t in (1.0, 1.5, 1.9)])
    camera = measure(good, ROUTE)['camera']
    assert sum(band['sightings'] for band in camera.values()) == 3
    assert all(band['median_error_m'] < 0.001 for band in camera.values())


def test_a_recording_without_the_patrol_still_gives_a_report(good):
    """The program has crashed before it could say anything."""
    good.phases = []
    result = measure(good, ROUTE)
    assert result['phases'] == [] and result['waypoints_reached'] == 0 and result['landed']


def test_a_missed_waypoint_does_not_count():
    stops = list(ONE_LAP)
    stops[4] = (25.0, -21.0, UP)  # cuts the corner at waypoint 3
    phases = lap_phases(flown(ONE_LAP))
    assert measure(flight(stops, phases), ROUTE)['waypoints_reached'] == 4


def test_leaving_the_fence_shows_as_negative_clearance():
    stops = [(0, 0, 0), (0, 0, UP), (-8, 0, UP), (0, 0, UP), (0, 0, 0)]
    result = measure(flight(stops, [(0.0, 'patrol 1')]), ROUTE)
    assert result['fence_clearance_m'] == pytest.approx(-2, abs=0.4)


@pytest.mark.parametrize('which', range(5))
def test_a_moment_outside_the_fence_is_not_overlooked(good, which):
    good.truth[100 + which, 1] = -6.5
    assert measure(good, ROUTE)['fence_clearance_m'] == pytest.approx(-0.5, abs=0.01)


def test_how_well_it_kept_the_altitude(good):
    assert measure(good, ROUTE)['altitude_off_m'] == 0  # the climb and the landing do not count
    over_leg_2 = np.abs(good.truth[:, 0] - 14).argmin()
    good.truth[over_leg_2, 3] = UP - 1.3
    assert measure(good, ROUTE)['altitude_off_m'] == 1.3
    good.phases = [(0.0, 'takeoff')]
    assert measure(good, ROUTE)['altitude_off_m'] is None


@pytest.mark.parametrize('speed', [0.6, 4.0])
def test_how_hard_it_came_down(speed):
    """Only the last moment counts, not how fast it came down before."""
    from_above = flown([(0, 0, UP), (0, 0, 1)], speed=2.0)
    down = flown([(0, 0, 1), (0, 0, 0)], rate=50.0, speed=speed)
    down[:, 0] += from_above[-1, 0]
    standing = np.array([[down[-1, 0] + t, 0, 0, 0] for t in (0.1, 1.0, 3.0)])
    landing = flight([(0, 0, 0), (0, 0, UP)], [(0.0, 'touchdown')],
                     truth=np.vstack([from_above[:-1], down, standing]))
    assert measure(landing, ROUTE)['touchdown_speed_mps'] == pytest.approx(speed, rel=0.1)


def test_a_copter_that_has_never_left_the_ground_did_not_come_down():
    parked = flight([(0, 0, 0), (0, 0, 0.1)], [(0.0, 'engage')])
    result = measure(parked, ROUTE)
    assert result['touchdown_speed_mps'] is None and not result['landed']


def test_how_low_it_was_over_the_building():
    building = (12, -12, 18, 16)
    # Comes in at 10 m from the south and sinks to 8 m: at the north wall that makes 8.4 m.
    stops = [(0, 0, 0), (0, 0, UP), (0, -20, UP), (20, -20, 10), (20, 10, 8), (20, 10, 0)]
    across = flight(stops, [(0.0, 'patrol 1')])
    assert measure(across, ROUTE, building)['lowest_over_building_m'] == pytest.approx(8.4, abs=0.03)
    around = flight(ONE_LAP, [(0.0, 'patrol 1')])
    assert measure(around, ROUTE, building)['lowest_over_building_m'] is None


def test_armed_or_in_the_air_is_not_landed(good):
    good.armed = [(0.0, True)]
    assert not measure(good, ROUTE)['landed']
    hanging = flight([(0, 0, 0), (0, 0, UP)], [(0.0, 'takeoff')])
    assert not measure(hanging, ROUTE)['landed']


def test_a_real_flight_has_no_truth(good):
    good.truth = good.pad = np.empty((0, 4))
    good.sightings = np.array([[t, 0.4, -0.1, 0.0] for t in np.linspace(0, 5, 12)])
    result = measure(good, ROUTE)
    assert result['end_from_pad_m'] == pytest.approx(math.dist((0.4, -0.1), OFFSET[:2]), abs=0.001)
    assert 'estimate_error_max_m' not in result and 'camera' not in result


def test_a_picture_without_a_landing_on_the_marker(good, tmp_path):
    pytest.importorskip('matplotlib')
    good.phases = [(0.0, 'takeoff'), (3.0, 'patrol 1')]
    draw(good, ROUTE, measure(good, ROUTE), tmp_path / 'flight.png', LIGHT)
    assert (tmp_path / 'flight.png').stat().st_size > 20_000


def test_who_was_flying(good):
    good.phases = [(0.0, 'engage'), (1.0, 'takeoff'), (3.0, 'patrol 1'), (9.0, 'return'), (12.0, 'descend')]
    good.modes = [(0.0, 'AUTO.LOITER'), (1.0, 'OFFBOARD')]
    assert [good.who(t) for t in (0.5, 2, 5, 10, 13)] == ['patrol', 'patrol', 'patrol', 'return', 'landing']
    good.modes.append((6.0, 'AUTO.RTL'))  # the program died in "patrol 1" and could not say so
    assert good.who(5) == 'patrol' and good.who(7) == 'px4'


@pytest.mark.parametrize('colors', [LIGHT, DARK])
def test_the_picture_is_drawn(good, tmp_path, colors):
    pytest.importorskip('matplotlib')
    draw(good, ROUTE, measure(good, ROUTE), tmp_path / 'flight.png', colors, (12, -12, 18, 16))
    assert (tmp_path / 'flight.png').stat().st_size > 20_000
