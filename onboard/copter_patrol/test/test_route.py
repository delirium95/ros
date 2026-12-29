from pathlib import Path

import pytest
import yaml

from copter_patrol.route import RouteError, load_route

YARD = Path(__file__).parent.parent / 'routes' / 'yard.yaml'


@pytest.fixture
def edited(tmp_path):
    """The yard route with some changes, as a file."""
    def write(change):
        data = yaml.safe_load(YARD.read_text())
        change(data)
        path = tmp_path / 'route.yaml'
        path.write_text(yaml.safe_dump(data))
        return path
    return write


def test_the_yard_route_is_fine():
    route = load_route(YARD)
    assert route.name == 'yard' and route.laps == 2 and len(route.waypoints) == 5
    assert route.points[0] == (0, -26)  # east, north
    assert route.waypoints[1].hold == 3


@pytest.mark.parametrize('change, complaint', [
    (lambda d: d['waypoints'][2].update(north=-5), 'waypoint 2 to waypoint 3 leaves the fence'),
    (lambda d: d['waypoints'][0].update(east=-5.5), 'home to waypoint 1 .* closer than 1 m'),
    (lambda d: d.update(altitude=12), 'altitude 12 m is not between'),
    (lambda d: d.update(altitude=1), 'altitude 1 m is not between'),
    (lambda d: d.update(altitude=float('nan')), 'nan is not a usable number'),
    (lambda d: d.update(laps=0), 'laps must be at least 1'),
    (lambda d: d.update(waypoints=[]), 'no waypoints'),
    (lambda d: d['waypoints'][0].update(hold=-1), 'negative hold'),
    (lambda d: d['fence'].update(corners=[[0, 0], [1, 1]]), 'at least 3 corners'),
    (lambda d: d['fence'].update(margin=0), 'margin of 0 m is less than 0.5 m'),
    (lambda d: d['fence'].update(margin=1e-6), 'margin of 1e-06 m is less than 0.5 m'),
    (lambda d: d.update(altitude=11.7), 'altitude 11.7 m is not between 2 m and 0.5 m below the ceiling'),
    (lambda d: d.update(waypoints=[{'east': 0, 'north': -i / 20} for i in range(101)]), '101 waypoints'),
    (lambda d: d['fence'].update(corners=[[i, i % 2] for i in range(101)]), '101 fence corners'),
    (lambda d: d.pop('altitude'), 'altitude is missing'),
    (lambda d: d['waypoints'][1].pop('north'), 'north is missing'),
    (lambda d: d.update(waypoints='all over the place'), "waypoints: expected a list, got 'all over"),
    (lambda d: d['waypoints'].insert(0, [1, 2]), r'waypoint 1: expected fields, got \[1, 2\]'),
    (lambda d: d['fence']['corners'][2].append(5), r'fence corner 3: expected \[east, north\]'),
    (lambda d: d.update(altitude='6,5'), "altitude: '6,5' is not a usable number"),
    (lambda d: d.update(altitude=True), 'altitude: True is not a usable number'),
    (lambda d: d.update(laps='two'), "laps: 'two' is not a whole number"),
    (lambda d: d.update(laps=1.5), 'laps: 1.5 is not a whole number'),
    (lambda d: d.update(laps=float('inf')), 'laps: inf is not a whole number'),
])
def test_a_bad_route_is_refused_with_the_reason(edited, change, complaint):
    with pytest.raises(RouteError, match=complaint) as error:
        load_route(edited(change))
    assert 'route.yaml' in str(error.value)


@pytest.mark.parametrize('old, new, complaint', [
    ('{east: 4, north: -4}', '{east: 4,9, north: -4}', 'waypoint 5: unknown field 9'),
    ('margin: 1.0', 'margins: 5.0', 'fence: unknown field margins'),
    ('laps: 2', 'laps: 2\nmargin: 5.0', 'unknown field margin'),
    ('laps: 2', 'laps: [2', 'not a route file'),
    ('name: yard', 'name: \xff', 'not a route file'),
])
def test_a_slip_of_the_hand_is_not_flown(tmp_path, old, new, complaint):
    """Each of these used to be ignored or to end in a traceback."""
    text = YARD.read_text()
    assert text.count(old) == 1
    path = tmp_path / 'route.yaml'
    path.write_bytes(text.replace(old, new).encode('latin-1'))
    with pytest.raises(RouteError, match=complaint):
        load_route(path)


def test_the_way_back_to_the_first_waypoint_counts_only_with_a_second_lap(edited):
    def cut_corner(laps):
        def change(d):
            d['laps'] = laps
            d['waypoints'] = [{'east': 4, 'north': -19}, {'east': 27, 'north': -19}]
            d['fence']['corners'] = [[-6, 6], [10, 6], [10, -14], [32, -14], [32, -32], [-6, -32]]
        return change
    load_route(edited(cut_corner(1)))
    load_route(edited(cut_corner(2)))  # there and back along the same line: fine as well

    def blocked(laps):
        def change(d):
            d['laps'] = laps
            d['waypoints'] = [{'east': 4, 'north': 0}, {'east': 4, 'north': -19}, {'east': 27, 'north': -19}]
        return change
    load_route(edited(blocked(1)))
    with pytest.raises(RouteError, match='waypoint 3 to waypoint 1'):
        load_route(edited(blocked(2)))


def test_every_problem_is_listed_at_once(edited):
    def change(d):
        d['altitude'] = 50
        d['laps'] = 0
        d['waypoints'][2]['north'] = -5
    with pytest.raises(RouteError) as error:
        load_route(edited(change))
    assert all(part in str(error.value) for part in ('altitude', 'laps', 'waypoint 3'))
