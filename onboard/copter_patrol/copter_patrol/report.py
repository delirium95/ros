"""Turn the recording of a flight into numbers and a picture.

    flight_report out/last/bag --route yard.yaml

Prints what happened and writes report.json and flight.png (plus flight-dark.png) next to the
bag. In the simulator the recording also holds /truth/*, where the copter and the pad really
were, and the flight is judged by that. A real flight has no truth: then the path is the one
PX4 believed in, and the pad is where the camera last saw it.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from copter_patrol.mission import OFFBOARD, Plan, allowed_error
from copter_patrol.route import Route, load_route

REACHED_M = 0.7  # a waypoint counts as visited within this distance
LANDING = ('search', 'descend', 'touchdown', 'done')


@dataclass
class Flight:
    """Rows of (seconds, east, north, up) relative to home, plus what was going on when."""

    estimate: np.ndarray                     # where PX4 believed the copter was
    truth: np.ndarray                        # where it really was; empty on a real flight
    pad: np.ndarray                          # where the pad really was; empty on a real flight
    sightings: np.ndarray                    # where the camera put the pad
    phases: list[tuple[float, str]] = field(default_factory=list)
    armed: list[tuple[float, bool]] = field(default_factory=list)
    # Only while armed: on the ground the simulated battery charges again, and PX4 goes back from
    # Land or Return to the mode that was selected before.
    modes: list[tuple[float, str]] = field(default_factory=list)
    battery: list[tuple[float, float]] = field(default_factory=list)

    @property
    def path(self) -> np.ndarray:
        return self.truth if len(self.truth) else self.estimate

    @property
    def pad_position(self) -> np.ndarray | None:
        """Where the pad was at the end of the flight."""
        if len(self.pad):
            return self.pad[-1, 1:]
        if len(self.sightings):
            return np.median(self.sightings[-10:, 1:], axis=0)
        return None

    def who(self, t: float) -> str:
        """Which part of the flight this moment belongs to: patrol, return, landing or px4."""
        phase = at(self.phases, t, 'wait').split()[0]
        if phase in LANDING:
            return 'landing'
        if at(self.modes, t, OFFBOARD) != OFFBOARD and phase not in ('wait', 'engage'):
            return 'px4'  # nobody on board is flying: PX4 returns by itself, or a pilot flies
        return 'return' if phase == 'return' else 'patrol'


def at(history: list[tuple[float, object]], t: float, before):
    """The last value recorded up to ``t``."""
    value = before
    for when, new in history:
        if when > t:
            break
        value = new
    return value


# -- numbers -------------------------------------------------------------------------------------

Box = tuple[float, float, float, float]  # south-west corner and size: east, north, width, depth


def measure(flight: Flight, route: Route, building: Box | None = None) -> dict:
    path = flight.path
    t, xy, up = path[:, 0], path[:, 1:3], path[:, 3]
    flying = up > 1.0
    result = {
        'phases': [[name, round(end - start, 1)] for name, start, end in _intervals(flight.phases, t[-1])],
        'landed': bool(flying.any() and flight.armed and not flight.armed[-1][1] and up[-1] < 0.5),
        'last_mode': flight.modes[-1][1] if flight.modes else '',
        'flight_time_s': round(float(t[flying][-1] - t[flying][0]), 1) if flying.any() else 0.0,
        'max_altitude_m': round(float(up.max()), 2),
        # How close it came to leaving the area. Negative: it left.
        'fence_clearance_m': round(min(route.fence.clearance(tuple(p)) for p in xy), 2),
        'ceiling_clearance_m': round(route.fence.ceiling - float(up.max()), 2),
        'end_from_home_m': round(float(math.hypot(*xy[-1])), 2),
        'touchdown_speed_mps': _touchdown_speed(t, up),
        'battery_left': round(flight.battery[-1][1], 2) if flight.battery else None,
    }
    if flight.pad_position is not None:
        result['end_from_pad_m'] = round(float(math.hypot(*(xy[-1] - flight.pad_position[:2]))), 3)
    if building:
        east, north, width, depth = building
        above = ((xy >= (east, north)) & (xy <= (east + width, north + depth))).all(axis=1)
        result['lowest_over_building_m'] = round(float(up[above].min()), 2) if above.any() else None

    misses, altitude_off = {}, []
    for name, start, end in _intervals(flight.phases, t[-1]):
        if name.startswith('patrol '):
            leg = int(name.split()[1])
            east, north = route.points[(leg - 1) % len(route.points)]
            during = (t >= start) & (t <= end)
            if during.any():
                misses[leg] = float(np.hypot(xy[during, 0] - east, xy[during, 1] - north).min())
                altitude_off.append(float(np.abs(up[during] - route.altitude).max()))
    reached = [miss for miss in misses.values() if miss <= REACHED_M]
    result['waypoints_reached'] = len(reached)
    result['waypoints_planned'] = len(route.points) * route.laps
    result['worst_miss_m'] = round(max(reached), 2) if reached else None
    result['altitude_off_m'] = round(max(altitude_off), 2) if altitude_off else None

    if len(flight.truth) and len(flight.estimate):
        drift = np.hypot(*(_resample(flight.estimate, t) - path[:, 1:])[:, :2].T)
        result['estimate_error_max_m'] = round(float(drift.max()), 2)
        result['estimate_error_at_landing_m'] = round(float(drift[-1]), 2)
    if len(flight.truth) and len(flight.sightings) and len(flight.pad):
        result['camera'] = _camera_error(flight)
    return result


def _touchdown_speed(t: np.ndarray, up: np.ndarray) -> float | None:
    """How fast it came down over the last third of a metre, in m/s."""
    ground = up[-1]
    in_the_air = np.flatnonzero(up > ground + 0.35)
    if not len(in_the_air):
        return None
    last = in_the_air[-1]
    down = last + np.argmax(up[last:] < ground + 0.05)
    return round(float((up[last] - up[down]) / (t[down] - t[last])), 2)


def _camera_error(flight: Flight) -> dict:
    """How well the camera places the pad relative to the copter, from high up and close by.

    A sighting is in PX4's frame and carries PX4's own error. Subtracting PX4's position gives
    pad relative to copter, which can be compared with the truth.
    """
    when = flight.sightings[:, 0]
    seen = flight.sightings[:, 1:] - _resample(flight.estimate, when)
    real = _resample(flight.pad, when) - _resample(flight.truth, when)
    error = np.hypot(*(seen - real)[:, :2].T)
    height = -real[:, 2]
    return {name: {'sightings': int(m.sum()), 'median_error_m': round(float(np.median(error[m])), 3)}
            for name, m in (('above_4m', height > 4), ('2_to_4m', (height > 2) & (height <= 4)),
                            ('below_2m', height <= 2)) if m.any()}


def _intervals(history: list[tuple[float, str]], end: float) -> list[tuple[str, float, float]]:
    if not history:
        return []
    ends = [when for when, _ in history[1:]] + [max(end, history[-1][0])]
    return [(name, start, stop) for (start, name), stop in zip(history, ends, strict=True)]


def _resample(rows: np.ndarray, times: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(times, rows[:, 0], rows[:, i]) for i in (1, 2, 3)], axis=1)


# -- the recording ---------------------------------------------------------------------------------

def read_bag(path: Path) -> Flight:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    rows = {name: [] for name in ('estimate', 'truth', 'pad', 'sightings')}
    history = {name: [] for name in ('phases', 'modes', 'armed', 'battery')}
    home = None
    now = None  # PX4's time of the last position: messages without a stamp of their own get it
    armed = False
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in ('/pad/picture/compressed', '/rosout', '/tf_static'):
            continue
        msg = deserialize_message(data, types[topic])
        if topic == '/mavros/local_position/pose':
            now = _seconds(msg.header.stamp)
            rows['estimate'].append((now, *_xyz(msg.pose.position)))
        elif topic == '/truth/copter':
            rows['truth'].append((_seconds(msg.header.stamp), *_xyz(msg.pose.pose.position)))
        elif topic == '/truth/pad':
            rows['pad'].append((_seconds(msg.header.stamp), *_xyz(msg.pose.pose.position)))
        elif topic == '/pad/sighting':
            rows['sightings'].append((_seconds(msg.header.stamp), *_xyz(msg.point)))
        elif topic == '/mavros/setpoint_raw/local' and home is None:
            home = _xyz(msg.position)  # the first setpoint is "stay at home"
        elif now is not None and topic == '/patrol/phase':
            history['phases'].append((now, msg.data))
        elif now is not None and topic == '/mavros/state':
            armed = msg.armed
            history['armed'].append((now, armed))
            if armed:
                history['modes'].append((now, msg.mode))
        elif armed and topic == '/mavros/battery':
            history['battery'].append((now, msg.percentage))

    tables = {name: np.array(r, float).reshape(-1, 4) for name, r in rows.items()}
    if not len(tables['estimate']) and not len(tables['truth']):
        raise SystemExit(f'{path}: no positions in the recording')
    # Everything relative to home. PX4 and the simulator have different origins, so each gets
    # its own: the first setpoint for PX4, the place the copter stood at for the simulator.
    home = home or tables['estimate'][0, 1:]
    start = tables['truth'][0, 1:] if len(tables['truth']) else np.zeros(3)
    for name, origin in (('estimate', home), ('sightings', home), ('truth', start), ('pad', start)):
        tables[name][:, 1:] -= origin
    began = min(table[0, 0] for table in tables.values() if len(table))
    for table in tables.values():
        table[:, 0] -= began
    return Flight(**tables, **{name: [(t - began, v) for t, v in h] for name, h in history.items()})


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec / 1e9


def _xyz(p) -> tuple[float, float, float]:
    return p.x, p.y, p.z


# -- the picture -----------------------------------------------------------------------------------

LIGHT = {'surface': '#ffffff', 'ink': '#191919', 'soft': '#666666', 'faint': '#e4e4e4', 'block': '#d3d3d3',
         'patrol': '#257de0', 'return': '#f47230', 'landing': '#00b894', 'px4': '#666666'}
DARK = {'surface': '#0d1117', 'ink': '#efefef', 'soft': '#9c9c9c', 'faint': '#262c36', 'block': '#39414d',
        'patrol': '#338ced', 'return': '#e76624', 'landing': '#00a888', 'px4': '#9c9c9c'}
LABEL = {'patrol': 'patrol', 'return': 'way home', 'landing': 'landing on the marker',
         'px4': 'PX4 on its own'}


def draw(flight: Flight, route: Route, result: dict, target: Path, colors: dict,
         building: Box | None = None) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({'font.size': 10, 'text.color': colors['ink'], 'axes.edgecolor': colors['faint'],
                         'axes.labelcolor': colors['soft'], 'xtick.color': colors['soft'],
                         'ytick.color': colors['soft'], 'axes.titlesize': 11, 'axes.titlelocation': 'left',
                         'axes.facecolor': colors['surface'], 'axes.spines.top': False,
                         'axes.spines.right': False, 'lines.solid_capstyle': 'round'})
    fig = plt.figure(figsize=(11, 6.6), facecolor=colors['surface'], layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.08)

    path, who = flight.path, [flight.who(t) for t in flight.path[:, 0]]
    stretches = _stretches(who)
    end = path[-1]
    coming_down = np.array([k == 'landing' for k in who])
    on_the_marker = coming_down.any() and flight.pad_position is not None
    plan = fig.add_subplot(grid[:, 0])
    altitude = fig.add_subplot(grid[0, 1] if on_the_marker else grid[:, 1])

    corners = np.array([*route.fence.corners, route.fence.corners[0]])
    plan.plot(*corners.T, color=colors['soft'], lw=1.5, ls=(0, (6, 4)))
    top_left = corners[np.lexsort((corners[:, 0], -corners[:, 1]))[0]]
    plan.annotate('fence', top_left, (4, -13), textcoords='offset points', color=colors['soft'])
    if building:
        x, y, w, h = building
        plan.add_patch(Rectangle((x, y), w, h, color=colors['block'], lw=0))
        plan.text(x + w / 2, y + h / 2, 'building', ha='center', va='center', color=colors['ink'])
    for kind, a, b in stretches:
        plan.plot(path[a:b, 1], path[a:b, 2], color=colors[kind], lw=2)
    for i, (east, north) in enumerate(route.points, 1):
        plan.plot(east, north, 'o', ms=16, mfc=colors['surface'], mec=colors['soft'], mew=1)
        plan.text(east, north, str(i), ha='center', va='center_baseline', fontsize=9)
    plan.plot(end[1], end[2], 'o', ms=9, mfc=colors[who[-1]], mec=colors['surface'], mew=2)
    plan.annotate('landed' if result['landed'] else 'last position', (end[1], end[2]), (9, 7),
                  textcoords='offset points')
    plan.set(aspect='equal', xlabel='metres east of home', ylabel='metres north of home', title='From above')

    for kind, a, b in stretches:
        altitude.plot(path[a:b, 0], path[a:b, 3], color=colors[kind], lw=2)
    altitude.axhline(route.fence.ceiling, color=colors['soft'], lw=1.5, ls=(0, (6, 4)))
    altitude.annotate(f'ceiling {route.fence.ceiling:g} m', (path[0, 0], route.fence.ceiling), (2, -13),
                      textcoords='offset points', color=colors['soft'])
    altitude.set(xlabel='seconds', ylabel='metres above home', title='Altitude',
                 ylim=(0, route.fence.ceiling * 1.12))
    altitude.grid(axis='y', color=colors['faint'], lw=1)

    if on_the_marker:
        funnel = fig.add_subplot(grid[1, 1])
        off = np.hypot(*(path[coming_down, 1:3] - flight.pad_position[:2]).T)
        height = path[coming_down, 3] - path[-1, 3]
        allowed = np.linspace(Plan().commit_height, height.max(), 50)
        funnel.plot([allowed_error(h) for h in allowed], allowed, color=colors['soft'], lw=1.5,
                    ls=(0, (6, 4)))
        funnel.annotate('allowed', (allowed_error(allowed[-1]), allowed[-1]), (5, -4),
                        textcoords='offset points', color=colors['soft'])
        funnel.plot(off, height, color=colors['landing'], lw=2)
        funnel.plot(off[-1], height[-1], 'o', ms=9, mfc=colors['landing'], mec=colors['surface'], mew=2)
        funnel.annotate(f'{off[-1]:.2f} m off', (off[-1], height[-1]), (9, 7), textcoords='offset points')
        funnel.set(xlabel='metres from the centre of the marker', ylabel='metres above the pad',
                   title='Coming down', xlim=(-0.04, max(1.2, off.max() * 1.1)), ylim=(-0.3, None))
        funnel.grid(color=colors['faint'], lw=1)

    for axes in fig.axes:
        axes.set_axisbelow(True)
        axes.tick_params(length=0)
    kinds = [k for k in LABEL if k in who]
    fig.legend([plt.Line2D([], [], color=colors[k], lw=2) for k in kinds], [LABEL[k] for k in kinds],
               loc='upper left', ncol=len(kinds), frameon=False)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))  # room for the legend above the charts
    fig.savefig(target, dpi=150, facecolor=colors['surface'])
    plt.close(fig)


def _stretches(who: list[str]) -> list[tuple[str, int, int]]:
    """Runs of the same kind as (kind, first, last + 1), overlapping by a point so lines join."""
    starts = [i for i, kind in enumerate(who) if i == 0 or kind != who[i - 1]]
    return [(who[a], a, min(b + 1, len(who))) for a, b in zip(starts, [*starts[1:], len(who)], strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser(description='Numbers and a picture from a recorded flight.')
    parser.add_argument('bag', type=Path)
    parser.add_argument('--route', type=Path, required=True)
    parser.add_argument('--laps', type=int, default=0, help='laps flown, if not as many as in the route file')
    parser.add_argument('--building', type=float, nargs=4, metavar=('EAST', 'NORTH', 'WIDTH', 'DEPTH'),
                        help='draw a box on the map: its south-west corner and size')
    args = parser.parse_args()
    route = load_route(args.route)
    if args.laps:
        route = replace(route, laps=args.laps)
    flight = read_bag(args.bag)
    result = measure(flight, route, args.building)
    out = args.bag.parent
    (out / 'report.json').write_text(json.dumps(result, indent=1) + '\n')
    draw(flight, route, result, out / 'flight.png', LIGHT, args.building)
    draw(flight, route, result, out / 'flight-dark.png', DARK, args.building)
    print(json.dumps(result, indent=1))
