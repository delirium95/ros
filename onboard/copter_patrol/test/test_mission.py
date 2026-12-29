"""Whole flights with a stand-in copter: it obeys, it lags a little, and things go wrong with it."""
import math
import random
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from copter_patrol.area import Fence
from copter_patrol.mission import AUTO_LAND, OFFBOARD, OVER, Mission, Output, Phase, Plan, Request, Vehicle
from copter_patrol.motion import wrap_pi
from copter_patrol.route import Route, Waypoint, load_route

ROUTE = load_route(Path(__file__).parent.parent / 'routes' / 'yard.yaml')
PLAN = Plan()
GROUND = (3.0, -2.0, 0.4)  # home is not the origin: PX4's frame starts where PX4 was switched on
DT = 1 / 30


class Copter:
    """Follows setpoints with a lag, switches modes late, drains its battery.

    Like PX4 behind MAVROS, it
    - says which mode it is in and whether it is armed only once a second;
    - takes offboard mode only while setpoints keep coming, and flies home when they stop;
    - switches the motors off two seconds after landing, and refuses to do so in the air.
    """

    def __init__(self, battery=1.0, drain=0.0, beat=0.0):
        self.position, self.yaw = GROUND, 1.0
        self.armed, self.mode = False, 'AUTO.LOITER'
        self.battery, self.drain = battery, drain
        self.now = 100.0
        self.obeys = set(Request)
        self.sink, self.fastest = 0.7, math.inf  # m/s: when landing, and in offboard mode
        self.shaken = 0.0                        # m: how far gusts swing it around the setpoint
        self.by_hand = 0.0                       # m/s: how fast a pilot brings it down
        self.creep = 0.0                         # m/s: how fast PX4's position drifts after landing
        self.lost_reports = 0                    # how many of the next ones never arrive
        self.feels_airborne = False              # with the motors running, even if it still stands
        self._next_beat = self.now + beat        # when it reports next
        self._said = False, 'AUTO.LOITER'
        self._pending = []  # (when it takes effect, request)
        self._last_setpoint = -math.inf
        self._landed_at = None

    def observe(self):
        """What MAVROS makes of it: the position now, the mode as of the last heartbeat."""
        fresh = self.now >= self._next_beat
        if fresh:
            self._next_beat += 1.0
            if self.lost_reports:
                self.lost_reports, fresh = self.lost_reports - 1, False
            else:
                self._said = self.armed, self.mode
        return Vehicle(self.position, self.yaw, *self._said, self.battery, fresh)

    def advance(self, out):
        """One step on. Returns the request PX4 has refused, if there is one."""
        self.now += DT
        refused = None
        if out.setpoint:
            self._last_setpoint = self.now
        streaming = self.now - self._last_setpoint < 1.0
        if out.request:
            self._pending.append((self.now + 0.7, out.request))
        for when, request in list(self._pending):
            if self.now >= when:
                self._pending.remove((when, request))
                flies = self.position[2] > GROUND[2] + 0.1 or self.feels_airborne
                if request not in self.obeys or (request is Request.DISARM and flies):
                    refused = request
                elif request is Request.ARM:
                    self.armed = True
                elif request is Request.DISARM:
                    self.armed = False
                elif request is Request.LAND:
                    self.mode = AUTO_LAND
                elif streaming:
                    self.mode = OFFBOARD
        if self.mode == OFFBOARD and self.armed and not streaming:
            self.mode = 'AUTO.RTL'
        if self.armed and self.battery is not None:
            self.battery -= self.drain * DT
        if self.armed and self.mode == OFFBOARD and out.setpoint:
            follow = min(1.0, 4 * DT)
            gust = self.shaken * math.cos(self.now), self.shaken * math.sin(self.now), 0.0
            wanted = zip(self.position, out.setpoint.position, out.setpoint.velocity, gust, strict=True)
            step = tuple((s + 0.25 * v + g - p) * follow for p, s, v, g in wanted)
            slower = min(1.0, self.fastest * DT / (math.hypot(*step) or 1.0))
            self.position = tuple(p + d * slower for p, d in zip(self.position, step, strict=True))
            self.yaw += wrap_pi(out.setpoint.yaw - self.yaw) * follow
        elif self.armed and self.mode == 'POSCTL':
            x, y, z = self.position
            self.position = (x, y, max(GROUND[2], z - self.by_hand * DT))
        elif self.armed and self.mode == AUTO_LAND:
            x, y, z = self.position
            self.position = (x, y, max(GROUND[2], z - self.sink * DT))
            if self.position[2] == GROUND[2]:
                self._landed_at = self._landed_at or self.now
                self.position = (x + self.creep * DT, y, GROUND[2])
                if self.now - self._landed_at >= 2.0:
                    self.armed, self.mode = False, OFFBOARD  # back to the mode before the landing
        return refused


class Flight:
    """A flight and everything that was recorded on it."""

    def __init__(self, copter=None, route=ROUTE, plan=PLAN, pad=(3.3, -2.2, 0.2), start=True):
        self.copter = copter or Copter()
        self.mission = Mission(route, plan)
        self.pad = pad       # where the pad is; None: there is none
        self.lean = 0.0      # how far ahead the camera looks because of the wind, in m per m of height
        self.log = []        # (time, vehicle, output)
        if start:
            self.run(until=lambda _: self.mission.start(), seconds=2)

    def sees(self):
        """The camera sees the pad from up to 8 m, as long as the whole marker fits the picture. It
        lies turned by 45 degrees, which is the worst: the corners are 0.36 m from the middle. The
        camera sits 0.12 m ahead of the copter's centre and 0.05 m below it."""
        if self.pad is None:
            return None
        (x, y, z), yaw = self.copter.position, self.copter.yaw
        east, north, down = self.pad[0] - x, self.pad[1] - y, z - 0.05 - self.pad[2]
        ahead = east * math.cos(yaw) + north * math.sin(yaw) - 0.12 - self.lean * down
        left = north * math.cos(yaw) - east * math.sin(yaw)
        fits = abs(ahead) + 0.36 < 0.63 * down and abs(left) + 0.36 < 0.84 * down
        return self.pad if fits and down < 8 else None

    def step(self):
        vehicle = self.copter.observe()
        out = self.mission.step(self.copter.now, vehicle, self.sees())
        self.log.append((self.copter.now, vehicle, out))
        refused = self.copter.advance(out)
        if refused:
            self.mission.refused(refused)
        return out

    def run(self, until=None, seconds=600):
        """Until the condition holds; without one, until the mission is over."""
        for _ in range(int(seconds / DT)):
            out = self.step()
            if until(out) if until else self.mission.over:
                return out
            assert not self.mission.over, f'over too early: {out.phase}, {out.note}'
        raise AssertionError(f'still in {self.mission.phase} after {seconds} s')

    def until_told(self):
        """Up to the next report of the mode, which is when the mission can notice a change."""
        while True:
            out = self.step()
            if self.log[-1][1].fresh:
                return out

    def asked(self, request):
        return [now for now, _, out in self.log if out.request is request]

    @property
    def phases(self):
        seen = [out.phase for _, _, out in self.log]
        return [p for i, p in enumerate(seen) if i == 0 or p is not seen[i - 1]]

    @property
    def notes(self):
        return [out.note for _, _, out in self.log if out.note]

    def local(self, position):
        """Relative to home, as in the route file."""
        return tuple(p - g for p, g in zip(position, GROUND, strict=True))


def in_phase(phase):
    return lambda out: out.phase is phase


# No SEARCH: from the patrol altitude the marker is in sight by the time the copter is back.
NORMAL = [Phase.WAIT, Phase.ENGAGE, Phase.TAKEOFF, Phase.PATROL, Phase.RETURN, Phase.DESCEND,
          Phase.TOUCHDOWN, Phase.DONE]


@pytest.fixture(scope='module')
def normal():
    flight = Flight()
    flight.run()
    return flight


# -- the flight as planned ---------------------------------------------------------------------

def test_a_normal_flight_goes_through_every_phase_once(normal):
    assert normal.phases == NORMAL


def test_it_lands_on_the_pad_and_not_where_it_took_off(normal):
    x, y, _ = normal.copter.position
    assert math.dist((x, y), normal.pad[:2]) < 0.12
    assert math.dist((x, y), GROUND[:2]) > 0.2


def test_every_waypoint_is_visited_on_every_lap_in_order(normal):
    visits = []
    for _, vehicle, out in normal.log:
        if out.phase is Phase.PATROL:
            x, y, _ = normal.local(vehicle.position)
            for i, waypoint in enumerate(ROUTE.points):
                if math.dist((x, y), waypoint) < 0.5 and (not visits or visits[-1] != i):
                    visits.append(i)
    assert visits == [0, 1, 2, 3, 4] * ROUTE.laps


def test_the_altitude_counts_from_home(normal):
    """Not from the zero of PX4's frame, which is 0.4 m lower here and can be metres off outside."""
    assert {round(out.setpoint.position[2] - GROUND[2], 6) for _, _, out in normal.log if out.leg} == {6.0}


def test_holds_are_kept(normal):
    at_2nd = [now for now, v, out in normal.log
              if out.leg == 2 and math.dist(normal.local(v.position)[:2], ROUTE.points[1]) < 0.5]
    assert at_2nd[-1] - at_2nd[0] >= ROUTE.waypoints[1].hold


def test_the_copter_stays_inside_the_fence_and_under_the_ceiling(normal):
    for _, vehicle, _ in normal.log:
        x, y, z = normal.local(vehicle.position)
        assert ROUTE.fence.contains((x, y)) and z < ROUTE.altitude + 0.5


def test_setpoints_never_jump(normal):
    check_smooth(normal)


def check_smooth(flight):
    """PX4 gets what a careful pilot would do, whatever happens: no leaps, no sudden speed."""
    previous = None
    for now, _, out in flight.log:
        if out.setpoint is None:
            previous = None
            continue
        if previous:
            dt = now - previous[0]
            moved = math.dist(out.setpoint.position, previous[1].position)
            assert moved <= PLAN.speed * dt + 1e-6, f'jump of {moved:.2f} m in {out.phase}'
            change = math.dist(out.setpoint.velocity, previous[1].velocity)
            assert change <= 2 * PLAN.accel * dt + 1e-6, f'speed jumped by {change:.2f} m/s in {out.phase}'
            assert abs(wrap_pi(out.setpoint.yaw - previous[1].yaw)) <= PLAN.turn_rate * dt + 1e-6
        previous = now, out.setpoint


# -- getting off the ground --------------------------------------------------------------------

def test_nothing_happens_without_the_word_go():
    flight = Flight(start=False)
    for _ in range(300):
        out = flight.step()
        assert out.phase is Phase.WAIT and out.setpoint is None and out.request is None
    assert flight.mission.start()
    assert not flight.mission.start()  # once is enough
    assert flight.step().phase is Phase.ENGAGE
    assert not flight.mission.start()


def test_setpoints_stream_for_a_second_before_offboard_mode_is_asked_for():
    flight = Flight()
    flight.run(until=lambda out: out.request is not None)
    streaming = [now for now, _, out in flight.log if out.setpoint]
    assert streaming[-1] - streaming[0] >= 1.0
    assert flight.log[-1][2].request is Request.OFFBOARD


def test_it_arms_only_in_offboard_mode(normal):
    for _, vehicle, out in normal.log:
        if out.request is Request.ARM:
            assert vehicle.mode == OFFBOARD and not vehicle.armed


@pytest.mark.parametrize('obeys, refused', [(set(), Request.OFFBOARD), ({Request.OFFBOARD}, Request.ARM)])
def test_what_is_refused_is_asked_for_again_every_second(obeys, refused):
    copter = Copter()
    copter.obeys = obeys
    flight = Flight(copter)
    out = flight.run()
    assert out.phase is Phase.FAILED and f'"{refused.value}" still refused after 20 s' in out.note
    asked = flight.asked(refused)
    assert len(asked) >= 14
    assert min(b - a for a, b in pairwise(asked)) >= 0.99
    assert copter.position == GROUND and not copter.armed


@pytest.mark.parametrize('beat', [i / 10 for i in range(10)])
def test_offboard_mode_is_asked_for_only_once(beat):
    """On the ground PX4 takes every mode. If it is in the old one again, a pilot has switched it
    back, within a second and so before the mission was told, and that is an answer."""
    flight = Flight(Copter(beat=beat))
    flight.run(until=lambda _: flight.copter.mode == OFFBOARD)
    flight.copter.mode = 'AUTO.LOITER'
    out = flight.run()
    assert out.phase is Phase.FAILED and 'somebody' in out.note
    assert len(flight.asked(Request.OFFBOARD)) == 1 and not flight.asked(Request.ARM)


@pytest.mark.parametrize('request_', [Request.OFFBOARD, Request.ARM])
def test_it_does_not_take_silence_for_an_answer(request_):
    """The next reports are lost. PX4 has obeyed, and the mission must not give up on it: the motors
    may be running."""
    flight = Flight()
    flight.run(until=lambda out: out.request is request_)
    flight.copter.lost_reports = 3
    flight.run(until=in_phase(Phase.TAKEOFF), seconds=10)


def test_everything_is_asked_right_after_a_report_and_never_on_an_old_one(normal):
    """PX4 obeys the last request, whoever has taken over since. An old report could hide a pilot."""
    assert {out.request for _, _, out in normal.log} == {None, Request.OFFBOARD, Request.ARM, Request.LAND}
    assert all(vehicle.fresh for _, vehicle, out in normal.log if out.request)


@pytest.mark.parametrize('beat', [i / 10 for i in range(10)])
def test_it_never_gives_up_on_motors_that_are_about_to_start(beat):
    """PX4 agrees to arm in the very last second. A copter that arms after the program has given up
    would stand there with its motors running and nobody in charge."""
    flight = Flight(Copter(beat=beat))
    flight.copter.obeys = {Request.OFFBOARD}
    flight.run(until=in_phase(Phase.ENGAGE))
    deadline = flight.copter.now + PLAN.engage_timeout
    flight.run(until=lambda _: flight.copter.now > deadline - 1)
    flight.copter.obeys = set(Request)
    while flight.mission.phase is Phase.ENGAGE:
        flight.step()
    if flight.mission.phase is Phase.FAILED:
        for _ in range(100):
            flight.step()
        assert not flight.copter.armed
    else:
        assert flight.mission.phase is Phase.TAKEOFF and flight.copter.armed


@pytest.mark.parametrize('mode', ['POSCTL', 'AUTO.LOITER'])
@pytest.mark.parametrize('asked', [Request.OFFBOARD, Request.ARM])
def test_armed_in_a_mode_of_somebody_else_it_stands_down(asked, mode):
    copter = Copter()
    copter.obeys = {Request.OFFBOARD} - {asked}
    flight = Flight(copter)
    flight.run(until=lambda out: out.request is asked)
    copter.armed, copter.mode = True, mode
    out = flight.until_told()
    assert out.phase is Phase.STOOD_DOWN and out.request is None and mode in out.note


def test_armed_by_somebody_else_even_in_offboard_mode_it_stands_down():
    """The mission has not asked for the motors yet, so whoever has started them has the copter."""
    flight = Flight()
    flight.run(until=lambda _: flight.copter.mode == OFFBOARD)
    flight.copter.armed = True
    out = flight.until_told()
    assert out.phase is Phase.STOOD_DOWN and not flight.asked(Request.ARM)


@pytest.mark.parametrize('before, mode', [(Request.OFFBOARD, 'POSCTL'), (Request.ARM, 'POSCTL'),
                                          (Request.ARM, 'AUTO.LOITER')])
def test_a_pilot_who_changes_the_mode_on_the_ground_keeps_the_copter(before, mode):
    """Even if it is only back to the mode the copter was in before."""
    flight = Flight()
    if before is Request.ARM:
        flight.copter.obeys = {Request.OFFBOARD}
        flight.run(until=lambda out: out.request is Request.ARM)
    flight.copter.obeys = set(Request)
    flight.copter._pending.clear()
    flight.copter.mode = mode
    sofar = len(flight.log)
    out = flight.until_told()
    assert out.phase is Phase.STOOD_DOWN and mode in out.note and 'armed=False' in out.note
    for _ in range(100):
        flight.step()
    assert not flight.copter.armed and all(out.request is None for _, _, out in flight.log[sofar:])


@pytest.mark.parametrize('beat', [i / 10 for i in range(10)])
def test_motors_that_somebody_has_switched_off_stay_off(beat):
    """A person saw something and disarmed the copter within a second, before the mission has even
    been told that it was armed."""
    flight = Flight(Copter(beat=beat))
    flight.run(until=lambda _: flight.copter.armed)
    flight.copter.armed = False
    while not flight.mission.over:
        flight.step()
        assert not flight.copter.armed
    assert len(flight.asked(Request.ARM)) == 1


@pytest.mark.parametrize('moment', [Phase.WAIT, Phase.ENGAGE])
def test_recalled_before_takeoff_it_does_not_take_off(moment):
    flight = Flight()
    if moment is Phase.ENGAGE:
        flight.run(until=in_phase(moment))
    assert flight.mission.recall()
    out = flight.step()
    assert out.phase is Phase.FAILED and out.setpoint is None and 'recalled' in out.note
    assert not flight.copter.armed


@pytest.mark.parametrize('after', [0, 10, 25])
def test_recalled_while_the_motors_start_it_switches_them_off(after):
    flight = Flight()
    flight.run(until=lambda out: out.request is Request.ARM)
    for _ in range(after):
        flight.step()
    assert flight.mission.recall()
    out = flight.run()
    assert out.phase is Phase.FAILED and 'recalled' in out.note
    assert Phase.TOUCHDOWN not in flight.phases  # that is only for motors that refuse to stop
    assert not flight.copter.armed and flight.copter.position == GROUND
    assert any(vehicle.armed for _, vehicle, _ in flight.log), 'the motors should have started'
    for _ in range(100):
        flight.step()
    assert not flight.copter.armed


def test_recalled_while_the_motors_start_and_the_reports_are_lost():
    flight = Flight()
    flight.run(until=lambda out: out.request is Request.ARM)
    assert flight.mission.recall()
    flight.copter.lost_reports = 3
    assert flight.run().phase is Phase.FAILED
    assert flight.asked(Request.DISARM) and not flight.copter.armed


def test_recalled_too_late_to_switch_the_motors_off_it_lands():
    """Motors that run on the ground are enough for PX4 to believe that it flies. From then on it
    refuses to switch them off, however often it is asked, until it has landed."""
    flight = Flight()
    flight.run(until=lambda out: out.request is Request.ARM)
    assert flight.mission.recall()
    flight.copter.feels_airborne = True
    out = flight.run(seconds=20)
    assert out.phase is Phase.FAILED and 'recalled' in out.note
    assert not flight.copter.armed and len(flight.asked(Request.DISARM)) == 1


def test_nothing_to_recall_before_the_word_go():
    assert not Flight(start=False).mission.recall()


def test_go_is_refused_until_px4_has_told_everything():
    """A "go" that waits for a missing report would start the motors when nobody expects it."""
    flight = Flight(Copter(battery=None), start=False)
    assert not flight.mission.start()  # not even a position yet
    flight.step()
    assert not flight.mission.start()  # no battery level
    flight.copter.battery, flight.copter.mode = 0.9, 'CMODE(50593792)'
    flight.until_told()
    assert not flight.mission.start()  # MAVROS cannot name the mode yet
    flight.copter.mode = 'AUTO.LOITER'
    flight.until_told()
    assert flight.mission.start()


@pytest.mark.parametrize('moment', [Phase.WAIT, Phase.ENGAGE])
def test_if_the_positions_stop_after_the_go_it_does_not_start_when_they_are_back(moment):
    flight = Flight()
    if moment is Phase.ENGAGE:
        flight.run(until=in_phase(moment))
    flight.copter.now += 60
    out = flight.step()
    assert out.phase is Phase.FAILED and 'no position for 60 s' in out.note


@pytest.mark.parametrize('moment', [Phase.WAIT, Phase.ENGAGE])
def test_if_the_clock_is_set_back_after_the_go_it_does_not_start(moment):
    """How long ago "go" was said cannot be told any more. It may have been minutes."""
    flight = Flight()
    if moment is Phase.ENGAGE:
        flight.run(until=in_phase(moment))
    flight.copter.now -= 40
    out = flight.step()
    assert out.phase is Phase.FAILED and 'clock' in out.note


def test_home_is_where_the_copter_stands_when_the_motors_start():
    """While PX4 refuses to arm, its position may drift. A setpoint a metre away from the copter would
    tip it over at takeoff."""
    copter = Copter()
    copter.obeys = {Request.OFFBOARD}
    flight = Flight(copter, pad=None)
    while len(flight.asked(Request.ARM)) < 12:
        x, y, z = copter.position
        copter.position = x + 0.1 * DT, y, z
        flight.step()
    assert copter.position[0] > GROUND[0] + 1
    copter.obeys, stood = set(Request), copter.position
    out = flight.run(until=in_phase(Phase.TAKEOFF))
    assert math.dist(out.setpoint.position, stood) < 0.02
    flight.run()
    assert math.dist(copter.position[:2], stood[:2]) < 0.1


def test_the_setpoint_holds_still_while_the_motors_may_be_starting():
    """The position is noisy. A setpoint that goes along with it would pull the copter about."""
    flight = Flight()
    flight.run(until=lambda out: out.request is Request.ARM)
    x, y, z = flight.copter.position
    seen = set()
    while flight.mission.phase is Phase.ENGAGE:
        flight.copter.position = x + 0.05 * math.sin(40 * flight.copter.now), y, z
        seen.add(flight.step().setpoint.position)
    assert len(seen) == 1


def test_it_starts_from_land_mode_too():
    """Somebody has left PX4 in Land mode on the ground."""
    copter = Copter()
    copter.mode = AUTO_LAND
    Flight(copter).run(until=in_phase(Phase.TAKEOFF))


def test_a_tired_battery_does_not_take_off():
    flight = Flight(Copter(battery=0.45))
    out = flight.run()
    assert out.phase is Phase.FAILED and 'too low to start' in out.note
    assert all(o.request is None and o.setpoint is None for _, _, o in flight.log)


def test_restarted_in_the_air_it_does_not_touch_the_copter():
    copter = Copter()
    copter.position, copter.armed, copter.mode = (20.0, -20.0, 6.0), True, OFFBOARD
    flight = Flight(copter, start=False)
    out = flight.run()
    assert out.phase is Phase.STOOD_DOWN and 'already armed' in out.note
    assert out.setpoint is None and out.request is None


# -- coming home early -------------------------------------------------------------------------

@pytest.fixture(scope='module')
def low_battery():
    """The battery runs low at the far end, behind the building."""
    flight = Flight(Copter(drain=0.0148))
    flight.run()
    return flight


def test_low_battery_breaks_off_the_patrol(low_battery):
    assert low_battery.phases == NORMAL
    assert any('going home: battery at 35%' in note for note in low_battery.notes)
    legs = {out.leg for _, _, out in low_battery.log if out.phase is Phase.PATROL}
    assert max(legs) < len(ROUTE.waypoints) * ROUTE.laps


def test_a_battery_that_stops_reporting_is_treated_as_a_low_one():
    flight = Flight()
    flight.run(until=lambda out: out.leg == 3)
    flight.copter.battery = None
    assert flight.step().phase is Phase.RETURN
    assert 'battery level unknown' in flight.notes[-1]


def test_the_way_home_goes_round_the_building(low_battery):
    start = next(low_battery.local(v.position) for _, v, out in low_battery.log if out.phase is Phase.RETURN)
    assert not ROUTE.fence.allows(start[:2], (0.0, 0.0)), 'the scenario should start behind the building'
    for _, vehicle, _ in low_battery.log:
        assert ROUTE.fence.contains(low_battery.local(vehicle.position)[:2])
    check_smooth(low_battery)


@pytest.mark.parametrize('after_s', [5, 9, 14, 21, 26, 33, 41, 55, 72])
def test_recall_works_at_any_moment(after_s):
    flight = Flight()
    flight.run(until=lambda _: flight.copter.now - 100 >= after_s)
    recalled = flight.mission.recall()
    assert recalled == (flight.mission.phase in (Phase.TAKEOFF, Phase.PATROL))
    flight.run()
    assert flight.mission.phase is Phase.DONE
    if recalled:
        assert any('recalled by the operator' in note for note in flight.notes)
    assert all(ROUTE.fence.contains(flight.local(v.position)[:2]) for _, v, _ in flight.log)
    check_smooth(flight)


@pytest.mark.parametrize('gap_s', [0.4, 0.9])
def test_after_a_gap_in_the_telemetry_the_setpoint_does_not_leap(gap_s):
    flight = Flight()
    flight.run(until=lambda out: out.leg == 2 and out.setpoint.velocity[0] > PLAN.speed - 0.01)
    before = flight.log[-1][2].setpoint.position
    flight.copter.now += gap_s
    after = flight.step().setpoint.position
    assert math.dist(before, after) <= PLAN.speed * 0.2 + 1e-6
    assert flight.run().phase is Phase.DONE


def test_late_positions_do_not_make_the_setpoint_leap():
    """One that is older than the last, and then a regular one again."""
    flight = Flight()
    flight.run(until=lambda out: out.leg == 2 and out.setpoint.velocity[0] > PLAN.speed - 0.01)
    before, now, vehicle = flight.log[-1][2].setpoint.position, flight.copter.now, flight.copter.observe()
    flight.mission.step(now - 0.2, vehicle)
    after = flight.mission.step(now, vehicle).setpoint.position
    assert math.dist(before, after) <= PLAN.speed * DT + 1e-6


def test_a_clock_that_is_set_back_does_not_stop_the_flight():
    flight = Flight()
    flight.run(until=lambda out: out.leg == 2)
    flight.copter.now -= 40
    flight.copter._next_beat -= 40
    flight.run(until=lambda out: out.leg == 3, seconds=20)


def test_recalled_during_the_climb_it_comes_down_at_once():
    """It is still above the place it has left. No climbing to look for the marker first."""
    flight = Flight()
    flight.run(until=lambda _: flight.copter.position[2] > GROUND[2] + 0.5)
    top = flight.copter.position[2] + 1.2  # that much to brake
    assert flight.mission.recall()
    out = flight.step()
    assert out.phase is Phase.TOUCHDOWN and 'landing at once: recalled' in out.note
    assert flight.run().phase is Phase.DONE
    assert max(v.position[2] for _, v, _ in flight.log) < top
    check_smooth(flight)


@pytest.mark.parametrize('height', [3.0, 4.0, 5.0, 5.9])
def test_recalled_at_the_top_of_the_climb_it_goes_no_higher_than_the_route(height):
    flight = Flight(plan=replace(PLAN, climb_speed=3.0))
    flight.run(until=lambda _: flight.copter.position[2] > GROUND[2] + height)
    assert flight.mission.recall()
    assert flight.run().phase is Phase.DONE
    highest = max(flight.local(out.setpoint.position)[2] for _, _, out in flight.log if out.setpoint)
    assert highest < ROUTE.altitude + 0.01


def test_blown_aside_during_the_climb_it_does_not_land_where_it_is():
    """Straight down is only good above the place it has left. Here it could be the neighbours' roof."""
    flight = Flight()
    flight.run(until=lambda _: flight.copter.position[2] > GROUND[2] + 2)
    x, y, z = flight.copter.position
    flight.copter.position = x + 3, y, z
    assert flight.mission.recall()
    assert flight.step().phase is Phase.RETURN
    assert flight.run().phase is Phase.DONE
    assert math.dist(flight.copter.position[:2], flight.pad[:2]) < 0.12


@pytest.mark.parametrize('margin, blown_away', [(5.0, 3.0), (1.0, 1.5), (0.5, 0.8)])
def test_free_ground_is_only_near_home_and_well_inside_the_fence(margin, blown_away):
    """A wide margin does not make the neighbour's garden a landing place, and with a narrow one the
    fence may be nearer than that."""
    fence = Fence(((-20, -20), (20, -20), (20, 20), (-20, 20)), ceiling=12.0, margin=margin)
    flight = Flight(route=Route('field', 6.0, 1, (Waypoint(0, -6),), fence))
    flight.run(until=lambda _: flight.copter.position[2] > GROUND[2] + 2)
    x, y, z = flight.copter.position
    flight.copter.position = x + blown_away, y, z
    assert flight.mission.recall()
    assert flight.step().phase is Phase.RETURN


def test_a_pad_right_at_the_fence_does_not_draw_the_setpoint_any_closer():
    """The marker comes back into sight just as the setpoint brakes above the place where it was."""
    fence = Fence(((-3, -15), (15, -15), (15, 15), (-3, 15)), ceiling=12.0)
    flight = Flight(route=Route('edge', 6.0, 1, (Waypoint(0, -6),), fence), pad=GROUND)
    flight.sees = lambda: flight.pad
    flight.run(until=in_phase(Phase.DESCEND))
    at_the_fence = GROUND[0] - 2.45, GROUND[1], 0.2
    flight.pad = at_the_fence
    flight.step()
    flight.pad = None
    flight.run(until=lambda out: flight.local(out.setpoint.position)[0] < -2.1)
    assert flight.mission.phase is Phase.SEARCH
    flight.pad = at_the_fence
    flight.run()
    assert closest_to_the_fence(flight, fence) >= fence.margin / 2 - 0.01


def test_the_marker_back_in_sight_on_the_way_up_does_not_carry_it_through_the_ceiling():
    route = replace(ROUTE, laps=1, fence=replace(ROUTE.fence, ceiling=6.5))
    flight = Flight(route=route, plan=replace(PLAN, climb_speed=3.0, search_altitude=6.0))
    flight.run(until=lambda out: out.phase is Phase.DESCEND and flight.copter.position[2] < GROUND[2] + 2)
    pad, flight.pad = flight.pad, None
    flight.run(until=lambda out: out.phase is Phase.SEARCH and flight.local(out.setpoint.position)[2] > 4.4)
    flight.pad = pad
    flight.run()
    assert flight.phases.count(Phase.DESCEND) == 2
    highest = max(flight.local(out.setpoint.position)[2] for _, _, out in flight.log if out.setpoint)
    assert highest < route.altitude + 0.15


def test_out_of_time_on_the_way_past_a_wall_it_does_not_cut_the_corner():
    """From where the setpoint is, the way back to the pad is free. From where it can stop, it is not."""
    def past_the_wall(timeout):
        flight = Flight(route=Route('wall', 6.0, 1, (Waypoint(0, -6),), WALL),
                        plan=replace(PLAN, descend_timeout=timeout))
        flight.pad = GROUND[0] + 4, GROUND[1] - 0.35, 0.2
        flight.sees = lambda: flight.pad
        flight.run(until=lambda out: out.setpoint and flight.local(out.setpoint.position)[0] > 1.2)
        return flight

    flight = past_the_wall(PLAN.descend_timeout)
    began = next(now for now, _, out in flight.log if out.phase is Phase.DESCEND)
    flight = past_the_wall(flight.log[-1][0] - began)  # now its time is up with the next step
    flight.pad = GROUND[0] + 1.4, GROUND[1] + 3, 0.2
    assert 'in time' in flight.step().note
    flight.pad = None
    flight.run()
    assert closest_to_the_fence(flight, WALL) >= WALL.margin / 2 - 0.01


def test_a_copter_that_cannot_climb_does_not_start_the_patrol():
    """The altitude of the route is there for a reason: lower down there may be things in the way."""
    flight = Flight()
    flight.copter.fastest = 0.2
    flight.run()
    assert Phase.PATROL not in flight.phases and flight.mission.phase is Phase.DONE
    assert any('landing at once' in note and 'm off' in note for note in flight.notes)


def test_a_copter_that_cannot_keep_up_goes_home():
    flight = Flight()
    flight.run(until=lambda out: out.leg == 1)
    flight.copter.fastest = 0.9
    out = flight.run(until=in_phase(Phase.RETURN))
    assert out.phase is Phase.RETURN and 'm off' in out.note
    assert flight.run().phase is Phase.DONE


@pytest.mark.parametrize('fastest', [0.15, 0.4, 0.9])
def test_a_slow_copter_is_not_pulled_through_the_wall_on_the_way_home(fastest):
    """The setpoint waits at every corner. If it went on alone, the copter would take the short cut."""
    fence = Fence(((-15, -15), (15, -15), (15, 15), (-15, 15),
                   (-15, -2.9), (8.9, -2.9), (8.9, -3.1), (-15, -3.1)), ceiling=12.0)
    around = Waypoint(10, 0), Waypoint(10, -6), Waypoint(-10, -6)
    flight = Flight(route=Route('around the wall', 6.0, 1, around, fence))
    flight.run(until=in_phase(Phase.RETURN))
    flight.copter.fastest = fastest
    assert flight.run(seconds=900).phase is Phase.DONE
    assert min(fence.clearance(flight.local(v.position)[:2]) for _, v, _ in flight.log) > 0.5
    assert math.dist(flight.copter.position[:2], flight.pad[:2]) < 0.2


@pytest.mark.parametrize('phase', [Phase.RETURN, Phase.SEARCH])
@pytest.mark.parametrize('fastest', [0.0, 0.03])  # 2 m a minute is not getting home either
def test_a_copter_that_gets_no_closer_to_home_is_left_to_px4(phase, fastest):
    """In a storm, say. PX4 has a simpler way home, above everything, and takes it when the
    setpoints stop."""
    flight = Flight(pad=None)
    flight.run(until=in_phase(phase))
    x, y, z = flight.copter.position
    flight.copter.position, flight.copter.fastest = (x + 3, y, z), fastest
    out = flight.run()
    assert out.phase is Phase.STOOD_DOWN and 'm off' in out.note and 'PX4' in out.note
    for _ in range(int(1.5 / DT)):
        flight.step()
    assert flight.copter.mode == 'AUTO.RTL'


def test_a_copter_that_is_shaken_by_gusts_is_no_copter_in_trouble():
    """It circles around every place where it should be, 80 cm away, so it is never quite there."""
    flight = Flight()
    flight.copter.shaken = 0.8
    assert flight.run().phase is Phase.DONE
    assert flight.notes.count('going home: route finished') == 1
    assert math.dist(flight.copter.position[:2], flight.pad[:2]) < 1.0


def test_when_it_gives_up_on_a_pad_beside_home_it_lands_at_home():
    """The pad may lie half a metre from the fence. Without the marker nobody should land there."""
    flight = Flight(pad=(GROUND[0] + 1.6, GROUND[1], 0.2))
    flight.sees = lambda: flight.pad if flight.copter.position[2] > GROUND[2] + 4 else None
    assert flight.run().phase is Phase.DONE
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2


def test_what_counts_for_a_landing_is_where_the_copter_is_and_not_the_setpoint():
    """The marker is lost for good, the setpoint is above home, and the wind holds the copter 3 m away."""
    flight = Flight(pad=None)
    flight.sees = lambda: (GROUND[0], GROUND[1], 0.2) if flight.copter.position[2] > GROUND[2] + 4 else None
    flight.run(until=lambda out: 'attempt 3' in out.note)
    x, y, z = flight.copter.position
    flight.sees = lambda: None
    flight.copter.position, flight.copter.fastest = (x + 3, y, z), 0.0
    out = flight.run()
    assert Phase.TOUCHDOWN not in flight.phases and out.phase is Phase.STOOD_DOWN


def test_blown_over_the_fence_it_goes_home():
    flight = Flight()
    flight.run(until=lambda out: out.leg == 1)
    x, y, z = flight.copter.position
    flight.copter.position = (x - 7, y, z)
    out = flight.step()
    assert out.phase is Phase.RETURN and 'outside the fence at east -7' in out.note
    assert flight.run().phase is Phase.DONE


def test_carried_above_the_ceiling_it_goes_home():
    flight = Flight()
    flight.run(until=lambda out: out.leg == 1)
    x, y, _ = flight.copter.position
    flight.copter.position = (x, y, GROUND[2] + 12.5)
    out = flight.step()
    assert out.phase is Phase.RETURN and 'above the ceiling' in out.note


# -- somebody else takes over ------------------------------------------------------------------

@pytest.mark.parametrize('phase', [Phase.TAKEOFF, Phase.PATROL, Phase.RETURN, Phase.SEARCH, Phase.DESCEND,
                                   Phase.TOUCHDOWN])
@pytest.mark.parametrize('mode', ['POSCTL', 'AUTO.RTL', 'AUTO.LOITER'])
def test_hands_off_for_good_when_the_mode_changes(phase, mode):
    flight = Flight(pad=None) if phase is Phase.SEARCH else Flight()
    flight.run(until=in_phase(phase))
    flight.copter.obeys = set()
    flight.copter._pending.clear()
    flight.copter.mode = mode
    out = flight.until_told()
    assert out.phase is Phase.STOOD_DOWN and mode in out.note
    flight.copter.mode = OFFBOARD  # even if the switch goes back
    for _ in range(100):
        out = flight.step()
        assert out.phase is Phase.STOOD_DOWN and out.setpoint is None and out.request is None


def test_disarmed_in_the_air_is_not_a_landing():
    flight = Flight()
    flight.run(until=in_phase(Phase.PATROL))
    flight.copter.armed = False
    assert flight.until_told().phase is Phase.STOOD_DOWN


@pytest.mark.parametrize('height', [0.6, 1.5, 3.0])
@pytest.mark.parametrize('beat', [i / 6 for i in range(6)])
@pytest.mark.parametrize('lost', [0, 1])
def test_disarmed_on_the_way_down_is_not_a_landing_either(height, beat, lost):
    """Not even if the report is lost, and by the next one the copter lies still in the grass."""
    flight = Flight(Copter(beat=beat), pad=None)
    flight.run(until=lambda _: flight.copter.mode == AUTO_LAND
               and flight.copter.position[2] < GROUND[2] + height)
    flight.copter.lost_reports = lost
    flight.copter.advance = lambda out: fall(flight.copter)
    out = flight.run()
    assert out.phase is Phase.STOOD_DOWN and 'motors were switched off' in out.note


def test_motors_that_stop_just_before_the_handover_are_no_landing():
    """The report about it gets lost. By the next one the copter lies still in the grass, and the
    mission has begun to think of landing."""
    flight = Flight()
    flight.run(until=lambda out: out.phase is Phase.DESCEND
               and flight.copter.position[2] < flight.pad[2] + PLAN.commit_height + 0.02)
    flight.sees = lambda: flight.pad  # the last sightings count for half a second
    flight.copter.lost_reports = 1
    flight.copter.advance = lambda out: fall(flight.copter)
    out = flight.run()
    assert Phase.TOUCHDOWN in flight.phases
    assert out.phase is Phase.STOOD_DOWN and 'motors were switched off' in out.note


def test_motors_that_stop_sooner_than_px4_would_stop_them_are_no_landing():
    """PX4 waits for two seconds after a landing. This is one second after it was asked to land."""
    flight = Flight()
    flight.run(until=lambda out: out.request is Request.LAND)
    flight.copter.armed = False
    out = flight.until_told()
    assert out.phase is Phase.STOOD_DOWN and 'motors were switched off' in out.note


@pytest.mark.parametrize('sink', [0.5, 0.55, 0.6, 0.65, 0.7])
def test_a_position_that_drifts_after_the_landing_does_not_undo_it(sink):
    flight = Flight()
    flight.copter.sink, flight.copter.creep = sink, 0.1
    assert flight.run().phase is Phase.DONE


def fall(copter):
    x, y, z = copter.position
    copter.now, copter.armed = copter.now + DT, False
    copter.position = x, y, max(GROUND[2], z - 5 * DT)


@pytest.mark.parametrize('beat', [i / 6 for i in range(6)])
@pytest.mark.parametrize('before_s', [0.1, 0.3, 0.6, 0.9])
def test_a_pilot_who_takes_over_just_before_the_landing_keeps_the_copter(beat, before_s):
    """The report that says so is up to a second away, and PX4 would obey a request for Land mode."""
    def landing_begins():
        flight = Flight(Copter(beat=beat))
        flight.run(until=in_phase(Phase.TOUCHDOWN))
        return flight.copter.now
    moment = landing_begins() - before_s
    flight = Flight(Copter(beat=beat))
    flight.run(until=lambda _: flight.copter.now >= moment)
    flight.copter.mode, flight.copter.by_hand = 'POSCTL', 0.3
    assert flight.run().phase is Phase.STOOD_DOWN
    assert not flight.asked(Request.LAND) and flight.copter.mode == 'POSCTL'


def test_a_landing_that_never_ends_is_handed_over():
    flight = Flight()
    flight.run(until=in_phase(Phase.TOUCHDOWN))
    flight.copter.sink = 0.0
    out = flight.run()
    assert out.phase is Phase.STOOD_DOWN and 'still armed after 120 s' in out.note


# -- landing on the marker ---------------------------------------------------------------------

def test_the_pad_has_moved_since_takeoff():
    flight = Flight()
    flight.run(until=in_phase(Phase.PATROL))
    flight.pad = (GROUND[0] + 1.5, GROUND[1] - 1.0, 0.2)
    flight.run()
    assert flight.mission.phase is Phase.DONE
    assert math.dist(flight.copter.position[:2], flight.pad[:2]) < 0.12
    check_smooth(flight)


@pytest.mark.parametrize('pause', [0.5, 1.5, 3.0])
def test_positions_that_are_missing_do_not_make_a_crash_of_a_landing(pause):
    """For the mission the time stands still meanwhile, but not for the copter."""
    flight = Flight()
    flight.run(until=lambda _: flight.copter.mode == AUTO_LAND and flight.copter.position[2] == GROUND[2])
    for _ in range(int(pause / DT)):
        flight.copter.observe()
        flight.copter.advance(Output(Phase.TOUCHDOWN))
    out = flight.run()
    assert out.phase is Phase.DONE and out.note == 'landed'


def test_a_pad_that_is_carried_off_is_not_followed():
    flight = Flight()
    flight.run(until=in_phase(Phase.DESCEND))

    def walk_away():
        """Somebody walks off with the pad towards the nearest fence, 6 m west of home."""
        x, y, _ = flight.copter.position
        flight.pad = (x - 1.2, y, 0.2)
        return flight.pad
    flight.sees = walk_away
    flight.run()
    assert min(flight.local(v.position)[0] for _, v, _ in flight.log) > -PLAN.pad_range
    assert flight.mission.phase is Phase.DONE
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2, 'not next to whoever took the pad'
    assert any(f'the marker in sight is {PLAN.pad_range:.0f}' in note for note in flight.notes)


def test_a_pad_behind_a_corner_of_the_fence_is_left_alone():
    """A hedge reaches into the yard, with home on one side and now the pad on the other."""
    fence = Fence(((-6, 6), (8, 6), (8, -1.5), (-0.5, -1.5), (-0.5, -2.5), (8, -2.5), (8, -20), (-6, -20)),
                  ceiling=12.0)
    route = Route('hedge', 6.0, 1, (Waypoint(-3, 0), Waypoint(-3, -10)), fence)
    flight = Flight(route=route)
    flight.run(until=in_phase(Phase.PATROL))
    flight.pad = (GROUND[0] + 1.0, GROUND[1] - 3.05, 0.2)
    flight.run()
    assert closest_to_the_fence(flight, fence) >= fence.margin / 2
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2
    assert any('too close to the fence' in note for note in flight.notes)


@pytest.mark.parametrize('first, then', [((-3.6, 3.0), (3.0, 0.5)), ((-2.5, 1.75), (1.0, 4.0))])
def test_a_pad_that_is_carried_around_a_wall_is_not_followed_through_it(first, then):
    """Always in sight. But the straight way to it has to be free, and so has the way home from there:
    first the one is blocked, then the other."""
    fence = Fence(((-15, -15), (15, -15), (15, 1.5), (-1, 1.5), (-1, 2), (15, 2), (15, 15), (-15, 15)),
                  ceiling=12.0)
    flight = Flight(route=Route('wall', 6.0, 1, (Waypoint(0, -6),), fence))
    pads = [(GROUND[0] + east, GROUND[1] + north, 0.2) for east, north in (first, then)]
    flight.sees = lambda: flight.pad
    flight.pad = pads[0]
    flight.run(until=lambda out: out.phase is Phase.DESCEND
               and math.dist(out.setpoint.position[:2], pads[0][:2]) < 0.1)
    flight.pad = pads[1]
    for _ in range(int(6 / DT)):
        flight.step()
    flight.pad = None
    assert flight.run().phase is Phase.DONE
    assert closest_to_the_fence(flight, fence) >= fence.margin / 2 - 0.01


# A wall from the north that ends half a metre before it reaches the line from home to the east.
WALL = Fence(((-15, -15), (15, -15), (15, 15), (2.1, 15), (2.1, 0.5), (1.9, 0.5), (1.9, 15), (-15, 15)),
             ceiling=12.0)


def test_a_pad_that_is_carried_behind_a_wall_does_not_swing_the_setpoint_into_it():
    """The setpoint has momentum. It is on its way past the end of the wall when the pad goes up on
    this side of it, and has to brake in time instead of taking the turn too wide."""
    flight = Flight(route=Route('wall', 6.0, 1, (Waypoint(0, -6),), WALL))
    flight.sees = lambda: flight.pad
    flight.pad = GROUND[0] + 4.0, GROUND[1] - 0.35, 0.2
    flight.run(until=lambda out: out.phase is Phase.DESCEND
               and flight.local(out.setpoint.position)[0] > 1.2)
    flight.pad = GROUND[0] + 1.4, GROUND[1] + 3.0, 0.2
    flight.run()
    assert closest_to_the_fence(flight, WALL) >= WALL.margin / 2 - 0.01


def closest_to_the_fence(flight, fence):
    return min(fence.clearance(flight.local(out.setpoint.position)[:2])
               for _, _, out in flight.log if out.setpoint)


@pytest.mark.parametrize('accel', [0.3, 0.7, 1.5])
def test_the_setpoint_stops_at_the_pad_and_not_behind_it(accel):
    fence = Fence(((-15, 15), (3.6, 15), (3.6, -15), (-15, -15)), ceiling=12.0)
    route = Route('edge', 6.0, 1, (Waypoint(0, -6),), fence)
    flight = Flight(route=route, plan=Plan(accel=accel), pad=(GROUND[0] + 3.0, GROUND[1], 0.2))
    flight.run()
    assert math.dist(flight.copter.position[:2], flight.pad[:2]) < 0.12
    assert closest_to_the_fence(flight, fence) >= 0.6 - 0.02


def test_a_small_print_of_the_marker_is_not_the_pad():
    """A test page somebody has left in the yard: 15 cm instead of 50. It looks like the real marker
    more than three times as far away, so far below the ground."""
    flight = Flight(pad=None)
    flight.sees = lambda: (GROUND[0] + 1, GROUND[1], flight.copter.position[2] - 5.0 / 1.5
                           * (flight.copter.position[2] - GROUND[2]))
    flight.run()
    assert Phase.DESCEND not in flight.phases and any('another size' in note for note in flight.notes)
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2


def test_without_a_marker_it_searches_and_then_lands_where_it_took_off():
    flight = Flight(pad=None)
    flight.run()
    assert Phase.DESCEND not in flight.phases and flight.mission.phase is Phase.DONE
    assert any('no marker in sight' in note for note in flight.notes)
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2
    searching = [now for now, _, out in flight.log if out.phase is Phase.SEARCH]
    assert searching[-1] - searching[0] >= PLAN.search_timeout


def test_it_comes_down_only_while_it_is_over_the_pad():
    flight = Flight(pad=(GROUND[0] + 2.0, GROUND[1], 0.2))
    flight.run()
    start = None
    for _, vehicle, out in flight.log:
        if out.phase is Phase.DESCEND:
            start = start or out.setpoint.position[2]
            # And without haste: a copter in a hurry leans, and a leaning camera loses the pad.
            assert math.hypot(*out.setpoint.velocity[:2]) <= 1.0 + 1e-6
            height = vehicle.position[2] - flight.pad[2]
            error = math.dist(vehicle.position[:2], flight.pad[:2])
            if out.setpoint.velocity[2] < -0.05 and out.setpoint.position[2] < start - 0.5:
                assert error <= max(0.12, 0.15 * height) + 0.05


def test_pushed_aside_just_above_the_pad_it_lines_up_again_before_landing():
    flight = Flight()
    low = flight.pad[2] + PLAN.commit_height + 0.1
    flight.run(until=lambda out: out.phase is Phase.DESCEND and flight.copter.position[2] < low)
    x, y, z = flight.copter.position
    flight.copter.position = (x + 0.4, y, z - 0.15)  # low enough to land, but beside the marker
    assert flight.step().phase is Phase.DESCEND
    flight.run(until=in_phase(Phase.TOUCHDOWN))
    assert math.dist(flight.copter.position[:2], flight.pad[:2]) <= 0.15


def test_a_lost_marker_is_looked_for_where_it_was_and_not_at_home():
    flight = Flight()
    flight.run(until=in_phase(Phase.PATROL))
    flight.pad = pad = (GROUND[0] + 3.0, GROUND[1], 0.2)
    flight.run(until=lambda out: out.phase is Phase.DESCEND and flight.copter.position[2] < 3)
    flight.pad = None
    flight.run(until=in_phase(Phase.SEARCH))
    flight.run(until=lambda _: flight.copter.position[2] > GROUND[2] + PLAN.search_altitude - 0.3)
    assert math.dist(flight.copter.position[:2], pad[:2]) < 0.3


def test_a_marker_that_does_not_come_back_is_no_place_to_land():
    """Seen for a second, a good way from home: a truck with the same marker, or somebody with the
    pad under the arm. The only ground known to be free is where the copter has taken off."""
    flight = Flight()
    flight.run(until=in_phase(Phase.PATROL))
    flight.pad = pad = (GROUND[0] + 2.2, GROUND[1] - 2.2, 0.2)
    flight.run(until=in_phase(Phase.DESCEND))
    began = flight.copter.now
    flight.sees = lambda: pad if flight.copter.now - began < 1 else None
    flight.run()
    assert flight.mission.phase is Phase.DONE
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2
    check_smooth(flight)


def test_a_marker_covered_at_the_last_moment_is_not_landed_on():
    """Low enough and right above it. But PX4 gets the copter only while the marker is in sight."""
    flight = Flight()
    low = flight.pad[2] + PLAN.commit_height
    flight.run(until=lambda out: out.phase is Phase.DESCEND and flight.copter.position[2] < low)
    flight.pad = None
    flight.run(until=in_phase(Phase.SEARCH), seconds=5)
    assert not flight.asked(Request.LAND)


def test_marker_lost_on_the_way_down_it_climbs_and_tries_again():
    flight = Flight()
    pad = flight.pad
    flight.run(until=lambda out: out.phase is Phase.DESCEND and flight.copter.position[2] < 3)
    flight.pad = None
    flight.run(until=in_phase(Phase.SEARCH))
    lost_at = flight.copter.position[2]
    assert lost_at > 2, 'it must stop going down when it sees nothing'
    flight.run(until=lambda _: flight.copter.position[2] > GROUND[2] + PLAN.search_altitude - 0.3)
    flight.pad = pad
    flight.run()
    assert flight.mission.phase is Phase.DONE
    assert any('attempt 2' in note for note in flight.notes)
    assert math.dist(flight.copter.position[:2], pad[:2]) < 0.12
    check_smooth(flight)


def test_no_fourth_attempt_even_with_the_marker_in_sight():
    """Lost three times on a pad that was moved. At home it is in sight once more."""
    flight = Flight()
    flight.run(until=in_phase(Phase.PATROL))
    flight.pad = pad = (GROUND[0] + 2.8, GROUND[1], 0.2)
    flight.sees = lambda: pad if flight.copter.position[2] > 3.5 else None
    flight.run()
    assert flight.mission.phase is Phase.DONE
    assert flight.phases.count(Phase.DESCEND) == PLAN.attempts
    assert 'no attempts left: landing without it' in flight.notes
    assert math.dist(flight.copter.position[:2], GROUND[:2]) < 0.2


@pytest.mark.parametrize('lean', [0.0, 0.1, -0.1])  # calm; 6 degrees, as in a wind of 8 m/s
@pytest.mark.parametrize('beat', [i / 10 for i in range(10)])
def test_the_first_attempt_is_enough_whenever_px4_reports(beat, lean):
    """Between two reports PX4 cannot be asked to land. The marker must not get lost meanwhile."""
    flight = Flight(Copter(beat=beat))
    flight.lean = lean
    assert flight.run().phase is Phase.DONE
    assert flight.phases.count(Phase.DESCEND) == 1 and not any('marker lost' in n for n in flight.notes)


def test_after_three_failed_attempts_it_lands_without_the_marker():
    flight = Flight()
    pad = flight.pad
    seen = flight.sees
    # Visible from high up, gone as soon as the copter gets close: a pad half under snow.
    flight.sees = lambda: seen() if flight.copter.position[2] > 3.5 else None
    flight.run()
    assert flight.mission.phase is Phase.DONE
    assert flight.phases.count(Phase.DESCEND) == PLAN.attempts
    assert any('marker lost (attempt 3): landing without it' in note for note in flight.notes)
    assert math.dist(flight.copter.position[:2], pad[:2]) < 0.3
    check_smooth(flight)


def test_a_short_flicker_does_not_abort_the_landing():
    flight = Flight()
    seen = flight.sees
    flight.sees = lambda: seen() if (flight.copter.now % 2.0) > 1.0 else None  # off every other second
    flight.run()
    assert flight.phases.count(Phase.DESCEND) == 1 and flight.mission.phase is Phase.DONE


def test_on_a_low_route_it_does_not_climb_to_look_for_the_marker():
    low = replace(ROUTE, altitude=3.0, laps=1, fence=replace(ROUTE.fence, ceiling=3.5))
    flight = Flight(route=low, pad=None)
    flight.run()
    assert max(out.setpoint.position[2] for _, _, out in flight.log if out.setpoint) <= GROUND[2] + 3.0


def test_never_lined_up_it_gives_up_in_time():
    flight = Flight()
    flight.run(until=in_phase(Phase.DESCEND))

    def run_around():
        """The pad goes round home in circles, faster than the copter may follow."""
        angle = 1.5 * flight.copter.now
        return GROUND[0] + 1.5 * math.cos(angle), GROUND[1] + 1.5 * math.sin(angle), 0.2
    flight.sees = run_around
    flight.run(until=in_phase(Phase.SEARCH), seconds=60)
    assert any('could not line up in time' in note for note in flight.notes)
    assert flight.run().phase is Phase.DONE


def test_the_setpoint_waits_for_a_copter_that_sinks_slowly():
    """Otherwise it ends up below the ground, and PX4 touches down while the mission is still aiming."""
    flight = Flight()
    flight.run(until=in_phase(Phase.DESCEND))
    flight.copter.fastest = 0.2
    flight.run(until=in_phase(Phase.TOUCHDOWN))
    for _, vehicle, out in flight.log:
        if out.phase is Phase.DESCEND:
            assert vehicle.position[2] - out.setpoint.position[2] < 0.75  # half a metre and the braking
            assert out.setpoint.position[2] > flight.pad[2] + 0.2
    assert flight.run().phase is Phase.DONE


def test_the_landing_keeps_the_speeds_of_the_plan():
    flight = Flight(plan=Plan(speed=0.4, climb_speed=0.3), pad=(GROUND[0] + 2.5, GROUND[1], 0.2))
    flight.run()
    speeds = [out.setpoint.velocity for _, _, out in flight.log if out.phase is Phase.DESCEND]
    assert max(math.hypot(east, north) for east, north, _ in speeds) == pytest.approx(0.4, abs=0.01)
    assert min(up for _, _, up in speeds) == pytest.approx(-0.3, abs=0.01)


def test_landing_is_handed_to_px4_without_a_gap(normal):
    """Until PX4 has switched, setpoints must keep coming."""
    touchdown = [(v, out) for _, v, out in normal.log if out.phase is Phase.TOUCHDOWN]
    asked = [i for i, (_, out) in enumerate(touchdown) if out.request is Request.LAND]
    assert asked[0] * DT <= 1.0  # with the first report of the mode
    for vehicle, out in touchdown:
        assert (out.setpoint is None) == (vehicle.mode == AUTO_LAND)


def test_one_lap_is_one_lap():
    flight = Flight(route=replace(ROUTE, laps=1))
    flight.run()
    assert max(out.leg for _, _, out in flight.log) == len(ROUTE.waypoints)


def test_the_number_of_laps_does_not_slow_it_down():
    """Laps are planned one at a time. All at once would take seconds, in the air, and PX4 gives up on
    a silent computer after one."""
    flight = Flight(route=replace(ROUTE, laps=50_000))
    longest = 0.0
    while flight.mission.phase is not Phase.PATROL:
        began = time.perf_counter()
        flight.step()
        longest = max(longest, time.perf_counter() - began)
    assert longest < 0.5
    out = flight.run(until=lambda out: out.leg > len(ROUTE.waypoints))
    assert out.leg == len(ROUTE.waypoints) + 1 and out.phase is Phase.PATROL


def test_over_means_silent():
    flight = Flight()
    flight.run()
    assert flight.mission.phase in OVER
    out = flight.step()
    assert out.setpoint is None and out.request is None


# -- all of it, in any order -----------------------------------------------------------------------

@pytest.mark.parametrize('seed', range(60))
def test_the_rules_hold_whatever_happens(seed):
    """Every test above knows what it is looking for. This one does not: random trouble at random
    moments, and the few rules that no trouble is an excuse for."""
    dice = random.Random(seed)
    copter = Copter(battery=dice.uniform(0.5, 1.0), drain=dice.choice([0.0, 0.003, 0.02]), beat=dice.random())
    copter.shaken = dice.choice([0.0, 0.2, 0.5])
    route = dice.choice([replace(ROUTE, laps=1), Route('wall', 6.0, 1, (Waypoint(0, -6),), WALL)])
    flight = Flight(copter, route=route)

    def pilot_takes_over():
        copter.mode, copter._pending = 'POSCTL', []  # what is still under way comes too late

    def pad_is_carried():
        flight.pad = GROUND[0] + dice.uniform(-6, 6), GROUND[1] + dice.uniform(-6, 6), GROUND[2] - 0.2

    def pad_is_covered():
        flight.pad = None

    def report_is_lost():
        copter.lost_reports += 1

    def positions_stop():
        for _ in range(dice.randint(1, 45)):
            copter.advance(Output(flight.mission.phase))

    def gust():
        x, y, z = copter.position
        if z > GROUND[2]:
            copter.position = x + dice.uniform(-2, 2), y + dice.uniform(-2, 2), z

    what_happens = [flight.mission.recall, pilot_takes_over, pad_is_carried, pad_is_carried, pad_is_covered,
                    report_is_lost, positions_stop, gust]
    # Mostly soon after a phase has begun, because that is where the decisions are.
    trouble = [(dice.choice(NORMAL[1:-1]), dice.expovariate(1 / 5), dice.choice(what_happens))
               for _ in range(4)]
    began = {}
    while not flight.mission.over:
        out = flight.step()
        assert copter.now < 700, f'does not end: {out.phase}'
        if out.setpoint:
            *place, height = flight.local(out.setpoint.position)
            assert route.fence.clearance(place) > route.fence.margin / 2 - 0.001
            assert height < route.altitude + 0.11
        if copter.mode == 'POSCTL':
            assert out.request is None
            assert out.setpoint is None or not flight.log[-1][1].fresh  # silent from the first report on
        began.setdefault(out.phase, copter.now)
        for event in [e for e in trouble if copter.now >= began.get(e[0], math.inf) + e[1]]:
            trouble.remove(event)
            event[2]()
    check_smooth(flight)
    if flight.mission.phase is Phase.DONE:
        assert not copter.armed and copter.position[2] == GROUND[2]


# -- settings --------------------------------------------------------------------------------------

@pytest.mark.parametrize('setting, value', [('speed', 0.0), ('climb_speed', -1.5), ('accel', 0.0),
                                            ('turn_rate', 0.0), ('search_timeout', math.nan), ('attempts', 0),
                                            ('return_battery', 0.6), ('takeoff_battery', 1.5),
                                            ('engage_timeout', 3.0)])
def test_settings_that_cannot_work_are_refused_before_takeoff(setting, value):
    with pytest.raises(ValueError, match=setting):
        Plan(**{setting: value})
