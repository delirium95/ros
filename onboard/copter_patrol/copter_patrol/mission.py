"""The patrol as a state machine: every decision the copter makes, and no ROS.

``patrol_node.py`` calls ``Mission.step`` on every position update from PX4 and passes on
what it returns. Because nothing here needs ROS, a simulator or a clock, a whole flight with
any fault in it runs in a unit test within milliseconds.

    WAIT -> ENGAGE -> TAKEOFF -> PATROL -> RETURN -> SEARCH -> DESCEND -> TOUCHDOWN -> DONE

    PATROL -> RETURN                battery low or unknown, outside the fence, cannot keep up, recalled
    TAKEOFF -> TOUCHDOWN            the same during the climb: straight down again
    DESCEND -> SEARCH               marker lost: climb back and look again
    SEARCH, DESCEND -> TOUCHDOWN    no marker, or enough attempts: PX4 lands without it
    WAIT, ENGAGE -> FAILED          never left the ground
    RETURN, SEARCH -> STOOD_DOWN    gets no closer to home: PX4 has a simpler way, above everything
    any phase -> STOOD_DOWN         PX4 or a pilot has the copter

After STOOD_DOWN the mission stays silent whatever happens, because two pilots on one copter
are worse than none.

Positions are in PX4's local frame as MAVROS gives it: ENU, metres. Time comes from the stamps
of the positions, so a slow simulator slows the mission down with it.
"""
from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import asdict, dataclass

from copter_patrol.area import Point, way_home
from copter_patrol.motion import SHARE, ZERO, Brake, Fly, Hold, Move, Setpoint, Turn, Vec3, glide, wrap_pi
from copter_patrol.route import HOME, Route

OFFBOARD = 'OFFBOARD'    # PX4 follows our setpoints
AUTO_LAND = 'AUTO.LAND'  # PX4 lands on its own
UNNAMED = 'CMODE'        # a mode MAVROS has no name for, as in the very first report

LONGEST_STEP_S = 0.2
CLOCK_SET_BACK_S = 1.0  # a stamp this much older than the last is a corrected clock, not a late message
LOST_POSITION_S = 2.0   # positions missing for so long: whoever said "go" no longer expects a start
FIRST_REQUEST_S = 1.0   # after so many seconds of setpoints PX4 is asked for offboard mode
ANSWER_S = 1.5          # a report this long after a request shows what has come of it
PATIENCE_S = 8.0        # for a copter that does not get to where the setpoint already is
MOTORS_OFF_S = 1.9      # after a landing PX4 waits a little longer before it stops the motors
DRIFT_M = 2.0           # how far off PX4's altitude may be by the end of a flight
AT_HOME_M = 1.0         # this near to where it took off the ground is known to be free
LEAD_M = 0.5            # how far below the copter the setpoint may sink


class Phase(enum.Enum):
    WAIT = 'wait'
    ENGAGE = 'engage'
    TAKEOFF = 'takeoff'
    PATROL = 'patrol'
    RETURN = 'return'
    SEARCH = 'search'
    DESCEND = 'descend'
    TOUCHDOWN = 'touchdown'
    DONE = 'done'
    FAILED = 'failed'
    STOOD_DOWN = 'stood_down'


OVER = frozenset({Phase.DONE, Phase.FAILED, Phase.STOOD_DOWN})
FLYING = frozenset({Phase.TAKEOFF, Phase.PATROL, Phase.RETURN, Phase.SEARCH, Phase.DESCEND,
                    Phase.TOUCHDOWN})


class Request(enum.Enum):
    """What the mission asks PX4 for."""

    OFFBOARD = 'offboard mode'
    ARM = 'arm'
    DISARM = 'disarm'
    LAND = 'land mode'


@dataclass(frozen=True)
class Vehicle:
    position: Vec3
    yaw: float
    armed: bool
    mode: str
    battery: float | None  # 0..1; None when PX4 does not know
    fresh: bool            # PX4 has just reported "armed" and "mode"; otherwise they are up to 1 s old


@dataclass(frozen=True)
class Plan:
    """The numbers behind the decisions. Set from config/patrol.yaml."""

    speed: float = 3.0               # m/s along the route
    climb_speed: float = 1.5
    accel: float = 1.5               # m/s^2, half of what PX4 allows itself
    turn_rate: float = 1.0           # rad/s
    takeoff_battery: float = 0.5     # below this the copter does not start
    return_battery: float = 0.35     # below this it breaks off and goes home
    engage_timeout: float = 20.0     # s to get offboard mode and arming
    search_altitude: float = 5.0     # above home, or the altitude of the route if that is lower
    search_timeout: float = 10.0     # s to look for the marker before landing without it
    pad_range: float = 5.0           # m from home: a marker further away is not the pad
    descend_timeout: float = 40.0
    lost_timeout: float = 2.5        # s without the marker before climbing back to look again
    attempts: int = 3                # descents to try before landing without the marker
    commit_height: float = 1.2       # above the pad: from here PX4 lands, the camera gets too close
    touchdown_timeout: float = 120.0  # s for PX4 to land and to switch the motors off

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not 0 < value < math.inf:
                raise ValueError(f'{name} must be positive, got {value}')
        if not self.return_battery < self.takeoff_battery <= 1:
            raise ValueError(f'return_battery ({self.return_battery:g}) must be below takeoff_battery '
                             f'({self.takeoff_battery:g}), and that at most 1')
        if self.engage_timeout < FIRST_REQUEST_S + ANSWER_S + 1:
            raise ValueError(f'engage_timeout of {self.engage_timeout:g} s leaves no time to ask')


@dataclass(frozen=True)
class Output:
    phase: Phase
    setpoint: Setpoint | None = None  # None: send nothing
    request: Request | None = None
    leg: int = 0                      # number of the patrol leg being flown, from 1
    note: str = ''                    # why the phase has just changed


class Mission:
    def __init__(self, route: Route, plan: Plan) -> None:
        self.phase = Phase.WAIT
        self._route = route
        self._plan = plan
        self._ready = False       # PX4 has reported everything a start depends on
        self._started = False
        self._called_off = ''     # why the flight has to end early, if it has to
        self._home: Vec3 = ZERO
        self._setpoint = Setpoint(ZERO, 0.0)
        self._moves: deque[tuple[int, Move]] = deque()  # (leg number, move)
        self._laps_begun = 0
        self._leg = 0
        self._note = ''
        self._clock = 0.0
        self._last_stamp: float | None = None
        self._phase_began = 0.0
        self._move_began = 0.0
        self._closest = math.inf  # how close the copter has come to the end of the move,
        self._closer_at = 0.0     # and when it was last any closer than before
        self._own_mode = ''       # the mode PX4 is in unless somebody else has changed it
        self._asked: Request | None = None  # what PX4 was asked for last and has not refused
        self._asked_at = 0.0
        self._ever_asked: set[Request] = set()
        self._attempt = 0
        self._pad: Vec3 | None = None  # last known position of the landing pad
        self._pad_seen = 0.0
        self._not_ours = ''       # why the marker in sight is not the pad
        self._heights: deque[tuple[float, float]] = deque()  # (stamp, height) over the end of the landing

    @property
    def over(self) -> bool:
        return self.phase in OVER

    # -- what the operator can ask for ------------------------------------------------------

    def start(self) -> bool:
        """Clear the copter for takeoff. Refused as long as anything is missing: a "go" that
        waits for a battery report would start the motors when nobody expects it any more."""
        if self._started or not self._ready:
            return False
        self._started = True
        return True

    def recall(self) -> bool:
        """Break off the patrol and come home. Before takeoff: do not take off."""
        if not self._started or self.phase not in (Phase.WAIT, Phase.ENGAGE, Phase.TAKEOFF, Phase.PATROL):
            return False
        self._called_off = 'recalled by the operator'
        return True

    # -- what PX4 answers -------------------------------------------------------------------

    def refused(self, request: Request) -> None:
        """PX4 has said no, or the request has not got as far as PX4. Only after this it is asked
        again. If it did arm and is not armed any more, somebody has switched the motors off, and
        must not see them start once more."""
        if self._asked is request:
            self._asked = None

    # -- one decision -----------------------------------------------------------------------

    def step(self, stamp: float, vehicle: Vehicle, pad: Vec3 | None = None) -> Output:
        """``stamp`` is when the vehicle was in this state, in seconds. ``pad`` is where the
        camera sees the landing pad now, None when it does not."""
        gap = stamp - self._last_stamp if self._last_stamp is not None else 0.0
        dt = self._tick(stamp, gap)
        now = self._clock
        self._note = ''
        request = None

        on_the_ground = self.phase in (Phase.WAIT, Phase.ENGAGE)
        if on_the_ground and self._started:
            if gap > LOST_POSITION_S:
                self._called_off = f'no position for {gap:.0f} s'
            elif gap <= -CLOCK_SET_BACK_S:  # the "go" may be minutes old, nobody can tell any more
                self._called_off = 'the clock has been set back'

        if self._lost_control(vehicle):
            armed = 'already armed' if self.phase is Phase.WAIT else f'armed={vehicle.armed}'
            self._enter(Phase.STOOD_DOWN, now, f'PX4 is in {vehicle.mode}, {armed}: hands off')
        elif self.phase in (Phase.TAKEOFF, Phase.PATROL):
            reason = self._reason_to_return(vehicle)
            if reason:
                self._break_off(now, vehicle, reason)

        if self.phase is Phase.WAIT:
            self._wait(now, vehicle)
        if self.phase is Phase.ENGAGE:
            request = self._engage(now, vehicle)
        if self.phase in (Phase.TAKEOFF, Phase.PATROL, Phase.RETURN):
            self._travel(now, vehicle)
        if self.phase is Phase.SEARCH:
            self._search(now, vehicle, self._ours(pad))
        if self.phase is Phase.DESCEND:
            self._descend(now, vehicle, self._ours(pad), dt)
        if self.phase is Phase.TOUCHDOWN:
            request = self._touch_down(now, stamp, vehicle, dt)

        self._ready = (self.phase is Phase.WAIT and vehicle.battery is not None
                       and not vehicle.mode.startswith(UNNAMED))
        px4_lands = self.phase is Phase.TOUCHDOWN and vehicle.mode == AUTO_LAND
        silent = self.over or self.phase is Phase.WAIT or px4_lands
        return Output(self.phase, None if silent else self._setpoint, request,
                      self._leg if self.phase is Phase.PATROL else 0, self._note)

    def _tick(self, stamp: float, gap: float) -> float:
        """Advance the mission's own clock and return by how much.

        It never leaps. After a gap in the positions the setpoint goes on from where it stopped,
        not from where it should have been by now.
        """
        if -CLOCK_SET_BACK_S < gap < 0:
            return 0.0  # a late message: a newer one has been used already
        self._last_stamp = stamp
        dt = min(LONGEST_STEP_S, max(0.0, gap))
        self._clock += dt
        return dt

    # -- phases -----------------------------------------------------------------------------

    def _wait(self, now: float, vehicle: Vehicle) -> None:
        if not self._started:
            return
        if vehicle.battery is None:
            self._enter(Phase.FAILED, now, 'not taking off: battery level unknown')
        elif vehicle.battery < self._plan.takeoff_battery:
            self._enter(Phase.FAILED, now,
                        f'not taking off: battery at {vehicle.battery:.0%} is too low to start')
        else:
            self._own_mode = vehicle.mode
            self._enter(Phase.ENGAGE, now, 'cleared for takeoff')

    def _engage(self, now: float, vehicle: Vehicle) -> Request | None:
        """PX4 takes offboard mode only while setpoints are already arriving, so the first
        second just streams "stay where you are"."""
        if vehicle.mode == OFFBOARD:
            self._own_mode = OFFBOARD
        # Home is where the copter stands when the motors start, not where it stood at the word
        # "go": the estimate may drift meanwhile, and a setpoint a metre away would tip it over.
        if self._asked in (None, Request.OFFBOARD):
            self._home, self._setpoint = vehicle.position, Setpoint(vehicle.position, vehicle.yaw)
        if self._called_off:
            return self._stay_down(now, vehicle)
        if vehicle.armed:
            self._enter(Phase.TAKEOFF, now)
            self._start_moves(now, [(0, self._climb_to(self._route.altitude))])
            return None

        wanted = Request.ARM if vehicle.mode == OFFBOARD else Request.OFFBOARD
        waited, timeout = now - self._phase_began, self._plan.engage_timeout
        if self._asked is wanted:
            # PX4 has not refused, so its next reports should show what it was asked for. If they
            # do not, somebody else has undone it. That is an answer as well.
            if self._answered(now, vehicle):
                self._enter(Phase.FAILED, now, f'not taking off: asked for "{wanted.value}", but PX4 is not '
                                               f'armed and in {vehicle.mode}: has somebody switched it back?')
        elif waited > timeout:
            self._enter(Phase.FAILED, now,
                        f'not taking off: "{wanted.value}" still refused after {timeout:g} s of asking')
        elif waited >= FIRST_REQUEST_S:
            return self._ask(wanted, now, vehicle)
        return None

    def _stay_down(self, now: float, vehicle: Vehicle) -> Request | None:
        """Called off while PX4 is being asked. The motors may be about to start, so listen a
        little longer, and switch them off again if they do."""
        if vehicle.armed:
            if Request.DISARM not in self._ever_asked:
                return self._ask(Request.DISARM, now, vehicle)
            if vehicle.fresh:
                # They still run. PX4 disarms nothing that it believes to be flying, and motors
                # that run on the ground can be enough for that. Then it has to land first.
                self._enter(Phase.TOUCHDOWN, now, f'landing at once: {self._called_off}')
            return None
        if self._asked is not Request.ARM or self._answered(now, vehicle):
            self._enter(Phase.FAILED, now, f'not taking off: {self._called_off}')
        return None

    def _answered(self, now: float, vehicle: Vehicle) -> bool:
        """Is this a report from which to tell what has come of the last request? Time alone tells
        nothing: with the reports lost, the motors may be running all the same."""
        return vehicle.fresh and now - self._asked_at > ANSWER_S

    def _travel(self, now: float, vehicle: Vehicle) -> None:
        if self._follow(now, vehicle):
            return
        if self.phase is Phase.TAKEOFF:
            self._enter(Phase.PATROL, now)
        if self.phase is Phase.RETURN:
            self._enter(Phase.SEARCH, now)
            self._look_around(now, self._home)
        elif self._laps_begun < self._route.laps:
            first_leg = self._laps_begun * len(self._route.waypoints) + 1
            self._laps_begun += 1
            stops = [(w.point, w.hold) for w in self._route.waypoints]
            self._start_moves(now, self._legs(self._setpoint, stops, first_leg))
        else:
            self._go_home(now, 'route finished')

    def _search(self, now: float, vehicle: Vehicle, pad: Vec3 | None) -> None:
        if pad is not None and self._attempt < self._plan.attempts:
            self._attempt += 1
            self._pad, self._pad_seen = pad, now
            self._enter(Phase.DESCEND, now, f'marker in sight, attempt {self._attempt}')
        elif not self._follow(now, vehicle):
            reason = 'no marker in sight' if pad is None else 'no attempts left'
            self._land_without_it(now, vehicle, self._not_ours or reason)

    def _descend(self, now: float, vehicle: Vehicle, pad: Vec3 | None, dt: float) -> None:
        plan = self._plan
        if pad is not None:
            self._pad, self._pad_seen = pad, now
        elif now - self._pad_seen > plan.lost_timeout:
            self._look_again(now, vehicle, self._not_ours or 'marker lost')
            return
        if now - self._phase_began > plan.descend_timeout:
            self._look_again(now, vehicle, 'could not line up in time')
            return

        # Height comes from the camera, not from the altitude estimate: the pad was measured
        # through the same estimate a moment ago, so whatever it has drifted by cancels out.
        x, y, z = vehicle.position
        east, north, height = self._pad[0] - x, self._pad[1] - y, z - self._pad[2]
        error = math.hypot(east, north)
        lined_up = pad is not None and error <= allowed_error(height)
        if lined_up and height <= plan.commit_height:
            # PX4 is asked right after its next report, up to a second from now. The copter stays
            # where it is until then, and it does not matter if the marker leaves the picture.
            self._enter(Phase.TOUCHDOWN, now, f'{height:.2f} m above the marker, {error:.2f} m off')
            return
        wanted = ZERO  # marker out of sight: stop and wait for it
        if pad is not None:
            sx, sy, sz = self._setpoint.position
            sideways = _approach(self._pad[0] - sx, self._pad[1] - sy, min(1.0, plan.speed),
                                 SHARE * plan.accel)
            # Come down only while the copter is over the pad. The allowed error shrinks with
            # the height, so the way down is a funnel. And do not run away from the copter: a
            # setpoint below the ground would make it touch down while we are still aiming.
            down = 0.0
            if lined_up and z - sz < LEAD_M:
                down = min(0.7, plan.climb_speed, max(0.25, 0.35 * height))
            wanted = (*sideways, -down)
        setpoint = glide(self._setpoint, wanted, plan.accel, dt)
        # It has momentum. The pad may be carried around a corner of the fence faster than the
        # setpoint can turn, so it goes on only as long as it can still stop in a good place.
        if not self._in_reach(setpoint.position, Brake(setpoint, SHARE * plan.accel).end.position):
            setpoint = Brake(self._setpoint, plan.accel).at(dt)
        self._setpoint = setpoint

    def _touch_down(self, now: float, stamp: float, vehicle: Vehicle, dt: float) -> Request | None:
        height = vehicle.position[2]
        self._heights.append((stamp, height))
        while len(self._heights) > 1 and stamp - self._heights[1][0] >= MOTORS_OFF_S:
            self._heights.popleft()
        if not vehicle.armed:
            # If this is sooner than PX4 could have landed and switched the motors off, or if the
            # copter was still up in the air so long ago, that was not a landing. The stamps tell
            # how long: the mission's own clock stands still while positions are missing.
            before, height_before = self._heights[0]
            if Request.DISARM in self._ever_asked:
                self._enter(Phase.FAILED, now, f'not taking off: {self._called_off}')
            elif stamp - before >= MOTORS_OFF_S and height_before - height < 0.3:
                self._enter(Phase.DONE, now, 'landed')
            else:
                self._enter(Phase.STOOD_DOWN, now, 'the motors were switched off before it had landed')
            return None
        if now - self._phase_began > self._plan.touchdown_timeout:
            self._enter(Phase.STOOD_DOWN, now, f'PX4 is in {vehicle.mode} and still armed after '
                                               f'{self._plan.touchdown_timeout:g} s of landing')
            return None
        # Setpoints keep coming until PX4 has switched: a gap would look like a dead companion
        # computer, and PX4 would start its failsafe instead of the landing.
        self._setpoint = Brake(self._setpoint, self._plan.accel).at(dt)
        return None if vehicle.mode == AUTO_LAND else self._ask(Request.LAND, now, vehicle)

    # -- decisions shared by phases -----------------------------------------------------------

    def _ask(self, request: Request, now: float, vehicle: Vehicle) -> Request | None:
        """Ask PX4 for something, but only right after it has reported its mode, once a second.

        PX4 obeys the last request whoever has taken over since. On an old report we might take the
        copter back from a pilot without knowing that there is one.
        """
        if not vehicle.fresh:
            return None
        if self._asked is not request:
            self._asked, self._asked_at = request, now
        self._ever_asked.add(request)
        return request

    def _lost_control(self, vehicle: Vehicle) -> bool:
        if self.phase is Phase.WAIT:
            # Armed before we have asked for anything. Most likely this process died in the air
            # and was restarted: what it would take for home is some point in the sky.
            return vehicle.armed
        if self.phase is Phase.ENGAGE:
            # We ask for offboard mode and arm only in it. Anything else is somebody else.
            if vehicle.armed:
                return vehicle.mode != OFFBOARD or Request.ARM not in self._ever_asked
            return vehicle.mode not in (OFFBOARD, self._own_mode)
        if self.phase is Phase.TOUCHDOWN:
            return vehicle.armed and vehicle.mode not in (OFFBOARD, AUTO_LAND)
        return self.phase in FLYING and (not vehicle.armed or vehicle.mode != OFFBOARD)

    def _reason_to_return(self, vehicle: Vehicle) -> str:
        if self._called_off:
            return self._called_off
        if vehicle.battery is None:
            return 'battery level unknown'
        if vehicle.battery <= self._plan.return_battery:
            return f'battery at {vehicle.battery:.0%}'
        x, y, z = self._from_home(vehicle.position)
        if not self._route.fence.contains((x, y)):
            return f'outside the fence at east {x:.1f}, north {y:.1f}'
        if z > self._route.fence.ceiling:
            return f'above the ceiling at {z:.1f} m'
        return ''

    def _break_off(self, now: float, vehicle: Vehicle, reason: str) -> None:
        east, north, _ = self._from_home(vehicle.position)
        if self.phase is Phase.TAKEOFF and math.hypot(east, north) < min(AT_HOME_M, self._route.fence.margin):
            self._enter(Phase.TOUCHDOWN, now, f'landing at once: {reason}')
        else:
            self._go_home(now, reason)

    def _go_home(self, now: float, reason: str) -> None:
        """Stop, then take the shortest allowed way home.

        The way starts from the setpoint and not from the copter. The setpoint has never left
        a checked leg, so there always is one, even if the wind has pushed the copter out.
        """
        brake = Brake(self._setpoint, self._plan.accel)
        start = self._from_home(brake.end.position)[:2]
        points = way_home(start, HOME, self._route.points, self._route.fence)
        self._enter(Phase.RETURN, now, f'going home: {reason}')
        self._start_moves(now, [(0, brake), *self._legs(brake.end, [(p, 0.0) for p in points])])

    def _look_around(self, now: float, over: Vec3) -> None:
        """Go to the search altitude over a point and wait there for the marker to appear."""
        brake = Brake(self._setpoint, self._plan.accel)
        if not self._in_reach(brake.end.position, over):
            over = self._home
        altitude = min(self._plan.search_altitude, self._route.altitude)
        target = (over[0], over[1], self._home[2] + altitude)
        fly = Fly(brake.end.position, target, brake.end.yaw, self._plan.climb_speed, self._plan.accel)
        self._start_moves(now, [(0, brake), (0, fly), (0, Hold(fly.end, self._plan.search_timeout))])

    def _look_again(self, now: float, vehicle: Vehicle, reason: str) -> None:
        if self._attempt < self._plan.attempts:
            self._enter(Phase.SEARCH, now, reason)
            self._look_around(now, self._pad)
        else:
            self._land_without_it(now, vehicle, f'{reason} (attempt {self._attempt})')

    def _land_without_it(self, now: float, vehicle: Vehicle, reason: str) -> None:
        """Land here if this is where the copter has taken off. If not, go there first: no other
        ground is known to be free."""
        east, north, _ = self._from_home(vehicle.position)
        if math.hypot(east, north) <= AT_HOME_M:
            self._enter(Phase.TOUCHDOWN, now, f'{reason}: landing without it')
        else:
            self._enter(Phase.SEARCH, now, f'{reason}: back to where it took off')
            self._look_around(now, self._home)

    def _ours(self, pad: Vec3 | None) -> Vec3 | None:
        """The marker in sight, unless it cannot be the landing pad or cannot be reached safely."""
        self._not_ours = ''
        if pad is None:
            return None
        east, north, up = self._from_home(pad)
        if math.hypot(east, north) > self._plan.pad_range:
            self._not_ours = f'the marker in sight is {math.hypot(east, north):.1f} m from home'
        elif abs(up) > DRIFT_M:  # a smaller print looks like the real one further away
            self._not_ours = f'the marker in sight is of another size: it seems to be at {up:+.1f} m'
        elif not self._in_reach(self._setpoint.position, pad):
            self._not_ours = 'the marker in sight is too close to the fence, or behind it'
        return None if self._not_ours else pad

    def _in_reach(self, here: Vec3, there: Vec3) -> bool:
        """Is the straight way there free, and the straight way home from there? Around the pad the
        copter may come closer to the fence than on the route, but only by half of the margin, and
        not higher than on the route."""
        route, (east, north, up) = self._route, self._from_home(there)
        return up <= route.altitude + 0.1 and all(
            route.fence.allows(a, (east, north), route.fence.margin / 2)
            for a in (self._from_home(here)[:2], HOME))

    # -- moves --------------------------------------------------------------------------------

    def _climb_to(self, altitude: float) -> Fly:
        x, y, z = self._home
        return Fly(self._home, (x, y, z + altitude), self._setpoint.yaw,
                   self._plan.climb_speed, self._plan.accel)

    def _legs(self, start: Setpoint, stops: list[tuple[Point, float]],
              first: int = 1) -> list[tuple[int, Move]]:
        """For every stop: turn to face it, fly there, wait. The altitude stays as it is."""
        moves: list[tuple[int, Move]] = []
        position, yaw = start.position, start.yaw
        for number, ((east, north), hold) in enumerate(stops, first):
            target = (self._home[0] + east, self._home[1] + north, position[2])
            if math.dist(position, target) > 0.5:  # too close to have a direction to face
                turn_to = math.atan2(target[1] - position[1], target[0] - position[0])
                moves.append((number, Turn(position, yaw, turn_to, self._plan.turn_rate)))
                yaw = turn_to
            fly = Fly(position, target, yaw, self._plan.speed, self._plan.accel)
            moves.append((number, fly))
            if hold:
                moves.append((number, Hold(fly.end, hold)))
            position = target
        return moves

    def _start_moves(self, now: float, moves: list[tuple[int, Move]]) -> None:
        self._moves = deque(moves)
        self._move_began, self._closest = now, math.inf

    def _follow(self, now: float, vehicle: Vehicle) -> bool:
        """Move the setpoint along the queue. False once the copter has done every move."""
        while self._moves:
            self._leg, move = self._moves[0]
            elapsed = now - self._move_began
            self._setpoint = move.at(elapsed)
            late = elapsed - move.duration
            off = move.off(vehicle.position, vehicle.yaw)
            # Shaken by gusts it is never quite there. So the later it is, the less we insist, down
            # to twice as far off as usual.
            if late < 0 or off > 1 + min(1.0, late / PATIENCE_S):
                self._be_patient(now, vehicle, move, off, late)
                return True
            self._moves.popleft()
            self._move_began = now
        return False

    def _be_patient(self, now: float, vehicle: Vehicle, move: Move, off: float, late: float) -> None:
        """The setpoint waits at the end of a move until the copter is there as well. If it went on
        alone, the copter would cut the corner, and around that corner there is a building."""
        if late <= 0 or off < self._closest - 1:
            self._closest, self._closer_at = off, now
        away = (f'{math.dist(vehicle.position, move.end.position):.1f} m off and turned '
                f'{abs(math.degrees(wrap_pi(vehicle.yaw - move.end.yaw))):.0f} degrees away')
        if self.phase in (Phase.TAKEOFF, Phase.PATROL):
            if late > PATIENCE_S:
                self._called_off = f'cannot keep up, {away}'
        elif now - self._closer_at > PATIENCE_S:
            # On the way home it may take its time, but it has to get closer. PX4 has a simpler
            # way home, above everything, and takes it as soon as the setpoints stop.
            self._enter(Phase.STOOD_DOWN, now, f'gets no closer to home, {away}: over to PX4')

    # -- helpers ------------------------------------------------------------------------------

    def _from_home(self, position: Vec3) -> Vec3:
        """The route and the fence count from home, PX4 from where it was switched on."""
        (x, y, z), (home_x, home_y, home_z) = position, self._home
        return x - home_x, y - home_y, z - home_z

    def _enter(self, phase: Phase, now: float, note: str = '') -> None:
        self.phase = phase
        self._phase_began = now
        self._note = note


def allowed_error(height: float) -> float:
    """How far off the pad centre the copter may be at this height and still go lower."""
    return max(0.12, 0.15 * height)


def _approach(x: float, y: float, fastest: float, accel: float) -> Point:
    """Velocity towards a point (x, y) away, slow enough to stop there and not behind it."""
    distance = math.hypot(x, y)
    if not distance:
        return 0.0, 0.0
    speed = min(fastest, distance, math.sqrt(accel * distance))
    return x * speed / distance, y * speed / distance
