"""ROS 2 node that flies the mission through MAVROS.

Every decision is made in ``mission.py``. This node only translates: what MAVROS reports
becomes a ``Vehicle``, and the mission's answer becomes a setpoint or a service call.

There is no timer. The mission makes one step per position from PX4, so if positions stop,
setpoints stop as well. PX4 notices the silence within a second and returns home by itself,
which is the right thing for a copter whose computer cannot tell where it is.

Exit code: 0 landed, 1 never took off (or this program has crashed), 2 PX4 or a pilot took over.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import fields, replace

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from mavros_msgs.msg import PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
from rclpy.client import Client
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from copter_patrol.mission import AUTO_LAND, OFFBOARD, Mission, Phase, Plan, Request, Vehicle
from copter_patrol.motion import Setpoint
from copter_patrol.pad import PadTracker
from copter_patrol.route import load_route

EXIT_CODE = {Phase.DONE: 0, Phase.FAILED: 1, Phase.STOOD_DOWN: 2}
BATTERY_SILENCE_S = 10.0  # PX4 reports the battery every 2 s; after this long the level is unknown
LATE_S = 0.2  # positions come 30 times a second; after such a pause things have been held up
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class PatrolNode(Node):
    def __init__(self) -> None:
        super().__init__('patrol')
        route = load_route(self.declare_parameter('route', '').value)
        laps = self.declare_parameter('laps', 0).value
        if laps:  # 0: as many as the route file says
            route = replace(route, laps=laps)
        plan = Plan(**{f.name: self.declare_parameter(f.name, f.default).value for f in fields(Plan)})
        self.mission = Mission(route, plan)
        self._pad = PadTracker()
        self._state: State | None = None
        self._state_is_new = False
        # When things arrived, by a clock of this computer that nobody sets back.
        self._state_at = self._position_at = self._no_pause_since = -math.inf
        self._battery: float | None = None
        self._battery_at: float | None = None  # None: later than the last position
        self._announced = ''

        # MAVROS publishes telemetry "best effort". A default, "reliable" subscriber would
        # never be matched with it and would wait for ever without an error.
        self.create_subscription(State, '/mavros/state', self._on_state, 10)
        self.create_subscription(BatteryState, '/mavros/battery', self._on_battery, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/mavros/local_position/pose', self._on_position,
                                 qos_profile_sensor_data)
        self.create_subscription(PointStamped, '/pad/sighting', self._on_sighting, 10)
        self._setpoints = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self._phase = self.create_publisher(String, '/patrol/phase', LATCHED)
        self._set_mode = self.create_client(SetMode, '/mavros/set_mode')
        self._arm = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.create_service(Trigger, '/patrol/start', self._on_start)
        self.create_service(Trigger, '/patrol/return', self._on_return)

        self.get_logger().info(f'route "{route.name}": {len(route.waypoints)} waypoints, {route.laps} laps, '
                               f'{route.altitude:g} m above home')
        self._autostart = self.declare_parameter('autostart', False).value
        if not self._autostart:
            self.get_logger().info('waiting for /patrol/start')

    # -- what the operator asks for -------------------------------------------------------

    def _on_start(self, _, response: Trigger.Response) -> Trigger.Response:
        response.success = self.mission.start()
        if response.success:
            response.message = 'cleared for takeoff'
        elif self.mission.phase is Phase.WAIT:
            response.message = 'not ready: PX4 has to report its position, its mode and the battery first'
        else:
            response.message = f'already started: {self._announced}'
        return response

    def _on_return(self, _, response: Trigger.Response) -> Trigger.Response:
        response.success = self.mission.recall()
        response.message = 'coming home' if response.success else f'nothing to break off: {self._announced}'
        return response

    # -- what PX4 and the camera report -----------------------------------------------------

    def _on_state(self, msg: State) -> None:
        self._state, self._state_is_new, self._state_at = msg, True, time.monotonic()

    def _on_battery(self, msg: BatteryState) -> None:
        self._battery = msg.percentage if 0 <= msg.percentage <= 1 else None  # NaN: PX4 does not know
        self._battery_at = None

    def _on_sighting(self, msg: PointStamped) -> None:
        p = msg.point
        if math.isfinite(p.x + p.y + p.z):
            self._pad.add(_seconds(msg.header.stamp), (p.x, p.y, p.z))

    def _on_position(self, msg: PoseStamped) -> None:
        now = _seconds(msg.header.stamp)
        if self._battery_at is None:
            self._battery_at = now
        # Without a connection MAVROS says "not armed" of a copter it knows nothing about. It does
        # so once at every start, which matters most when this computer restarts in the air.
        if self._state is None or not self._state.connected or self.mission.over:
            return
        p, q = msg.pose.position, msg.pose.orientation
        if not math.isfinite(p.x + p.y + p.z):
            return  # as good as no position
        arrived = time.monotonic()
        if arrived - self._position_at > LATE_S:
            self._no_pause_since = arrived
        self._position_at = arrived
        if self._autostart:
            self.mission.start()
        battery = self._battery if now - self._battery_at < BATTERY_SILENCE_S else None
        out = self.mission.step(
            now,
            Vehicle(position=(p.x, p.y, p.z), yaw=_yaw(q), armed=self._state.armed,
                    mode=self._state.mode, battery=battery, fresh=self._has_just_reported()),
            self._pad.fix(now))
        self._state_is_new = False
        if out.setpoint:
            self._send(out.setpoint, msg)
        if out.request:
            self._ask(out.request)
        self._announce(f'{out.phase.value} {out.leg}' if out.leg else out.phase.value, out.note)

    def _has_just_reported(self) -> bool:
        """Is this the moment to ask PX4 for something, because it has just said which mode it is in?

        Not if the report was held up on its way here, and it was if the positions were. A pilot may
        have taken over since, and the report that says so may be the next in the queue.
        """
        return self._state_is_new and self._state_at - self._no_pause_since > LATE_S

    # -- what goes back to PX4 --------------------------------------------------------------

    def _send(self, setpoint: Setpoint, position: PoseStamped) -> None:
        msg = PositionTarget()
        msg.header = position.header
        # In spite of the name, the numbers are ENU: MAVROS turns them into PX4's NED itself.
        msg.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
        msg.type_mask = PositionTarget.IGNORE_YAW_RATE
        msg.position.x, msg.position.y, msg.position.z = setpoint.position
        msg.velocity.x, msg.velocity.y, msg.velocity.z = setpoint.velocity
        a = msg.acceleration_or_force
        a.x, a.y, a.z = setpoint.acceleration
        msg.yaw = setpoint.yaw
        self._setpoints.publish(msg)

    def _ask(self, request: Request) -> None:
        self.get_logger().info(f'asking PX4: {request.value}')
        if request in (Request.ARM, Request.DISARM):
            self._call(request, self._arm, CommandBool.Request(value=request is Request.ARM))
        else:
            mode = OFFBOARD if request is Request.OFFBOARD else AUTO_LAND
            self._call(request, self._set_mode, SetMode.Request(custom_mode=mode))

    def _call(self, request: Request, client: Client, call: CommandBool.Request | SetMode.Request) -> None:
        if client.service_is_ready():
            client.call_async(call).add_done_callback(lambda f: self._on_answer(request, f.result()))
        else:  # the call would go nowhere, and nobody would say so
            self._refused(request, 'MAVROS is not listening yet')

    def _on_answer(self, request: Request, answer: CommandBool.Response | SetMode.Response) -> None:
        if isinstance(answer, SetMode.Response):
            if not answer.mode_sent:  # "sent" is all MAVROS says of a mode, not whether PX4 has taken it
                self._refused(request, 'not sent')
        elif not answer.success:
            self._refused(request, f'result {answer.result}')

    def _refused(self, request: Request, why: str) -> None:
        self.get_logger().warning(f'refused: {request.value} ({why})')  # no error yet: it is asked again
        self.mission.refused(request)

    def _announce(self, phase: str, note: str) -> None:
        if phase == self._announced:
            return
        self._announced = phase
        self._phase.publish(String(data=phase))
        log = self.get_logger()
        text = f'phase: {phase}' + (f' ({note})' if note else '')
        (log.warning if self.mission.phase in (Phase.FAILED, Phase.STOOD_DOWN) else log.info)(text)


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec / 1e9


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main() -> None:
    rclpy.init()
    try:
        node = PatrolNode()
    except (ValueError, OSError) as e:  # a route or a setting that must not be flown
        rclpy.try_shutdown()
        sys.exit(f'patrol: not flying: {e}')
    try:
        while not node.mission.over:
            rclpy.spin_once(node)
        code = EXIT_CODE[node.mission.phase]
        for _ in range(5):  # let the last phase reach whoever is listening
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        code = 130
    finally:
        rclpy.try_shutdown()
    sys.exit(code)
