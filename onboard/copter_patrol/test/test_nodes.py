"""The two ROS nodes, with stand-ins for MAVROS and for the camera. Needs ROS (see `make test`)."""
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy', reason='needs ROS 2')

from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped  # noqa: E402
from mavros_msgs.msg import PositionTarget, State  # noqa: E402
from mavros_msgs.srv import CommandBool, SetMode  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import BatteryState, CameraInfo, Image  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from test_marker import marker_picture  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

from copter_patrol.mission import Phase  # noqa: E402

ROUTE = Path(__file__).parent.parent / 'routes' / 'yard.yaml'
DT = 1 / 30


NODES = []


def start_ros(*parameters):
    rclpy.init(args=['--ros-args', *(arg for p in parameters for arg in ('-p', p))])


def put_up(node):
    NODES.append(node)
    return node


@pytest.fixture(autouse=True)
def stop_ros():
    """Nodes outlive a shutdown. Left alone, they would offer their services to the next test."""
    yield
    while NODES:
        NODES.pop().destroy_node()
    rclpy.try_shutdown()


class FakePx4:
    """MAVROS and PX4 in one: takes the same messages and services, moves to every setpoint."""

    def __init__(self, battery=0.9, listens=True):
        self.node = put_up(rclpy.create_node('fake_px4'))
        self.now, self.position, self.yaw = 1000.0, [2.0, 1.0, 0.3], 0.0
        self.mode, self.armed, self.battery = 'AUTO.LOITER', False, battery
        self.connected = self.reports = True
        self.refusals = 0  # how many times it will still refuse to arm
        self.setpoints, self.modes_asked, self.arming_asked = [], [], []
        self._steps = self._landed = 0
        node = self.node
        self._state = node.create_publisher(State, '/mavros/state', 10)
        self._pose = node.create_publisher(PoseStamped, '/mavros/local_position/pose',
                                           qos_profile_sensor_data)
        self._battery = node.create_publisher(BatteryState, '/mavros/battery', qos_profile_sensor_data)
        node.create_subscription(PositionTarget, '/mavros/setpoint_raw/local', self.setpoints.append, 10)
        if listens:
            self.listen()

    def listen(self):
        self.node.create_service(SetMode, '/mavros/set_mode', self._on_mode)
        self.node.create_service(CommandBool, '/mavros/cmd/arming', self._on_arm)

    def _on_mode(self, request, response):
        self.modes_asked.append(request.custom_mode)
        self.mode, response.mode_sent = request.custom_mode, True
        return response

    def _on_arm(self, request, response):
        self.arming_asked.append(request.value)
        response.success = self.refusals == 0
        if response.success:
            self.armed = request.value
        else:
            self.refusals -= 1
        return response

    def publish(self):
        self.now += DT
        if self._steps % 30 == 0 and self.reports:  # once a second, like the real one
            self.report()
        if self._steps % 60 == 0 and self.battery is not None:
            self._battery.publish(BatteryState(percentage=self.battery))
        self._steps += 1
        pose = PoseStamped()
        pose.header.stamp.sec, pose.header.stamp.nanosec = int(self.now), int(self.now % 1 * 1e9)
        p, q = pose.pose.position, pose.pose.orientation
        p.x, p.y, p.z = self.position
        q.w, q.z = math.cos(self.yaw / 2), math.sin(self.yaw / 2)
        self._pose.publish(pose)

    def report(self):
        if self.connected:
            self._state.publish(State(connected=True, armed=self.armed, mode=self.mode))
        else:
            self._state.publish(State(connected=False, armed=False, mode=''))

    def fly(self):
        if self.armed and self.mode == 'AUTO.LAND':
            self.position[2] = max(0.3, self.position[2] - DT)
            self._landed += self.position[2] == 0.3
            self.armed = self._landed < 60  # two seconds on the ground
        elif self.armed and self.setpoints:
            s = self.setpoints[-1]
            self.position, self.yaw = [s.position.x, s.position.y, s.position.z], s.yaw


class Bench:
    """The patrol node and the fake PX4, one position update at a time."""

    def __init__(self, *parameters, **px4):
        # In a hurry: the fake PX4 jumps to every setpoint, so speed is only a matter of time.
        start_ros(f'route:={ROUTE}', 'laps:=1', 'speed:=12.0', 'climb_speed:=6.0', 'accel:=8.0',
                  'turn_rate:=6.0', *parameters)
        from copter_patrol.patrol_node import PatrolNode
        self.patrol, self.px4 = put_up(PatrolNode()), FakePx4(**px4)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.patrol)
        self.executor.add_node(self.px4.node)
        self.spin(0.5)  # until everybody has found everybody

    def spin(self, seconds):
        end = self.px4.node.get_clock().now().nanoseconds + seconds * 1e9
        while self.px4.node.get_clock().now().nanoseconds < end:
            self.executor.spin_once(timeout_sec=0.01)

    def step(self, count=1):
        for _ in range(count):
            self.px4.publish()
            for _ in range(12):
                self.executor.spin_once(timeout_sec=0.0005)
            self.px4.fly()

    def until(self, phase, most=6000):
        for _ in range(most):
            self.step()
            if self.patrol.mission.phase is phase:
                return
        raise AssertionError(f'still in {self.patrol.mission.phase}, not in {phase}')

    def call(self, service):
        client = self.px4.node.create_client(Trigger, service)
        assert client.wait_for_service(timeout_sec=3)
        future = client.call_async(Trigger.Request())
        self.executor.spin_until_future_complete(future, timeout_sec=3)
        return future.result()


def test_a_whole_flight_through_the_real_topics_and_services():
    bench = Bench('autostart:=true')
    bench.until(Phase.PATROL)
    bench.step(90)
    # The first leg goes 26 m north to south. MAVROS takes ENU, so north is y and it falls.
    leg = bench.px4.setpoints[-1]
    assert leg.position.x == pytest.approx(2.0) and leg.position.y < 0.5
    assert leg.velocity.y < -1 and leg.velocity.x == pytest.approx(0, abs=1e-6)
    assert leg.yaw == pytest.approx(-math.pi / 2)
    assert leg.coordinate_frame == PositionTarget.FRAME_LOCAL_NED
    assert leg.type_mask == PositionTarget.IGNORE_YAW_RATE  # everything else is to be used
    assert leg.header.stamp.sec == int(bench.px4.now)
    bench.until(Phase.DONE)
    assert bench.px4.modes_asked == ['OFFBOARD', 'AUTO.LAND']  # once each: PX4 has obeyed at once


def test_it_waits_for_the_start_service_and_comes_back_on_the_return_service():
    bench = Bench()
    bench.step(60)
    assert not bench.px4.setpoints and not bench.px4.modes_asked
    assert not bench.call('/patrol/return').success  # nothing to come back from
    assert bench.call('/patrol/start').success
    assert not bench.call('/patrol/start').success
    bench.until(Phase.PATROL)
    while bench.px4.position[1] > -10:  # some way down the first leg
        bench.step()
    assert bench.call('/patrol/return').success
    bench.step(2)
    assert bench.patrol.mission.phase is Phase.RETURN
    bench.until(Phase.DONE)
    assert math.dist(bench.px4.position[:2], (2.0, 1.0)) < 0.5


def test_start_is_refused_until_px4_has_reported_everything():
    bench = Bench(battery=None)
    bench.step(60)
    answer = bench.call('/patrol/start')
    assert not answer.success and 'not ready' in answer.message
    bench.px4.battery = 0.9
    bench.step(60)
    assert bench.call('/patrol/start').success


def test_it_asks_to_arm_again_when_px4_refuses_and_only_then():
    bench = Bench('autostart:=true')
    bench.px4.refusals = 2
    bench.until(Phase.TAKEOFF)
    assert bench.px4.arming_asked == [True, True, True]


def test_a_request_made_before_mavros_listens_is_made_again():
    """A call to a service that is not there yet goes nowhere, and nobody says so."""
    bench = Bench('autostart:=true', listens=False)
    bench.step(120)
    assert bench.patrol.mission.phase is Phase.ENGAGE
    bench.px4.listen()
    bench.spin(0.5)
    bench.until(Phase.TAKEOFF, most=120)


@pytest.mark.parametrize('held_up', ['the positions', 'the good positions', 'everything'])
def test_a_report_that_comes_late_is_not_answered(held_up):
    """Meanwhile a pilot may have taken over, and PX4 obeys the last request. It waits for the next one."""
    bench = Bench('autostart:=true')
    bench.until(Phase.ENGAGE)
    bench.px4.reports = False
    bench.step(60)  # now it needs only a report to ask for offboard mode
    if held_up == 'the positions':
        bench.px4.report()
        bench.spin(0.4)
    elif held_up == 'the good positions':
        bench.px4.report()
        position, bench.px4.position = bench.px4.position, [math.nan, 1.0, 0.3]
        for _ in range(5):
            bench.step()
            bench.spin(0.08)
        bench.px4.position = position
    else:           # the link, or this program: it comes all at once
        bench.spin(0.4)
        bench.px4.publish()
        bench.px4.report()
    bench.step(3)
    bench.spin(0.3)
    assert not bench.px4.modes_asked
    bench.step(60)
    bench.px4.report()
    bench.step(3)
    bench.spin(0.3)
    assert bench.px4.modes_asked == ['OFFBOARD']


def test_recalled_while_the_motors_start_it_switches_them_off():
    bench = Bench('autostart:=true')
    while not bench.px4.armed:
        bench.step()
    assert bench.patrol.mission.phase is Phase.ENGAGE  # it has not been told yet
    assert bench.call('/patrol/return').success
    bench.until(Phase.FAILED)
    assert bench.px4.arming_asked == [True, False] and not bench.px4.armed


def test_without_a_connection_the_word_of_mavros_counts_for_nothing():
    """This computer has restarted in the air. The first thing MAVROS says is "not connected, not
    armed", and that must not look like a copter that waits on the ground for its takeoff."""
    bench = Bench('autostart:=true')
    bench.px4.position, bench.px4.armed, bench.px4.mode = [20.0, -20.0, 6.0], True, 'AUTO.RTL'
    bench.px4.connected = False
    bench.step(120)
    assert bench.patrol.mission.phase is Phase.WAIT
    bench.px4.connected = True
    bench.until(Phase.STOOD_DOWN, most=60)
    assert not bench.px4.setpoints and not bench.px4.modes_asked and not bench.px4.arming_asked


def test_a_battery_that_stops_reporting_is_unknown_after_a_while():
    bench = Bench('autostart:=true', 'speed:=2.0')
    bench.until(Phase.PATROL)
    bench.px4.battery = None
    bench.step(int(6 / DT))
    assert bench.patrol.mission.phase is Phase.PATROL  # a lost message or two are no reason
    bench.until(Phase.RETURN, most=int(8 / DT))


def test_it_goes_silent_when_a_pilot_takes_over():
    bench = Bench('autostart:=true')
    bench.until(Phase.PATROL)
    bench.px4.mode = 'POSCTL'
    bench.until(Phase.STOOD_DOWN, most=35)
    bench.spin(0.3)  # until everything that has been sent is there
    sent, asked = len(bench.px4.setpoints), len(bench.px4.modes_asked)
    bench.px4.mode = 'OFFBOARD'
    bench.step(60)
    assert len(bench.px4.setpoints) == sent and len(bench.px4.modes_asked) == asked


def test_no_positions_no_setpoints():
    """PX4 must be able to notice that the computer has lost track of where it is."""
    bench = Bench('autostart:=true')
    bench.until(Phase.PATROL)
    bench.spin(0.3)
    sent = len(bench.px4.setpoints)
    bench.spin(0.5)
    assert len(bench.px4.setpoints) == sent


def test_a_position_that_is_not_a_number_is_no_position():
    bench = Bench('autostart:=true')
    bench.until(Phase.PATROL)
    bench.spin(0.3)
    sent = len(bench.px4.setpoints)
    for _ in range(5):
        bench.px4.position = [math.nan, 1.0, 6.0]
        bench.step()
    bench.spin(0.3)
    assert len(bench.px4.setpoints) == sent


def test_a_sighting_that_is_not_a_number_is_no_sighting():
    bench = Bench('autostart:=true')
    camera = bench.px4.node.create_publisher(PointStamped, '/pad/sighting', 10)
    bench.until(Phase.RETURN)
    for _ in range(1500):
        nowhere = PointStamped()
        nowhere.header.stamp = Time(sec=int(bench.px4.now), nanosec=int(bench.px4.now % 1 * 1e9))
        nowhere.point.x, nowhere.point.y, nowhere.point.z = math.nan, 1.0, 0.3
        camera.publish(nowhere)
        bench.step()
        if bench.patrol.mission.over:
            break
    assert bench.patrol.mission.phase is Phase.DONE
    assert all(math.isfinite(s.position.x + s.position.y + s.position.z) for s in bench.px4.setpoints)


def test_an_unknown_battery_is_not_a_full_one():
    bench = Bench('autostart:=true', battery=math.nan)
    bench.step(60)
    assert bench.patrol.mission.phase is Phase.WAIT and not bench.px4.setpoints


# -- the camera ------------------------------------------------------------------------------------

def rotation(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def quaternion(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def picture_of_the_ground(copter, attitude, pad, mount=(0.12, 0.0, -0.05)):
    """The pad on the ground as the camera sees it, worked out without tf or the node's code.

    The camera looks down. In the copter's body frame (x forward, y left, z up) right in the
    picture is -y, down in the picture is backwards (-x), and away from the lens is -z.
    """
    body = rotation(*attitude)
    camera = np.array(copter) + body @ np.array(mount)
    axes = body @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]).T
    texture = marker_picture()
    half, n = 0.5 / 2 * 4 / 3, texture.shape[0]
    pixels = []
    for east, north in ((-half, half), (half, half), (half, -half), (-half, -half)):
        x, y, z = axes.T @ (np.array(pad) + np.array([east, north, 0]) - camera)
        pixels.append((380 * x / z + 320, 380 * y / z + 240))
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(pixels))
    drawn = cv2.warpPerspective(texture, warp, (640, 480), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full_like(texture, 255), warp, (640, 480))
    return np.where(mask > 127, drawn, 110).astype(np.uint8)


class Eye:
    """The detector node, with a stand-in for the camera and for the copter that carries it."""

    def __init__(self):
        start_ros('camera_xyz:=[0.12, 0.0, -0.05]')
        from copter_patrol.pad_detector_node import PadDetector
        node = put_up(rclpy.create_node('camera'))
        self.seen = []
        self.calibration = [380.0, 0.0, 320.0, 0.0, 380.0, 240.0, 0.0, 0.0, 1.0]
        node.create_subscription(PointStamped, '/pad/sighting', self.seen.append, 10)
        self._images = node.create_publisher(Image, '/camera/image_raw', 10)
        self._infos = node.create_publisher(CameraInfo, '/camera/camera_info', 10)
        self._tf = TransformBroadcaster(node)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(put_up(PadDetector()))
        self.executor.add_node(node)

    def copter_is_at(self, tenths, position, attitude):
        pose = TransformStamped()
        pose.header.frame_id, pose.child_frame_id = 'map', 'base_link'
        pose.header.stamp = stamp(tenths)
        t, q = pose.transform.translation, pose.transform.rotation
        t.x, t.y, t.z = position
        q.x, q.y, q.z, q.w = quaternion(*attitude)
        self._tf.sendTransform(pose)

    def picture(self, tenths, picture):
        self._infos.publish(CameraInfo(k=self.calibration, d=[0.0] * 5))
        image = Image(height=480, width=640, encoding='mono8', step=640, data=picture.tobytes())
        image.header.frame_id, image.header.stamp = 'camera_optical', stamp(tenths)
        self._images.publish(image)

    def spin(self):
        for _ in range(10):
            self.executor.spin_once(timeout_sec=0.002)

    def last_seen(self):
        assert self.seen, 'the pad was never reported'
        assert self.seen[-1].header.frame_id == 'map'
        return self.seen[-1].point.x, self.seen[-1].point.y, self.seen[-1].point.z


def stamp(tenths):
    return Time(sec=50 + tenths // 10, nanosec=tenths % 10 * 100_000_000)


PAD = (10.7, -3.6, 0.1)


@pytest.mark.parametrize('attitude_deg', [(0, 0, 0), (0, 0, 135), (8, -6, 40), (-10, 5, -100)])
def test_the_pad_is_put_in_the_right_place_whatever_way_the_copter_leans(attitude_deg):
    eye, position = Eye(), (10.0, -4.0, 5.0)
    attitude = [math.radians(a) for a in attitude_deg]
    picture = picture_of_the_ground(position, attitude, PAD)
    for i in range(300):
        eye.copter_is_at(i, position, attitude)
        eye.picture(i, picture)
        eye.spin()
        if len(eye.seen) >= 3:
            break
    assert eye.last_seen() == pytest.approx(PAD, abs=0.08)


def test_a_camera_that_is_not_calibrated_sees_no_pad():
    """ROS says so with zeros for a calibration. Taken for numbers, they put the pad at NaN."""
    eye, position = Eye(), (10.0, -4.0, 5.0)
    calibration, eye.calibration = eye.calibration, [0.0] * 9
    picture = picture_of_the_ground(position, (0, 0, 0), PAD)
    for i in range(400):
        eye.copter_is_at(i, position, (0, 0, 0))
        eye.picture(i, picture)
        eye.spin()
        if i == 60:
            assert not eye.seen
            eye.calibration = calibration
        if len(eye.seen) >= 3:
            break
    assert eye.last_seen() == pytest.approx(PAD, abs=0.08)


def test_a_late_picture_belongs_to_the_moment_it_was_taken():
    """The copter has moved on and leans the other way by the time the picture arrives."""
    eye = Eye()
    then = (10.0, -4.0, 5.0), (0.0, math.radians(8), 0.0)
    later = (10.3, -4.0, 5.0), (0.0, math.radians(-8), 0.0)
    picture = picture_of_the_ground(*then, PAD)
    for i in range(0, 300, 2):
        eye.copter_is_at(i, *then)
        eye.copter_is_at(i + 1, *later)
        eye.spin()
        eye.picture(i, picture)
        eye.spin()
        if len(eye.seen) >= 3:
            break
    assert eye.last_seen() == pytest.approx(PAD, abs=0.08)
