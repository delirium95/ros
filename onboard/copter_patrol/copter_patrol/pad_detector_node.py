"""ROS 2 node that looks for the landing pad in the camera image.

    /camera/image_raw, /camera/camera_info  ->  /pad/sighting (geometry_msgs/PointStamped, map)

The camera sees the pad relative to itself. To say where that is on the ground, the node needs
to know where the copter was and how it leaned at the moment the picture was taken, not when
the picture arrived. At 6 m a lean of 5 degrees moves the pad by half a metre. So it asks tf
for the camera's pose at the picture's own time stamp.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from copter_patrol.marker import Camera, MarkerFinder, Sighting


class PadDetector(Node):
    def __init__(self) -> None:
        super().__init__('pad_detector')
        self._finder = MarkerFinder(
            dictionary=self.declare_parameter('dictionary', 'DICT_4X4_50').value,
            marker_id=self.declare_parameter('marker_id', 7).value,
            size_m=self.declare_parameter('marker_size', 0.5).value)
        self._map = self.declare_parameter('map_frame', 'map').value
        self._camera: Camera | None = None
        self._bridge = CvBridge()
        self._waiting: deque[PointStamped] = deque(maxlen=10)  # sightings tf is not ready for yet
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, self)
        self._mount = StaticTransformBroadcaster(self)
        self._mount.sendTransform(self._camera_mount())

        self._sightings = self.create_publisher(PointStamped, '/pad/sighting', 10)
        self._pictures = self.create_publisher(CompressedImage, '/pad/picture/compressed', 1)
        self._pictures_at = 0
        self.create_subscription(CameraInfo, '/camera/camera_info', self._on_calibration,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/image_raw', self._on_image, qos_profile_sensor_data)
        self.create_timer(0.02, self._publish_waiting)

    def _camera_mount(self) -> TransformStamped:
        """How the camera sits on the copter. Its frame is the usual one for images: x to the
        right in the picture, y down, z out of the lens."""
        x, y, z = self.declare_parameter('camera_xyz', [0.0, 0.0, 0.0]).value
        roll, pitch, yaw = (math.radians(a) for a in
                            self.declare_parameter('camera_rpy_deg', [180.0, 0.0, -90.0]).value)
        mount = TransformStamped()
        mount.header.frame_id = 'base_link'
        mount.child_frame_id = 'camera_optical'
        t, q = mount.transform.translation, mount.transform.rotation
        t.x, t.y, t.z = x, y, z
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        q.w, q.x = cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy
        q.y, q.z = cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy
        return mount

    def _on_calibration(self, msg: CameraInfo) -> None:
        if msg.k[0] == 0.0:  # that is how ROS says "not calibrated"
            self.get_logger().warning('the camera is not calibrated: there will be no sightings', once=True)
            return
        self._camera = Camera(np.array(msg.k).reshape(3, 3), np.array(msg.d))

    def _on_image(self, msg: Image) -> None:
        if self._camera is None:
            return
        gray = self._bridge.imgmsg_to_cv2(msg, 'mono8')
        sighting = self._finder.find(gray, self._camera)
        if sighting:
            point = PointStamped()
            point.header = msg.header
            point.point.x, point.point.y, point.point.z = sighting.position
            self._waiting.append(point)
            self._publish_waiting()
        self._publish_picture(msg, gray, sighting)

    def _publish_waiting(self) -> None:
        """A picture can overtake the position that belongs to it, by a few milliseconds."""
        while self._waiting:
            seen = self._waiting[0]
            try:
                camera_pose = self._tf.lookup_transform(
                    self._map, seen.header.frame_id, Time.from_msg(seen.header.stamp))
            except TransformException as e:
                # Usually the position is still on its way. But when sightings pile up it never
                # comes, most likely because the camera and PX4 go by different clocks.
                if len(self._waiting) == self._waiting.maxlen:
                    self.get_logger().warning(f'the marker is in sight but cannot be put on the map: {e}',
                                              throttle_duration_sec=5.0)
                return
            self._waiting.popleft()
            self._sightings.publish(do_transform_point(seen, camera_pose))

    def _publish_picture(self, msg: Image, gray: np.ndarray, sighting: Sighting | None) -> None:
        """What the camera sees with the marker outlined, 3 times a second, if anyone watches."""
        now = Time.from_msg(msg.header.stamp).nanoseconds
        if self._pictures.get_subscription_count() == 0 or now - self._pictures_at < 333_000_000:
            return
        self._pictures_at = now
        picture = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if sighting:
            cv2.polylines(picture, [sighting.corners.astype(np.int32)], True, (60, 200, 60), 2, cv2.LINE_AA)
            right, down, away = sighting.position
            cv2.putText(picture, f'right {right:+.2f}  back {down:+.2f}  below {away:.2f} m', (12, 466),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 200, 60), 2, cv2.LINE_AA)
        out = self._bridge.cv2_to_compressed_imgmsg(picture, 'jpg')
        out.header = msg.header
        self._pictures.publish(out)


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(PadDetector())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
