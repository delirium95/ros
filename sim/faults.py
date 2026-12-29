#!/usr/bin/env python3
"""Make something go wrong at a chosen moment of the flight. Only for the simulator.

    faults.py <phase> <fault>          e.g. faults.py "patrol 2" move_pad
"""
import os
import subprocess
import sys

import rclpy
from mavros_msgs.srv import SetMode
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String


def gazebo(service: str, request_type: str, request: str) -> None:
    # A clean environment, for the same reason as in sim.Dockerfile: with ROS in it, `gz` is
    # another program.
    subprocess.run(['gz', 'service', '-s', f'/world/yard/{service}', '--reqtype', request_type,
                    '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', request],
                   env={'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'GZ_PARTITION': os.environ['GZ_PARTITION']},
                   check=True, timeout=20)


def move_pad(node) -> None:
    """Somebody has carried the pad 1.5 m away."""
    gazebo('set_pose', 'gz.msgs.Pose',
           'name: "landing_pad", position: {x: 1.2, y: -0.9}, orientation: {w: 1}')


def remove_pad(node) -> None:
    """The pad is gone. Snow would do the same to the marker."""
    gazebo('remove', 'gz.msgs.Entity', 'name: "landing_pad", type: MODEL')


def pilot(node) -> None:
    """A pilot flips the mode switch to Hold."""
    client = node.create_client(SetMode, '/mavros/set_mode')
    client.wait_for_service(timeout_sec=10)
    future = client.call_async(SetMode.Request(custom_mode='AUTO.LOITER'))
    rclpy.spin_until_future_complete(node, future, timeout_sec=10)
    if not future.result() or not future.result().mode_sent:
        raise SystemExit('PX4 did not take the mode change')


FAULTS = {f.__name__: f for f in (move_pad, remove_pad, pilot)}


def main() -> None:
    phase, fault = sys.argv[1], FAULTS[sys.argv[2]]
    rclpy.init()
    node = rclpy.create_node('faults')
    seen = []
    node.create_subscription(String, '/patrol/phase', lambda msg: seen.append(msg.data),
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    while phase not in seen:
        rclpy.spin_once(node)
    node.get_logger().warning(f'{phase}: {fault.__doc__}')
    fault(node)


main()
