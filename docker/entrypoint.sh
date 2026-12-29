#!/bin/bash
# Put ROS and this workspace on the path, then become the command.
set -e
source /opt/ros/jazzy/setup.bash
source /ws/install/setup.bash
exec "$@"
