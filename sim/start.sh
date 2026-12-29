#!/usr/bin/env bash
# Start the simulated world: Gazebo with the yard, PX4 attached to the copter in it, and the
# bridge to ROS. If any of the three stops, the container stops.
set -euo pipefail
mkdir -p /tmp/px4

export GZ_SIM_RESOURCE_PATH=/sim/models:/opt/px4/models
export GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/px4/gz_plugins
sed "s|<linear_velocity>0 0 0<|<linear_velocity>${WIND:-0 0 0}<|" /sim/worlds/yard.sdf > /tmp/yard.sdf
gz sim -r -s --headless-rendering -v 1 /tmp/yard.sdf &

# PX4_GZ_STANDALONE: Gazebo is already running, do not start another.
# PX4_GZ_MODEL_NAME: fly the copter that is already in the world, do not add one.
# Any PX4 parameter can be set from outside as PX4_PARAM_<NAME>, see compose.yaml.
export PX4_SYS_AUTOSTART=4001 PX4_SIMULATOR=gz PX4_GZ_STANDALONE=1 PX4_GZ_WORLD=yard PX4_GZ_MODEL_NAME=patrol_copter
/opt/px4/bin/px4 -d /opt/px4/etc -w /tmp/px4 2>&1 | tee /tmp/px4.log &

(
  set +u  # ROS's setup script uses variables it has not set
  source /opt/ros/jazzy/setup.bash
  exec ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=/sim/bridge.yaml
) &

wait -n
