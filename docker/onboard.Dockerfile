# What runs on the copter's companion computer: MAVROS, the marker detector and the mission.
# The same image talks to the simulator and to a real autopilot; only FCU_URL and the camera
# topic change (see compose.yaml).
FROM ros:jazzy-ros-base AS base
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
# MAVROS will not start without the geoid model: it needs it to convert between height above
# mean sea level (what PX4 reports) and height above the ellipsoid (what ROS expects).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      geographiclib-tools \
      ros-jazzy-cv-bridge ros-jazzy-mavros ros-jazzy-rosbag2-storage-mcap ros-jazzy-tf2-geometry-msgs \
      python3-matplotlib python3-numpy python3-opencv python3-pytest python3-yaml \
 && geographiclib-get-geoids egm96-5 \
 && rm -rf /var/lib/apt/lists/*

FROM base
WORKDIR /ws
COPY onboard/ src/
RUN . /opt/ros/jazzy/setup.sh && colcon build --event-handlers console_direct+
COPY docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
ENV PATH=/ws/install/copter_patrol/lib/copter_patrol:$PATH \
    PYTHONUNBUFFERED=1 \
    SHARE=/ws/install/copter_patrol/share/copter_patrol
