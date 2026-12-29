# The stand-in for the real world: PX4 in software-in-the-loop mode, Gazebo with the yard,
# and the bridge that hands the simulated camera to ROS. Nothing in this image flies on a
# real copter; the code that does is in onboard.Dockerfile.
FROM ros:jazzy-ros-base AS base
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
# Mesa's EGL and llvmpipe let Gazebo render the camera without a GPU or a display.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates gnupg lsb-release wget \
 && wget -qO /usr/share/keyrings/gazebo.gpg https://packages.osrfoundation.org/gazebo.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gazebo.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
      > /etc/apt/sources.list.d/gazebo.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      gz-harmonic libegl1 libegl-mesa0 libgl1-mesa-dri \
      ros-jazzy-ros-gz-bridge ros-jazzy-mavros-msgs \
 && rm -rf /var/lib/apt/lists/*

FROM base AS px4
ARG PX4_TAG=v1.18.0
ARG JOBS=4
# The packages PX4's Tools/setup/ubuntu.sh installs for the simulator, without the NuttX
# toolchain: no flight-controller firmware is built here.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bc build-essential ccache cmake cppzmq-dev file git libeigen3-dev libopencv-dev \
      libunwind-dev libxml2-utils ninja-build pkg-config protobuf-compiler python3-dev \
      python3-pip python3-venv rsync unzip zip
RUN git clone --depth 1 --branch ${PX4_TAG} --recurse-submodules --shallow-submodules -j8 \
      https://github.com/PX4/PX4-Autopilot.git /opt/PX4-Autopilot \
 && python3 -m venv /opt/px4-venv \
 && /opt/px4-venv/bin/pip install --no-cache-dir -r /opt/PX4-Autopilot/Tools/setup/requirements.txt
WORKDIR /opt/PX4-Autopilot
RUN PATH=/opt/px4-venv/bin:$PATH CMAKE_BUILD_PARALLEL_LEVEL=${JOBS} make px4_sitl_default \
 && test -x build/px4_sitl_default/bin/px4

FROM base
# Only what PX4 needs to run: the binary, its start-up scripts and the x500 airframe.
COPY --from=px4 /opt/PX4-Autopilot/build/px4_sitl_default/bin /opt/px4/bin
COPY --from=px4 /opt/PX4-Autopilot/build/px4_sitl_default/etc /opt/px4/etc
COPY --from=px4 /opt/PX4-Autopilot/build/px4_sitl_default/src/modules/simulation/gz_plugins/libMotorFailurePlugin.so /opt/px4/gz_plugins/
COPY --from=px4 /opt/PX4-Autopilot/Tools/simulation/gz/models/x500 /opt/px4/models/x500
COPY --from=px4 /opt/PX4-Autopilot/Tools/simulation/gz/models/x500_base /opt/px4/models/x500_base
COPY sim/ /sim/
# Not the ROS entrypoint: with ROS in the environment, `gz` would be the copy that comes with
# ros_gz_bridge, and that one has no simulator in it.
ENTRYPOINT []
CMD ["/sim/start.sh"]
