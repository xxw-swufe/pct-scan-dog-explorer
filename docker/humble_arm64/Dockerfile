# ROS 2 Humble ARM64/AMD64 Deployment Container for Quadruped Autonomous Exploration
ARG TARGETPLATFORM=linux/arm64
FROM --platform=$TARGETPLATFORM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble

# Install core build dependencies and system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    python3-colcon-common-extensions \
    python3-pip \
    python3-opencv \
    python3-scipy \
    python3-numpy \
    libpcl-dev \
    liboctomap-dev \
    && rm -rf /var/lib/apt/lists/*

# Install ROS 2 Humble packages for Navigation2, OctoMap, Vision, and Hardware
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-navigation2 \
    ros-humble-nav2-bringup \
    ros-humble-nav2-smac-planner \
    ros-humble-nav2-regulated-pure-pursuit-controller \
    ros-humble-nav2-collision-monitor \
    ros-humble-nav2-lifecycle-manager \
    ros-humble-octomap-server \
    ros-humble-octomap-msgs \
    ros-humble-pcl-conversions \
    ros-humble-vision-msgs \
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*

# Install Python inference runtime
RUN pip3 install --no-cache-dir onnxruntime==1.17.3

# Set workspace directory
WORKDIR /ws

# Source ROS 2 setup in bashrc
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "if [ -f /ws/install/setup.bash ]; then source /ws/install/setup.bash; fi" >> /root/.bashrc

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
