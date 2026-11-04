# ROS 2 Humble ARM64 独立容器部署指南

## 1. 部署架构设计理念
为了在搭载 Rockchip RK3588S 处理器的真实机器狗上运行自主探索导航栈，同时**严格杜绝破坏原厂预装的 Ubuntu 宿主系统与 Anbot 巡检服务**，采用基于 Docker 的独立隔离容器方案：
- **宿主机环境**: 保留原生操作系统、系统服务、串口守护进程与底层驱动。
- **导航探索容器**: 运行独立 ROS 2 Humble 环境，编译并运行 `dog_mapping`、`dog_traversability`、`dog_navigation`、`dog_frontier_explorer`、`dog_vision`、`dog_hardware_bridge`。
- **通信隔离**: 通过标准 ROS 2 DDS（同一网络或指定 `ROS_DOMAIN_ID`）与硬件驱动节点交互；底盘控制通过 `dog_hardware_bridge` 互斥看门狗严格管控。

## 2. 依赖软件包清单
- **ROS 2 基础核心**: `ros-humble-ros-base`, `rclpy`, `rclcpp`, `tf2_ros`, `tf2_geometry_msgs`
- **建图与可通行性**: `ros-humble-octomap-server`, `ros-humble-octomap-msgs`, `ros-humble-pcl-conversions`, `liboctomap-dev`, `libpcl-dev`
- **Nav2 规划与控制**: `ros-humble-navigation2`, `ros-humble-nav2-smac-planner`, `ros-humble-nav2-regulated-pure-pursuit-controller`, `ros-humble-nav2-collision-monitor`, `ros-humble-nav2-lifecycle-manager`
- **视觉感知与推理**: `ros-humble-vision-msgs`, `python3-opencv`, `python3-numpy`, `python3-scipy`, `onnxruntime` (或 RKNN NPU 驱动 `rknn-toolkit-lite2`)

## 3. 快速启动与构建
```bash
# 1. 交叉构建 ARM64 镜像（在 PC 上执行）
./build_image.sh linux/arm64

# 2. 或构建本地 x86 容器验证（在 PC 上执行）
./build_image.sh linux/amd64

# 3. 挂载工作空间进入容器
./run_container.sh
```

## 4. 容器内多模式编译与启动
在容器内部终端运行：
```bash
# 编译全套可移植包（不包含仿真包 dog_sim）
colcon build --packages-select \
    dog_mapping \
    dog_traversability \
    dog_navigation \
    dog_frontier_explorer \
    dog_vision \
    dog_hardware_bridge

# 加载环境变量
source install/setup.bash

# 离线回放模式启动 (只读安全验证)
ros2 launch dog_hardware_bridge hardware_bridge.launch.py mode:=replay
```
