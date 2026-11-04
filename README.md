# Quadruped Explorer Navigation & Autonomous Search

本项目为机器狗三维自主建图、可通行性分析、Frontier 自主探索、目标箱视觉搜索与自主接近全栈工程。

已完成 **M1（三维建图）、M2（三维可通行性与 Nav2 路径跟踪）、M3（Frontier 自主探索）、M4（YOLO 橙色箱检测与自主接近）** 阶段仿真验收，现定版并进入 **M5（可移植部署架构与真机准备）**。

> [!CAUTION]
> **真实机器狗部署安全边界**:
> - 本软件工程在 PC 仿真和独立 Docker 容器内运行，**不侵入、不修改机器狗原厂 Anbot 软件服务**。
> - 未经物理检查和授权前，**严禁向真实硬件下发运动指令**。

---

## 一、工程目录架构 (M5 定版)

```
dog_explorer_ws/
├── src/
│   ├── dog_sim/                 # PC 仿真环境 (Gazebo Harmonic, 16线LiDAR, 物理场景)
│   ├── dog_mapping/             # OctoMap 三维建图配置与服务
│   ├── dog_traversability/      # 三维立柱垂直分类与可通行安全地图 (C++17)
│   ├── dog_navigation/          # Smac 2D A* 全局规划与 RPP 路径跟踪
│   ├── dog_frontier_explorer/   # Frontier 边界探测与自主探索状态机
│   ├── dog_vision/              # YOLOv8n / HSV 检测、深度反投影、ONNX/RKNN 抽象
│   └── dog_hardware_bridge/     # 硬件隔离桥、看门狗、速度钳位、控制权仲裁 (新增)
├── config/
│   ├── sim/                     # 仿真模式配置 (默认)
│   ├── replay/                  # 离线数据回放配置 (只读安全)
│   └── robot/                   # 真机模式配置 (硬使能开关，默认禁用输出)
├── docker/
│   └── humble_arm64/            # Ubuntu 22.04 / ROS 2 Humble ARM64 独立容器
├── scripts/
│   ├── run_sim.bash             # 仿真一键启动
│   ├── run_replay.bash          # 离线回放启动
│   └── run_robot.bash           # 真机启动 (默认禁用底盘输出)
├── docs/
│   ├── 详细流程.md               # 完整技术流程与架构说明
│   └── reports/                 # 阶段验收报告与测试数据
└── README.md
```

---

## 二、运行模式与启动方法

### 1. 仿真模式 (`sim` - 默认)
在 PC 端（Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic）运行全链路仿真：
```bash
./scripts/run_sim.bash
```
包含：Gazebo 房间场景、OctoMap 增量建图、三维可通行分析、Frontier 自动探索、YOLO 搜索橙色箱子并自主靠拢停车。

### 2. 离线回放模式 (`replay`)
利用已录制的 rosbag 传感器数据进行算法测试，**绝对不向任何硬件输出控制指令**：
```bash
./scripts/run_replay.bash
```

### 3. 真实机器人部署模式 (`robot`)
在 RK3588S / 独立 Humble 容器中运行。**默认禁用任何底盘控制输出**：
```bash
# 默认安全观察启动 (enable_real_hardware=false)
./scripts/run_robot.bash false

# 仅在完成传感器接入、看门狗测试和物理架空验收后，方可手动授权使能：
./scripts/run_robot.bash true
```

---

## 三、测试与验证

工作空间包含单元测试与集成测试：
```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

# 运行全工作空间 Python 单元测试 (29 项测试)
pytest src/dog_vision/test src/dog_frontier_explorer/test src/dog_hardware_bridge/test src/dog_navigation/test src/dog_mapping/test src/dog_sim/test

# 运行 C++ 可通行性单元测试 (5 项测试)
./build/dog_traversability/test_classifier
```

---

## 四、真实机器狗部署尚缺条件与下一步 (M6)

1. **真实定位**: 目前仍依赖仿真理想里程计。真机需接入 FAST-LIO 或 Point-LIO 输出独立 `/odom` 与 `/tf`。
2. **彩色视觉**: 原厂相机主要为热成像，需增配 USB RGB-D 相机（如 RealSense D435i）。
3. **底盘协议对接**: 对接四足机器狗底层串口/CAN 协议，由 `dog_hardware_bridge` 严格管控控制权。
