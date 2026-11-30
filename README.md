# pct-scan-dog-explorer

面向万为（智身）ZSL-1 四足机器狗 + Livox Mid-360 的 **3D 全局导航 (`PCT-SCAN-ROS2`) + 视觉搜寻 / DWA 局部自主探索 / 透明玻璃融合防撞 (`dog_explorer_ws`)** 全栈代码仓。

---

## 一、仓库分支说明

本仓库按“拆分独立开发 + 合并全栈归档”方式组织为 3 个分支：

| 分支 | 用途 | 目录根结构 |
| :--- | :--- | :--- |
| **`main`**（当前） | **合并全栈工作区**（含两个完整工作空间及对接文档） | `dog_explorer_ws/` + `PCT-SCAN-ROS2/` |
| **`dog-explorer`** | **独立自主探索仓**（来自 `m5-deployment-prep`） | 展开即 `src/dog_vision/...`，支持视觉找锥、DWA 绕障、360° 换点探索、Web 雷盘代价图与在线调参、玻璃视觉融合防撞 |
| **`pct-scan`** | **独立 3D 全局导航仓**（来自 `feat/zsibot-zsl-one-mid360`） | 展开即 `src/`、`scripts/`、`assets/`，支持多层地形图 `.pickle` 3D 全局规划、B 样条局部重规划与 ARM64 机载部署 |

---

## 二、核心模块与特性

### 1. `dog_explorer_ws`（自主探索、视觉检测与 Web 控制台）
- **视觉检测与定位**：RTSP 零累积延迟取流 + YOLO/HSV 路锥检测 + Mid-360 交叉投影 3D 定距。
- **局部避障与探索 (`local_dwa_planner.py`)**：
  - `/livox/imu` 重力对齐 + 自适应平台地面高度提取（适应楼梯抬高平台与窄门框）；
  - IMU + 步态盲区滚动记忆池（近处低矮障碍防踩踏）；
  - 360° 陀螺仪积分环视 + 开阔通路换点探索。
- **Web 监控与调参 (`vision_web_monitor.py`, 端口 `8088`)**：
  - 实时前向视频流 + HTML5 Canvas 2D 雷盘代价图、DWA 候选弧线/最优路径、走廊状态；
  - 在线参数热更新面板 + 遥控手柄一键释放/接管 + 急停。
- **透明玻璃视觉融合 (`glass_fusion.py` + `scripts/glass_risk_bridge.py`)**：
  - 桌面 CUDA 协同推理 `ZSL-GLASS-RISK-v1` → 狗端融合雷达门框估距、高处反光过滤、实体墙防重过滤，输出紫色虚拟玻璃墙进入 DWA 与记忆池，支持无玻璃室内虚拟投放测试。

### 2. `PCT-SCAN-ROS2`（3D 地形图全局导航与机载规划）
- **离线地形图生成**：点云地图 `map.pcd` 生成多层可通行地形图 `tomogram.pickle`。
- **在线 3D 全局规划 (`pct_scan_bridge`)**：支持 `auto_start_from_odom` 自动跟踪实时里程计起点，收到 `/goal_pose` 即刻输出居中偏置的 3D 全局路径 `/pct_path`。
- **局部避障与闭环跟踪 (`scan_planner`)**：融合 `/livox/lidar` 构建局部 3D GridMap，B 样条轨迹重规划并由 `closed_loop_controller` 发布 `/cmd_vel`。

---

## 三、机载联调硬约束（定版契约）

1. **RMW 统一**：全部机载容器统一使用 `RMW_IMPLEMENTATION=rmw_zenoh_cpp`（`ROS_DOMAIN_ID=0`），对接宿主机 `rmw_zenohd`（7447）与 `/livox/lidar`。
2. **底盘控制单口收口**：UDP `43988` 仅由 `vision_web_monitor` 内的 `WanweiDogController` 独占连接并统一做模式仲裁（继承人工急停与控制权释放最高优先级），`PCT-SCAN` 侧关闭 `enable_cmd_vel_bridge`。
3. **ZSL-1 SDK 速度死区与看门狗**：
   - `vx` 死区 `0.05 m/s`、`vy` 死区 `0.10 m/s`、`wz` 死区 `0.02 rad/s`（低于死区直接清零，不强行托举）；
   - `0.3 s` 无新 `/cmd_vel` 自动归零。
4. **后续联调扩展点**：
   - `PCT-SCAN` 侧：`zsibot_odom_adapter` 支持 `slam-loc-system` 的 `map -> odom` TF 组合；增加 `/pct_scan/cancel` 与 `/pct_scan/goal_reached`；
   - `dog_vision` 侧：接入 `/cmd_vel` 订阅仲裁、Web 端 `/goal_pose`（含楼层预设）与 `/pct_path` 显示，并在 `PCT-SCAN` 模式下复用玻璃前向安全拦截。
