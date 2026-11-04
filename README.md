# dog_explorer_ws · M1 仿真建图

本机运行，不连接机器狗。ROS 2 Jazzy + Gazebo Harmonic（`gz sim` 8.11）。机器狗容器是 Humble，同一套话题以后再移植。

位姿是仿真理想里程计。`map -> odom` 固定为单位变换，**还没有做 SLAM**。

机器人外形用原厂 ZSL-1：长 0.60 m、宽 0.40 m、高 0.60 m。雷达在 `base_link` 前 0.16 m、高 0.50 m，旋转使用 `config_zsibot_zsl_one.yaml` 里的倒装矩阵，不是单位阵。雷达垂直视场按 MID-360 的 -7° 到 52°，最近距离 0.5 m。扫描是规则多层线，不是 Livox 非重复扫描。底盘是 `vx + wz`，没有四足步态。

## 启动

```bash
source /home/w/dog_explorer_ws/scripts/source_m1.bash
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=512M --unit dog-m1 \
  env DISPLAY= QT_QPA_PLATFORM=offscreen \
  ros2 launch dog_sim mapping_demo.launch.py
```

需要看窗口时再加 `gui:=true rviz:=true`，并且不要加 `DISPLAY=`。无窗口时雷达仍用显卡做离屏渲染，进程内存上限 4 GB。

另一个终端手动控制：

```bash
source /home/w/dog_explorer_ws/scripts/source_m1.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p use_sim_time:=true
```

无界面自检：

```bash
ros2 launch dog_sim mapping_demo.launch.py gui:=false rviz:=false scripted_drive:=true
```

## 停止

在启动那个终端按 Ctrl+C。仿真、桥接和 OctoMap 会一起退出。

## 话题

| 话题 | 作用 |
| --- | --- |
| `/lidar/points` | 三维 `PointCloud2` |
| `/odom`、`/tf` | 理想里程计，`map -> odom -> base_link -> lidar_link` |
| `/projected_map` | OctoMap 二维投影，留给以后的 A* |
| `/octomap_binary` | 三维占据地图 |
| `/cmd_vel` | 速度指令 |

IMU 和 RGB-D 只在模型里预留，M1 不接入检测。二维投影丢掉 0.15 m 以下的地面，保留到 1.20 m，避免把地面画成障碍，同时留下矮箱子。
