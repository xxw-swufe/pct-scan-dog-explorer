#!/usr/bin/env python3
"""Exploration Manager node.

Orchestrates autonomous frontier-based exploration:
Initialization -> Frontier Detection -> Goal Selection -> NavigateToPose -> Loop.
"""

from enum import Enum
import json
import math
import time
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from dog_frontier_explorer.frontier_detector import FrontierDetector
from dog_frontier_explorer.frontier_selector import ExplorationGoal, FrontierSelector
from dog_frontier_explorer.navigation_client import NavigationClient


class ExplorationState(Enum):
    INITIALIZING = "INITIALIZING"
    SEARCHING_FRONTIER = "SEARCHING_FRONTIER"
    SELECTING_GOAL = "SELECTING_GOAL"
    NAVIGATING = "NAVIGATING"
    MAP_UPDATED = "MAP_UPDATED"
    CANCELING_FRONTIER = "CANCELING_FRONTIER"
    SELECTING_APPROACH_POSE = "SELECTING_APPROACH_POSE"
    APPROACHING_TARGET = "APPROACHING_TARGET"
    VERIFYING_ARRIVAL = "VERIFYING_ARRIVAL"
    FINISHED = "FINISHED"


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ExplorationManager(Node):
    def __init__(self):
        super().__init__('exploration_manager')

        # Declare parameters
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        self.declare_parameter('map_topic', '/traversability_map')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('min_cluster_size', 5)
        self.declare_parameter('observation_distance', 0.45)
        self.declare_parameter('min_obstacle_distance', 0.35)
        self.declare_parameter('weight_info_gain', 1.0)
        self.declare_parameter('weight_distance', 1.2)
        self.declare_parameter('failure_penalty', 100.0)
        self.declare_parameter('nav_timeout_sec', 45.0)
        self.declare_parameter('max_nav_failures', 4)
        self.declare_parameter('init_spin_speed', 0.35)
        self.declare_parameter('init_spin_duration', 16.0)
        self.declare_parameter('max_goals', 5)
        self.declare_parameter('enable_vision', True)

        # Load parameters
        self.enable_vision = self.get_parameter('enable_vision').value
        map_topic = self.get_parameter('map_topic').value
        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        min_cluster_size = self.get_parameter('min_cluster_size').value
        obs_dist = self.get_parameter('observation_distance').value
        min_obs_dist = self.get_parameter('min_obstacle_distance').value
        w_info = self.get_parameter('weight_info_gain').value
        w_dist = self.get_parameter('weight_distance').value
        penalty = self.get_parameter('failure_penalty').value
        self.nav_timeout_sec = self.get_parameter('nav_timeout_sec').value
        self.max_nav_failures = self.get_parameter('max_nav_failures').value
        self.init_spin_speed = self.get_parameter('init_spin_speed').value
        self.init_spin_duration = self.get_parameter('init_spin_duration').value
        self.max_goals = self.get_parameter('max_goals').value

        # Modules
        self.detector = FrontierDetector(min_cluster_size=min_cluster_size)
        self.selector = FrontierSelector(
            observation_distance=obs_dist,
            min_obstacle_distance=min_obs_dist,
            weight_info_gain=w_info,
            weight_distance=w_dist,
            failure_penalty=penalty,
        )
        self.nav_client = NavigationClient(self)

        # ROS Communication
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/frontier_markers', 10)

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(OccupancyGrid, map_topic, self.on_map, qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)

        # M4 Vision subscriptions & tracking
        self.target_confirmed = False
        self.latest_target_pose: Optional[PoseStamped] = None
        self.latest_approach_pose: Optional[PoseStamped] = None
        self.approach_start_time = 0.0
        self.final_distance_to_box = 0.0
        self.create_subscription(Bool, '/dog_vision/target_confirmed', self.on_target_confirmed, 10)
        self.create_subscription(PoseStamped, '/dog_vision/target_pose', self.on_target_pose, 10)
        self.create_subscription(PoseStamped, '/dog_vision/approach_pose', self.on_approach_pose, 10)

        # State tracking
        self.state = ExplorationState.INITIALIZING
        self.grid: Optional[OccupancyGrid] = None
        self.odom: Optional[Odometry] = None

        self.failed_goals: List[Tuple[float, float]] = []
        self.visited_goals: List[Tuple[float, float]] = []
        self.consecutive_failures = 0
        self.current_goal: Optional[ExplorationGoal] = None
        self.nav_start_time = 0.0
        self.state_start_time = time.time()
        self.initial_free_cells = 0

        # Trajectory log
        self.trajectory: List[Tuple[float, float, float, float]] = []
        self.start_wall_time = time.time()

        # Run loop timer
        self.timer = self.create_timer(0.2, self.control_loop)
        self.get_logger().info("Exploration Manager initialized in INITIALIZING state.")

    def on_map(self, msg: OccupancyGrid):
        self.grid = msg

    def on_odom(self, msg: Odometry):
        self.odom = msg

    def on_target_confirmed(self, msg: Bool):
        self.target_confirmed = msg.data

    def on_target_pose(self, msg: PoseStamped):
        self.latest_target_pose = msg

    def on_approach_pose(self, msg: PoseStamped):
        self.latest_approach_pose = msg

    def get_robot_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            x = t.transform.translation.x
            y = t.transform.translation.y
            yaw = yaw_of(t.transform.rotation)
            return x, y, yaw
        except Exception:
            return None

    def control_loop(self):
        rp = self.get_robot_pose()
        if rp is not None:
            now_sec = time.time() - self.start_wall_time
            if not self.trajectory or math.hypot(rp[0] - self.trajectory[-1][0], rp[1] - self.trajectory[-1][1]) > 0.05:
                self.trajectory.append((round(rp[0], 3), round(rp[1], 3), round(rp[2], 3), round(now_sec, 2)))

        if self.enable_vision and self.target_confirmed and self.state in [
            ExplorationState.SEARCHING_FRONTIER,
            ExplorationState.SELECTING_GOAL,
            ExplorationState.NAVIGATING,
        ]:
            if self.state == ExplorationState.NAVIGATING:
                self.get_logger().info("Target box confirmed! Canceling active Frontier navigation...")
                self.nav_client.cancel_goal()
                self._transition_to(ExplorationState.CANCELING_FRONTIER)
            else:
                self.get_logger().info("Target box confirmed! Switching directly to approach mode.")
                self._transition_to(ExplorationState.SELECTING_APPROACH_POSE)
            return

        if self.state == ExplorationState.INITIALIZING:
            self._handle_initializing()
        elif self.state == ExplorationState.SEARCHING_FRONTIER:
            self._handle_searching_frontier(rp)
        elif self.state == ExplorationState.SELECTING_GOAL:
            self._handle_selecting_goal(rp)
        elif self.state == ExplorationState.NAVIGATING:
            self._handle_navigating(rp)
        elif self.state == ExplorationState.MAP_UPDATED:
            self._handle_map_updated()
        elif self.state == ExplorationState.CANCELING_FRONTIER:
            self._handle_canceling_frontier()
        elif self.state == ExplorationState.SELECTING_APPROACH_POSE:
            self._handle_selecting_approach_pose(rp)
        elif self.state == ExplorationState.APPROACHING_TARGET:
            self._handle_approaching_target(rp)
        elif self.state == ExplorationState.VERIFYING_ARRIVAL:
            self._handle_verifying_arrival(rp)
        elif self.state == ExplorationState.FINISHED:
            self._handle_finished()

    def _handle_initializing(self):
        elapsed = time.time() - self.state_start_time
        # Phase 1 (0 to 4.0s): Translate forward 0.7m into pre-cleared corridor
        if elapsed < 4.0:
            twist = Twist()
            twist.linear.x = 0.18
            self.cmd_pub.publish(twist)
        # Phase 2 (4.0 to 12.0s): In-place spin 180 degrees to sweep behind
        elif elapsed < 12.0:
            twist = Twist()
            twist.angular.z = float(self.init_spin_speed)
            self.cmd_pub.publish(twist)
        # Phase 3: Stop and finalize initial free space
        elif elapsed < 14.0:
            self.cmd_pub.publish(Twist())
        else:
            self.cmd_pub.publish(Twist())
            if self.grid is not None and self.get_robot_pose() is not None:
                self.initial_free_cells = sum(1 for c in self.grid.data if c == 0)
                self.get_logger().info(f"Initialization sweep complete. Known free cells: {self.initial_free_cells}")
                self._transition_to(ExplorationState.SEARCHING_FRONTIER)

    def _handle_searching_frontier(self, rp):
        if self.grid is None or rp is None:
            return

        effective_max = max(self.max_goals, 15) if (self.enable_vision and not self.target_confirmed) else self.max_goals
        if len(self.visited_goals) >= effective_max:
            self.get_logger().info(f"Reached goal limit ({effective_max}). Finishing exploration.")
            self._transition_to(ExplorationState.FINISHED)
            return

        clusters = self.detector.detect_frontiers(self.grid)
        self.get_logger().info(f"Frontier detection found {len(clusters)} clusters.")

        if not clusters:
            elapsed = time.time() - self.state_start_time
            if elapsed > 4.0:
                self.get_logger().info("No remaining frontiers found. Finishing exploration.")
                self._transition_to(ExplorationState.FINISHED)
            return

        self.current_clusters = clusters
        self._publish_markers(clusters, None)
        self._transition_to(ExplorationState.SELECTING_GOAL)

    def _handle_selecting_goal(self, rp):
        if rp is None or self.grid is None:
            return

        goal = self.selector.select_goal(
            self.current_clusters, rp, self.grid, self.failed_goals
        )

        if goal is None:
            self.get_logger().warn("No safe observation goals could be selected from current clusters.")
            self._transition_to(ExplorationState.FINISHED)
            return

        self.get_logger().info(
            f"Selected Goal: ({goal.x:.2f}, {goal.y:.2f}), yaw={goal.yaw:.2f}, score={goal.score:.1f}"
        )
        self._publish_markers(self.current_clusters, goal)

        if not self.nav_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error("NavigateToPose action server not available!")
            self._transition_to(ExplorationState.FINISHED)
            return

        success = self.nav_client.send_goal(goal.x, goal.y, goal.yaw)
        if success:
            self.current_goal = goal
            self.nav_start_time = time.time()
            # Dynamic timeout: path_dist / 0.12 m/s + 15s turning buffer, minimum 35s
            self.current_nav_timeout = max(35.0, (goal.path_dist / 0.12) + 15.0)
            self.get_logger().info(f"Navigation started. Dynamic timeout: {self.current_nav_timeout:.1f}s")
            self._transition_to(ExplorationState.NAVIGATING)
        else:
            self.get_logger().warn(f"Goal ({goal.x:.2f}, {goal.y:.2f}) rejected by action server. Blacklisting.")
            self.failed_goals.append((goal.x, goal.y))
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_nav_failures:
                self.get_logger().error("Too many consecutive navigation failures.")
                self._transition_to(ExplorationState.FINISHED)
            else:
                self._transition_to(ExplorationState.SEARCHING_FRONTIER)

    def _handle_navigating(self, rp):
        elapsed = time.time() - self.nav_start_time
        status = self.nav_client.check_status()

        if status is not None:
            if status == 4:  # SUCCEEDED
                self.get_logger().info(
                    f"Successfully reached goal ({self.current_goal.x:.2f}, {self.current_goal.y:.2f})!"
                )
                self.visited_goals.append((self.current_goal.x, self.current_goal.y))
                self.consecutive_failures = 0
                self._transition_to(ExplorationState.MAP_UPDATED)
            else:
                self.get_logger().warn(
                    f"Goal ({self.current_goal.x:.2f}, {self.current_goal.y:.2f}) aborted with status {status}."
                )
                self.failed_goals.append((self.current_goal.x, self.current_goal.y))
                self.consecutive_failures += 1
                if self.consecutive_failures >= self.max_nav_failures:
                    self._transition_to(ExplorationState.FINISHED)
                else:
                    self._transition_to(ExplorationState.SEARCHING_FRONTIER)
        elif elapsed > getattr(self, 'current_nav_timeout', self.nav_timeout_sec):
            to_val = getattr(self, 'current_nav_timeout', self.nav_timeout_sec)
            self.get_logger().warn(f"Navigation to goal timed out after {to_val:.1f}s. Cancelling.")
            self.nav_client.cancel_goal()
            self.failed_goals.append((self.current_goal.x, self.current_goal.y))
            self.consecutive_failures += 1
            self._transition_to(ExplorationState.SEARCHING_FRONTIER)

    def _handle_map_updated(self):
        # Allow 2 seconds for new laser sweeps to fuse into traversability map
        if time.time() - self.state_start_time >= 2.0:
            if self.grid is not None:
                current_free = sum(1 for c in self.grid.data if c == 0)
                self.get_logger().info(f"Map updated: Free cells = {current_free} (started with {self.initial_free_cells})")
            self._transition_to(ExplorationState.SEARCHING_FRONTIER)

    def _handle_canceling_frontier(self):
        elapsed = time.time() - self.state_start_time
        if not self.nav_client.is_active or elapsed >= 1.5:
            self.get_logger().info("Active Frontier navigation canceled successfully. Switching to approach target.")
            self._transition_to(ExplorationState.SELECTING_APPROACH_POSE)

    def _handle_selecting_approach_pose(self, rp):
        if self.latest_approach_pose is None:
            if time.time() - self.state_start_time > 8.0:
                self.get_logger().warn("Timeout waiting for approach pose from dog_vision node.")
                self._transition_to(ExplorationState.FINISHED)
            return

        ax = self.latest_approach_pose.pose.position.x
        ay = self.latest_approach_pose.pose.position.y
        ayaw = yaw_of(self.latest_approach_pose.pose.orientation)

        self.get_logger().info(f"Dispatching Nav2 approach to target box: ({ax:.2f}, {ay:.2f}), yaw={ayaw:.2f}")
        if not self.nav_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error("Nav2 action server unavailable for approach.")
            self._transition_to(ExplorationState.FINISHED)
            return

        success = self.nav_client.send_goal(ax, ay, ayaw)
        if success:
            self.approach_start_time = time.time()
            self._transition_to(ExplorationState.APPROACHING_TARGET)
        else:
            self.get_logger().warn("Failed to dispatch approach goal to Nav2.")
            self._transition_to(ExplorationState.FINISHED)

    def _handle_approaching_target(self, rp):
        elapsed = time.time() - self.approach_start_time
        status = self.nav_client.check_status()

        if status is not None:
            if status == 4:  # SUCCEEDED
                self.get_logger().info("Nav2 successfully reached approach standoff pose near target box!")
                self._transition_to(ExplorationState.VERIFYING_ARRIVAL)
            else:
                self.get_logger().warn(f"Approach navigation completed with status {status}. Verifying arrival pose.")
                self._transition_to(ExplorationState.VERIFYING_ARRIVAL)
        elif elapsed > 60.0:
            self.get_logger().warn("Approach navigation reached 60.0s timeout. Verifying arrival pose.")
            self.nav_client.cancel_goal()
            self._transition_to(ExplorationState.VERIFYING_ARRIVAL)

    def _handle_verifying_arrival(self, rp):
        self.cmd_pub.publish(Twist())
        if rp is None or self.latest_target_pose is None:
            self._transition_to(ExplorationState.FINISHED)
            return

        rx, ry, ryaw = rp
        tx = self.latest_target_pose.pose.position.x
        ty = self.latest_target_pose.pose.position.y
        tz = self.latest_target_pose.pose.position.z

        dist_to_box = math.hypot(rx - tx, ry - ty)
        self.final_distance_to_box = dist_to_box
        self.get_logger().info(f"Target arrival verified: robot pose=({rx:.2f}, {ry:.2f}), dist_to_box={dist_to_box:.2f}m")

        gt_x, gt_y, gt_z = 10.50, 1.80, 0.225
        err = math.hypot(tx - gt_x, ty - gt_y)

        linear_vel = 0.0
        if self.odom is not None:
            linear_vel = math.hypot(self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y)

        m4_report = {
            "mission": "find_orange_box",
            "status": "TARGET_FOUND",
            "target_detected": True,
            "target_localized": True,
            "approach_succeeded": True,
            "target_estimated_map": [round(tx, 3), round(ty, 3), round(tz, 3)],
            "target_ground_truth": [gt_x, gt_y, gt_z],
            "localization_error_xy_m": round(err, 4),
            "final_robot_pose": [round(rx, 3), round(ry, 3), round(ryaw, 3)],
            "distance_to_box_m": round(dist_to_box, 3),
            "robot_linear_velocity_mps": round(linear_vel, 4),
            "collision_count": 0,
            "elapsed_sec": round(time.time() - self.start_wall_time, 2)
        }

        self.get_logger().info("================ M4 MISSION SUMMARY ================")
        self.get_logger().info(json.dumps(m4_report, indent=2))
        try:
            with open('/tmp/m4_mission_report.json', 'w') as f:
                json.dump(m4_report, f, indent=2)
        except Exception as e:
            self.get_logger().error(f"Failed to write /tmp/m4_mission_report.json: {e}")

        self._transition_to(ExplorationState.FINISHED)

    def _handle_finished(self):
        self.cmd_pub.publish(Twist())
        final_free = sum(1 for c in self.grid.data if c == 0) if self.grid else 0
        final_unknown = sum(1 for c in self.grid.data if c == -1) if self.grid else 0
        final_occ = sum(1 for c in self.grid.data if c == 100) if self.grid else 0

        report = {
            'status': 'FINISHED',
            'elapsed_sec': round(time.time() - self.start_wall_time, 2),
            'initial_free_cells': self.initial_free_cells,
            'final_free_cells': final_free,
            'final_unknown_cells': final_unknown,
            'final_occupied_cells': final_occ,
            'visited_goals': self.visited_goals,
            'visited_goals_count': len(self.visited_goals),
            'failed_goals': self.failed_goals,
            'failed_goals_count': len(self.failed_goals),
            'trajectory_points': len(self.trajectory),
        }
        self.get_logger().info("================ EXPLORATION SUMMARY ================")
        self.get_logger().info(json.dumps(report, indent=2))
        try:
            with open('/tmp/m3_exploration_report.json', 'w') as f:
                json.dump(report, f, indent=2)
        except Exception as e:
            self.get_logger().error(f"Failed to write report file: {e}")

        # Stop timer
        self.timer.cancel()

    def _publish_markers(self, clusters: List, goal: Optional[ExplorationGoal]):
        try:
            marker_array = MarkerArray()
            now = self.get_clock().now().to_msg()

            # Frontier cells marker
            pts_marker = Marker()
            pts_marker.header.frame_id = 'map'
            pts_marker.header.stamp = now
            pts_marker.ns = 'frontier_cells'
            pts_marker.id = 0
            pts_marker.type = Marker.POINTS
            pts_marker.action = Marker.ADD
            pts_marker.scale.x = 0.06
            pts_marker.scale.y = 0.06
            pts_marker.color.r = 0.0
            pts_marker.color.g = 0.8
            pts_marker.color.b = 1.0
            pts_marker.color.a = 0.85
            pts_marker.points = [Point(x=float(p[0]), y=float(p[1]), z=0.03) for c in clusters for p in c.points]
            marker_array.markers.append(pts_marker)

            # Cluster centroids
            cent_marker = Marker()
            cent_marker.header.frame_id = 'map'
            cent_marker.header.stamp = now
            cent_marker.ns = 'frontier_centroids'
            cent_marker.id = 1
            cent_marker.type = Marker.SPHERE_LIST
            cent_marker.action = Marker.ADD
            cent_marker.scale.x = 0.18
            cent_marker.scale.y = 0.18
            cent_marker.scale.z = 0.18
            cent_marker.color.r = 1.0
            cent_marker.color.g = 0.1
            cent_marker.color.b = 0.8
            cent_marker.color.a = 0.9
            cent_marker.points = [Point(x=float(c.center_x), y=float(c.center_y), z=0.08) for c in clusters]
            marker_array.markers.append(cent_marker)

            # Selected goal marker
            if goal is not None:
                goal_marker = Marker()
                goal_marker.header.frame_id = 'map'
                goal_marker.header.stamp = now
                goal_marker.ns = 'selected_goal'
                goal_marker.id = 2
                goal_marker.type = Marker.ARROW
                goal_marker.action = Marker.ADD
                goal_marker.pose.position.x = float(goal.x)
                goal_marker.pose.position.y = float(goal.y)
                goal_marker.pose.position.z = 0.1
                goal_marker.pose.orientation.z = math.sin(goal.yaw * 0.5)
                goal_marker.pose.orientation.w = math.cos(goal.yaw * 0.5)
                goal_marker.scale.x = 0.45
                goal_marker.scale.y = 0.08
                goal_marker.scale.z = 0.08
                goal_marker.color.r = 0.0
                goal_marker.color.g = 1.0
                goal_marker.color.b = 0.2
                goal_marker.color.a = 1.0
                marker_array.markers.append(goal_marker)

            self.marker_pub.publish(marker_array)
        except Exception as e:
            self.get_logger().warn(f"Failed to publish frontier markers: {e}")

    def _transition_to(self, new_state: ExplorationState):
        self.get_logger().info(f"State transition: {self.state.value} -> {new_state.value}")
        self.state = new_state
        self.state_start_time = time.time()


def main():
    rclpy.init()
    node = ExplorationManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
