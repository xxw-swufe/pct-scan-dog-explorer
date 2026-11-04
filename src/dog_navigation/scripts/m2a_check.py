#!/usr/bin/env python3
"""Survey a little, then check the projected map and SmacPlanner2D.

This node publishes /cmd_vel itself. Do not run it together with teleop or
scripted_drive. It never starts a controller.
"""

import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy


def grid_value(grid, x, y):
    origin = grid.info.origin.position
    res = grid.info.resolution
    ix = int(math.floor((x - origin.x) / res))
    iy = int(math.floor((y - origin.y) / res))
    if ix < 0 or iy < 0 or ix >= grid.info.width or iy >= grid.info.height:
        return None
    return int(grid.data[iy * grid.info.width + ix])


def yaw_of(pose):
    q = pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Checker(Node):
    def __init__(self):
        super().__init__('m2a_check')
        self.grid = None
        self.odom = None
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(OccupancyGrid, '/projected_map', self.on_map, qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.client = ActionClient(self, ComputePathToPose, '/compute_path_to_pose')

    def on_map(self, msg):
        self.grid = msg

    def on_odom(self, msg):
        self.odom = msg

    def wait_for(self, predicate, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if predicate():
                return True
        return False

    def drive(self, vx, wz, seconds):
        msg = Twist()
        msg.linear.x = vx
        msg.angular.z = wz
        end = time.time() + seconds
        while time.time() < end:
            self.cmd.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
        self.cmd.publish(Twist())

    def plan(self, x, y, use_start=False, start=None):
        if not self.client.wait_for_server(timeout_sec=10.0):
            return {'ok': False, 'error': 'planner action missing'}
        goal = ComputePathToPose.Goal()
        goal.planner_id = 'GridBased'
        goal.use_start = use_start
        goal.goal = self.pose(x, y)
        if use_start and start is not None:
            goal.start = self.pose(*start)
        future = self.client.send_goal_async(goal)
        if not self.wait_for(lambda: future.done(), 5.0):
            return {'ok': False, 'error': 'goal send timeout'}
        handle = future.result()
        if handle is None or not handle.accepted:
            return {'ok': False, 'error': 'goal rejected'}
        result_future = handle.get_result_async()
        if not self.wait_for(lambda: result_future.done(), 8.0):
            return {'ok': False, 'error': 'plan timeout'}
        wrapped = result_future.result()
        status = int(wrapped.status)
        result = wrapped.result
        poses = []
        if result is not None and result.path.poses:
            for pose in result.path.poses:
                poses.append((
                    round(pose.pose.position.x, 3),
                    round(pose.pose.position.y, 3),
                ))
        bad = self.path_violations(result.path.poses if result is not None else [])
        return {
            'ok': status == 4 and len(poses) > 1 and not bad['occupied'] and not bad['unknown'],
            'status': status,
            'poses': len(poses),
            'first': poses[:3],
            'last': poses[-3:],
            'violations': bad,
        }

    def pose(self, x, y):
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.orientation.w = 1.0
        return msg

    def path_violations(self, poses):
        occupied = []
        unknown = []
        if self.grid is None:
            return {'occupied': occupied, 'unknown': unknown}
        yaw = 0.0
        half_l = 0.30
        half_w = 0.20
        for pose in poses:
            x = pose.pose.position.x
            y = pose.pose.position.y
            yaw = yaw_of(pose.pose)
            samples = [(x, y)]
            c, s = math.cos(yaw), math.sin(yaw)
            for lx, ly in ((half_l, half_w), (half_l, -half_w), (-half_l, half_w), (-half_l, -half_w)):
                samples.append((x + c * lx - s * ly, y + s * lx + c * ly))
            for sx, sy in samples:
                value = grid_value(self.grid, sx, sy)
                if value is None or value < 0:
                    unknown.append((round(sx, 2), round(sy, 2), value))
                elif value >= 50:
                    occupied.append((round(sx, 2), round(sy, 2), value))
        return {
            'occupied': occupied[:8],
            'unknown': unknown[:8],
            'occupied_n': len(occupied),
            'unknown_n': len(unknown),
        }


def main():
    rclpy.init()
    node = Checker()
    report = {}
    try:
        if not node.wait_for(lambda: node.odom is not None and node.grid is not None, 30.0):
            report['error'] = 'map or odom missing'
            print(json.dumps(report, indent=2))
            return
        node.drive(0.25, 0.0, 6.0)
        node.drive(0.0, 0.5, 3.2)
        node.drive(0.25, 0.0, 4.0)
        node.drive(0.0, 0.0, 1.0)
        node.wait_for(lambda: False, 2.0)
        grid = node.grid
        samples = {
            'floor_near_start': (1.4, 1.3),
            'south_wall': (1.5, 0.0),
            'low_box': (2.2, 2.0),
            'far_unknown': (12.0, 6.5),
        }
        report['grid'] = {
            'width': grid.info.width,
            'height': grid.info.height,
            'resolution': grid.info.resolution,
            'origin': [grid.info.origin.position.x, grid.info.origin.position.y],
            'frame': grid.header.frame_id,
        }
        report['cells'] = {
            name: {'xy': xy, 'value': grid_value(grid, *xy)}
            for name, xy in samples.items()
        }
        pose = node.odom.pose.pose
        yaw = yaw_of(pose)
        ahead = (
            pose.position.x + 0.8 * math.cos(yaw),
            pose.position.y + 0.8 * math.sin(yaw),
        )
        report['robot'] = {
            'x': pose.position.x,
            'y': pose.position.y,
            'yaw': yaw,
        }
        report['plans'] = {
            'straight_from_robot': node.plan(*ahead, use_start=False),
            'around_low_box': node.plan(3.3, 2.0, use_start=True, start=(1.2, 2.0)),
            'inside_low_box': node.plan(2.2, 2.0, use_start=True, start=(1.2, 1.2)),
            'unknown_room': node.plan(12.0, 6.5, use_start=True, start=(1.4, 1.3)),
            'outside_map': node.plan(30.0, 30.0, use_start=True, start=(1.4, 1.3)),
        }
        print(json.dumps(report, indent=2))
    finally:
        node.cmd.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
