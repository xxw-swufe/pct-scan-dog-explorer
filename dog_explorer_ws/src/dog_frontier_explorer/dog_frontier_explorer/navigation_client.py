#!/usr/bin/env python3
"""Nav2 NavigateToPose action client wrapper (purely asynchronous)."""

import math
from typing import Optional
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node


class NavigationClient:
    def __init__(self, node: Node, action_name: str = '/navigate_to_pose'):
        self.node = node
        self.client = ActionClient(node, NavigateToPose, action_name)
        self.goal_handle = None
        self.send_future = None
        self.result_future = None
        self.is_active = False
        self.is_accepted: Optional[bool] = None

    def wait_for_server(self, timeout_sec: float = 5.0) -> bool:
        return self.client.wait_for_server(timeout_sec=timeout_sec)

    def send_goal(self, x: float, y: float, yaw: float, frame_id: str = 'map') -> bool:
        if not self.client.server_is_ready():
            return False

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = frame_id
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(yaw * 0.5)
        goal.pose.pose.orientation.w = math.cos(yaw * 0.5)

        self.is_active = True
        self.is_accepted = None
        self.result_future = None

        self.send_future = self.client.send_goal_async(goal)
        self.send_future.add_done_callback(self._on_goal_response)
        return True

    def _on_goal_response(self, future):
        try:
            self.goal_handle = future.result()
            if self.goal_handle and self.goal_handle.accepted:
                self.is_accepted = True
                self.result_future = self.goal_handle.get_result_async()
            else:
                self.is_accepted = False
                self.is_active = False
        except Exception as e:
            self.node.get_logger().error(f"Goal response exception: {e}")
            self.is_accepted = False
            self.is_active = False

    def check_status(self) -> Optional[int]:
        """Returns action status code if done, or None if still running."""
        if not self.is_active:
            return None

        if self.is_accepted is False:
            self.is_active = False
            return 6  # ABORTED

        if self.is_accepted is True and self.result_future is not None and self.result_future.done():
            self.is_active = False
            wrapped = self.result_future.result()
            return wrapped.status if wrapped else 6
        return None

    def cancel_goal(self):
        if self.is_active and self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.is_active = False
