"""Unit tests for ChassisSafetyBridge."""

import time
import pytest
import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from dog_hardware_bridge.chassis_safety_bridge import ChassisSafetyBridge


@pytest.fixture(scope='module')
def rclpy_init():
    rclpy.init()
    yield
    rclpy.shutdown()


def test_velocity_clamping(rclpy_init):
    node = ChassisSafetyBridge()
    # Test over-speed forward
    raw = Twist()
    raw.linear.x = 2.0  # limit is 0.30
    raw.angular.z = 1.5  # limit is 0.60
    sanitized = node.sanitize_velocity(raw)
    assert sanitized.linear.x == pytest.approx(0.30)
    assert sanitized.angular.z == pytest.approx(0.60)
    assert sanitized.linear.y == 0.0

    # Test over-speed reverse
    raw.linear.x = -1.0
    raw.angular.z = -2.0
    sanitized = node.sanitize_velocity(raw)
    assert sanitized.linear.x == pytest.approx(-0.30)
    assert sanitized.angular.z == pytest.approx(-0.60)
    node.destroy_node()


def test_hardware_disabled_by_default(rclpy_init):
    node = ChassisSafetyBridge()
    # Default parameters must have enable_real_hardware False
    assert node.enable_real_hardware is False
    assert node.mode == 'sim'
    node.destroy_node()


def test_estop_latch(rclpy_init):
    node = ChassisSafetyBridge()
    estop_msg = Bool()
    estop_msg.data = True
    node.on_estop(estop_msg)
    assert node.emergency_stopped is True

    clear_msg = Bool()
    clear_msg.data = False
    node.on_estop(clear_msg)
    assert node.emergency_stopped is False
    node.destroy_node()
