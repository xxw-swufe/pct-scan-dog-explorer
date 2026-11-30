"""Safety-interlocked ROS 2 /cmd_vel -> Zsibot ZSL-1 SDK motion bridge."""

from __future__ import annotations

import importlib
import os
import sys
import time
from typing import Any

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _apply_deadzone(value: float, deadzone: float) -> float:
    return 0.0 if abs(value) < deadzone else value


class ZsibotCmdVelBridge(Node):
    """Arbitrates /cmd_vel with watchdog, clamping, E-STOP, and hardware interlock."""

    def __init__(self) -> None:
        super().__init__("zsibot_cmd_vel_bridge")
        self.declare_parameter("enable_real_hardware", False)
        self.declare_parameter("auto_stand_up", False)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("estop_topic", "/emergency_stop")
        self.declare_parameter("sanitized_cmd_topic", "/zsibot/sanitized_cmd_vel")
        self.declare_parameter("status_topic", "/zsibot/safety_status")
        self.declare_parameter("watchdog_timeout_sec", 0.5)
        self.declare_parameter("control_rate_hz", 50.0)
        self.declare_parameter("max_vx", 0.35)
        self.declare_parameter("max_vy", 0.20)
        self.declare_parameter("max_vyaw", 0.60)
        self.declare_parameter("deadzone_vx", 0.05)
        self.declare_parameter("deadzone_vy", 0.10)
        self.declare_parameter("deadzone_vyaw", 0.02)
        self.declare_parameter("dog_ip", "192.168.168.168")
        self.declare_parameter("client_ip", "192.168.168.19")
        self.declare_parameter("client_port", 43988)
        self.declare_parameter("sdk_lib_dir", "")

        self.enable_real_hardware = bool(self.get_parameter("enable_real_hardware").value)
        self.auto_stand_up = bool(self.get_parameter("auto_stand_up").value)
        self.watchdog_timeout = float(self.get_parameter("watchdog_timeout_sec").value)
        self.max_vx = float(self.get_parameter("max_vx").value)
        self.max_vy = float(self.get_parameter("max_vy").value)
        self.max_vyaw = float(self.get_parameter("max_vyaw").value)
        self.dz_vx = float(self.get_parameter("deadzone_vx").value)
        self.dz_vy = float(self.get_parameter("deadzone_vy").value)
        self.dz_vyaw = float(self.get_parameter("deadzone_vyaw").value)
        self.dog_ip = str(self.get_parameter("dog_ip").value)
        self.client_ip = str(self.get_parameter("client_ip").value)
        self.client_port = int(self.get_parameter("client_port").value)
        self.sdk_lib_dir = str(self.get_parameter("sdk_lib_dir").value)

        cmd_topic = str(self.get_parameter("cmd_vel_topic").value)
        estop_topic = str(self.get_parameter("estop_topic").value)
        sanitized_topic = str(self.get_parameter("sanitized_cmd_topic").value)
        status_topic = str(self.get_parameter("status_topic").value)
        rate_hz = max(10.0, float(self.get_parameter("control_rate_hz").value))

        self.last_cmd_time = 0.0
        self.latest_twist = Twist()
        self.emergency_stopped = False
        self.watchdog_warned = False
        self.highlevel: Any = None

        if self.enable_real_hardware:
            self._init_sdk()
        else:
            self.get_logger().warn(
                "ZsibotCmdVelBridge running in DRY-RUN mode (enable_real_hardware=false); "
                "no SDK connection or motion commands will be sent."
            )

        self.sanitized_pub = self.create_publisher(Twist, sanitized_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, 10)
        self.cmd_sub = self.create_subscription(Twist, cmd_topic, self._on_cmd, 20)
        self.estop_sub = self.create_subscription(Bool, estop_topic, self._on_estop, 10)
        self.timer = self.create_timer(1.0 / rate_hz, self._control_loop)

        self.get_logger().info(
            f"ZsibotCmdVelBridge ready: sub={cmd_topic}, max=({self.max_vx:.2f}, "
            f"{self.max_vy:.2f}, {self.max_vyaw:.2f}), watchdog={self.watchdog_timeout:.2f}s"
        )

    def _init_sdk(self) -> None:
        if self.sdk_lib_dir and os.path.isdir(self.sdk_lib_dir):
            if self.sdk_lib_dir not in sys.path:
                sys.path.insert(0, self.sdk_lib_dir)
        sdk = importlib.import_module("mc_sdk_zsl_1_py")
        self.highlevel = sdk.HighLevel()
        self.highlevel.initRobot(self.client_ip, self.client_port, self.dog_ip)
        self.get_logger().info(
            f"Connected Zsibot HighLevel SDK: client={self.client_ip}:{self.client_port} -> dog={self.dog_ip}"
        )
        if self.auto_stand_up:
            ret = self.highlevel.standUp()
            self.get_logger().info(f"SDK standUp() returned {ret}; waiting 4.0s to settle")
            time.sleep(4.0)

    def sanitize_twist(self, raw: Twist) -> Twist:
        out = Twist()
        out.linear.x = _apply_deadzone(_clamp(float(raw.linear.x), self.max_vx), self.dz_vx)
        out.linear.y = _apply_deadzone(_clamp(float(raw.linear.y), self.max_vy), self.dz_vy)
        out.angular.z = _apply_deadzone(_clamp(float(raw.angular.z), self.max_vyaw), self.dz_vyaw)
        return out

    def _on_cmd(self, msg: Twist) -> None:
        self.last_cmd_time = time.monotonic()
        self.latest_twist = msg
        self.watchdog_warned = False

    def _on_estop(self, msg: Bool) -> None:
        if msg.data and not self.emergency_stopped:
            self.emergency_stopped = True
            self.get_logger().error("EMERGENCY STOP triggered; zeroing Zsibot velocity.")
            self._send_to_sdk(Twist())
        elif not msg.data and self.emergency_stopped:
            self.emergency_stopped = False
            self.get_logger().info("Emergency stop cleared.")

    def _send_to_sdk(self, twist: Twist) -> None:
        self.sanitized_pub.publish(twist)
        if self.enable_real_hardware and self.highlevel is not None:
            self.highlevel.move(
                float(twist.linear.x),
                float(twist.linear.y),
                float(twist.angular.z),
            )

    def _publish_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def _control_loop(self) -> None:
        now = time.monotonic()
        elapsed = (now - self.last_cmd_time) if self.last_cmd_time > 0.0 else 999.0

        if self.emergency_stopped:
            self._send_to_sdk(Twist())
            self._publish_status("ESTOP")
            return

        if elapsed > self.watchdog_timeout:
            if not self.watchdog_warned and self.last_cmd_time > 0.0:
                self.watchdog_warned = True
                self.get_logger().warn(
                    f"Cmd watchdog timeout ({elapsed:.2f}s > {self.watchdog_timeout:.2f}s); zeroing velocity."
                )
            self._send_to_sdk(Twist())
            self._publish_status("WATCHDOG_TIMEOUT")
            return

        safe = self.sanitize_twist(self.latest_twist)
        self._send_to_sdk(safe)
        self._publish_status("HARDWARE_ACTIVE" if self.enable_real_hardware else "DRY_RUN_ACTIVE")

    def shutdown_zero(self) -> None:
        if self.highlevel is not None and self.enable_real_hardware:
            try:
                self.highlevel.move(0.0, 0.0, 0.0)
            except Exception:
                pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ZsibotCmdVelBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_zero()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
