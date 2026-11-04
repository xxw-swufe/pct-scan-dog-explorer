"""Chassis safety bridge with watchdog, speed clamp, and hardware isolation."""

import time
from typing import Optional

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String


class ChassisSafetyBridge(Node):
    """Safety arbiter between high-level navigation (/cmd_vel) and low-level chassis.

    Enforces:
    1. Hard safety enable switch (default False).
    2. Velocity clamping (max linear & angular limits).
    3. Active watchdog (timeout auto-stops the robot).
    4. Emergency stop latch.
    5. Arbitration mode ('sim', 'replay', 'robot').
    """

    def __init__(self):
        super().__init__('chassis_safety_bridge')

        # Parameters
        self.declare_parameter('mode', 'sim')  # 'sim', 'replay', 'robot'
        self.declare_parameter('enable_real_hardware', False)  # Hard interlock
        self.declare_parameter('watchdog_timeout_sec', 0.5)
        self.declare_parameter('max_linear_x', 0.30)
        self.declare_parameter('max_angular_z', 0.60)
        self.declare_parameter('input_topic', '/cmd_vel')
        self.declare_parameter('output_topic', '/hardware/cmd_vel')

        self.mode = self.get_parameter('mode').value
        self.enable_real_hardware = bool(self.get_parameter('enable_real_hardware').value)
        self.watchdog_timeout = float(self.get_parameter('watchdog_timeout_sec').value)
        self.max_linear_x = float(self.get_parameter('max_linear_x').value)
        self.max_angular_z = float(self.get_parameter('max_angular_z').value)

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value

        # State
        self.last_cmd_time = 0.0
        self.latest_twist = Twist()
        self.emergency_stopped = False
        self.watchdog_triggered = False

        # ROS Comm
        self.cmd_sub = self.create_subscription(Twist, input_topic, self.on_cmd_vel, 10)
        self.estop_sub = self.create_subscription(Bool, '/emergency_stop', self.on_estop, 10)

        # Output to real hardware driver (e.g. unitree_ros / can / serial bridge)
        self.hw_pub = self.create_publisher(Twist, output_topic, 10)
        self.status_pub = self.create_publisher(String, '/hardware/safety_status', 10)

        # Control & Watchdog loop at 20 Hz
        self.timer = self.create_timer(0.05, self.watchdog_loop)

        self.get_logger().info(
            f"ChassisSafetyBridge initialized: mode='{self.mode}', "
            f"enable_real_hardware={self.enable_real_hardware}, "
            f"max_v={self.max_linear_x}m/s, max_w={self.max_angular_z}rad/s, "
            f"watchdog={self.watchdog_timeout}s"
        )

    def on_cmd_vel(self, msg: Twist):
        self.last_cmd_time = time.time()
        self.latest_twist = msg
        self.watchdog_triggered = False

    def on_estop(self, msg: Bool):
        if msg.data and not self.emergency_stopped:
            self.emergency_stopped = True
            self.get_logger().error("EMERGENCY STOP TRIGGERED! Halting chassis immediately.")
            self._publish_zero_velocity()
        elif not msg.data and self.emergency_stopped:
            self.emergency_stopped = False
            self.get_logger().info("Emergency stop cleared.")

    def sanitize_velocity(self, raw: Twist) -> Twist:
        """Clamp speeds strictly within safe boundaries."""
        sanitized = Twist()
        # Clamping linear x
        vx = max(-self.max_linear_x, min(self.max_linear_x, raw.linear.x))
        # Quadruped diff drive models typically do not support continuous lateral vy without gait
        vy = 0.0
        # Clamping angular z
        wz = max(-self.max_angular_z, min(self.max_angular_z, raw.angular.z))

        sanitized.linear.x = vx
        sanitized.linear.y = vy
        sanitized.angular.z = wz
        return sanitized

    def _publish_zero_velocity(self):
        zero = Twist()
        if self.enable_real_hardware and self.mode == 'robot':
            self.hw_pub.publish(zero)

    def watchdog_loop(self):
        now = time.time()
        elapsed = now - self.last_cmd_time if self.last_cmd_time > 0 else 999.0

        # Safety Check 1: E-STOP
        if self.emergency_stopped:
            self._publish_zero_velocity()
            self._publish_status("ESTOP")
            return

        # Safety Check 2: Watchdog Timeout
        if elapsed > self.watchdog_timeout:
            if not self.watchdog_triggered:
                self.watchdog_triggered = True
                self.get_logger().warn(
                    f"Watchdog timeout ({elapsed:.2f}s > {self.watchdog_timeout:.2f}s). Zeroing velocity."
                )
            self._publish_zero_velocity()
            self._publish_status("WATCHDOG_TIMEOUT")
            return

        # Safety Check 3: Mode Arbitration
        if self.mode == 'replay':
            # Replay mode is strictly read-only, never move hardware
            self._publish_status("REPLAY_INERT")
            return

        if self.mode == 'sim':
            # Sim mode routes directly in simulation; safety bridge monitors without driving real serial
            self._publish_status("SIM_MONITORING")
            return

        if self.mode == 'robot':
            # Real hardware mode MUST have explicit enable flag
            if not self.enable_real_hardware:
                # Log periodic warning
                if int(now * 2) % 10 == 0:
                    self.get_logger().warn(
                        "ChassisSafetyBridge is in 'robot' mode but 'enable_real_hardware' is FALSE! "
                        "Commands are suppressed for safety.",
                        throttle_duration_sec=2.0
                    )
                self._publish_status("ROBOT_DISABLED_SAFE")
                return

            # Sanitize and send to hardware
            safe_twist = self.sanitize_velocity(self.latest_twist)
            self.hw_pub.publish(safe_twist)
            self._publish_status("ROBOT_ACTIVE")

    def _publish_status(self, status_str: str):
        msg = String()
        msg.data = status_str
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ChassisSafetyBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node._publish_zero_velocity()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
