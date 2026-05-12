#!/usr/bin/env python3
"""
Simple DELTO 3F joint position controller (defaults to DIRECT Modbus)
Improved: smooth time-based interpolation + optional slew-rate limiting.

Commands (interactive):
  c  -> snap to open (0,0,0,0) then smoothly ramp to close (0,0,45,45) over duration
  o  -> smoothly ramp to open (0,0,0,0) over duration
  q  -> quit

Backends:
  - Default: Modbus (delto_utility delto_modbus_TCP)
  - Fallback: ROS2 publish to /gripper/target_joint (Float32MultiArray) in radians

Tips:
  - Over Modbus, 20–30 Hz is usually smoother than 50 Hz (less jitter / less controller spam).
  - Slew-rate limiting (deg/s) helps prevent “glitches” if comms timing varies.
"""

import os
import sys
import time
import math
import argparse
import threading
from collections import deque
from typing import List, Optional

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy

from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import JointState

# Try Modbus client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from delto_utility import delto_modbus_TCP as delto_TCP
    MODBUS_AVAILABLE = True
except Exception:
    MODBUS_AVAILABLE = False


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def build_open_deg() -> List[float]:
    return [0.0] * 12


def build_close_deg() -> List[float]:
    tgt = [0.0] * 12
    tgt[4] = -60.0
    tgt[8] = 60.0
    for finger in range(3):
        base = finger * 4
        tgt[base + 2] = 70.0
        tgt[base + 3] = 80.0
    return tgt


class SimpleGripperController(Node):
    def __init__(self, force_ros_backend: bool, modbus_ip: str, modbus_port: int, slave_id: int):
        super().__init__("simple_joint_controller")

        qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE)
        self.target_pub = self.create_publisher(Float32MultiArray, "gripper/target_joint", qos)
        self.joint_state_sub = self.create_subscription(JointState, "gripper/joint_states", self._joint_state_cb, qos)

        self._last_joint_positions_rad: Optional[List[float]] = None
        self._cmd_queue = deque()
        self._cmd_lock = threading.Lock()
        self._running = True

        self.use_direct_modbus = False
        self.modbus_client = None
        self.modbus_ip = modbus_ip
        self.modbus_port = modbus_port
        self.slave_id = slave_id

        if force_ros_backend:
            self.get_logger().info("Backend forced to ROS2 pub/sub (--ros).")
        else:
            self._try_connect_modbus()

        if self.use_direct_modbus:
            self.get_logger().info("Backend: Modbus (default).")
        else:
            self.get_logger().info("Backend: ROS2 pub/sub (fallback).")

        self.get_logger().info("Commands: 'c' (close seq), 'o' (open seq), 'q' (quit)")

    def _joint_state_cb(self, msg: JointState):
        if msg.position and len(msg.position) >= 12:
            self._last_joint_positions_rad = list(msg.position[:12])

    def _try_connect_modbus(self):
        if not MODBUS_AVAILABLE:
            self.get_logger().warning("Modbus backend not available (delto_utility import failed).")
            self.use_direct_modbus = False
            return

        self.get_logger().info(f"Attempting Modbus connect to {self.modbus_ip}:{self.modbus_port} (slave_id={self.slave_id})...")
        try:
            c = delto_TCP.Communication()
            ok = c.connect(self.modbus_ip, self.modbus_port, self.slave_id)
            if not ok:
                self.get_logger().warning("Modbus connect returned False.")
                self.use_direct_modbus = False
                return
            self.modbus_client = c
            self.use_direct_modbus = True
            self.get_logger().info("✓ Connected via Modbus.")
        except Exception as e:
            self.get_logger().warning(f"Modbus connection error: {e}")
            self.use_direct_modbus = False
            self.modbus_client = None

    # ----------------- CLI input thread -----------------
    def start_command_thread(self):
        def _cmd_loop():
            while self._running:
                try:
                    cmd = input().strip().lower()
                except (EOFError, KeyboardInterrupt):
                    cmd = "q"
                with self._cmd_lock:
                    self._cmd_queue.append(cmd)
                if cmd in ("q", "quit", "exit"):
                    break

        th = threading.Thread(target=_cmd_loop, daemon=True)
        th.start()

    def pop_command(self):
        with self._cmd_lock:
            if self._cmd_queue:
                return self._cmd_queue.popleft()
        return None

    def stop(self):
        self._running = False

    # ----------------- Backend send/read -----------------
    def send_positions_deg(self, deg12: List[float]) -> bool:
        if len(deg12) != 12:
            self.get_logger().error(f"Expected 12 angles, got {len(deg12)}")
            return False

        if self.use_direct_modbus and self.modbus_client is not None:
            try:
                t0 = time.monotonic()
                self.modbus_client.set_position([float(x) for x in deg12])  # degrees
                _ = self.modbus_client.get_position()
                dt_ms = (time.monotonic() - t0) * 1000.0
                print(f"Modbus write/read: {dt_ms:.4f} ms")

                return True
            except Exception as e:
                self.get_logger().warning(f"Modbus set_position failed: {e}. Falling back to ROS2.")
                self.use_direct_modbus = False
                self.modbus_client = None
                # fall through to ROS2

        # ROS2 expects radians
        rad12 = [math.radians(float(x)) for x in deg12]
        msg = Float32MultiArray()
        msg.data = rad12
        self.target_pub.publish(msg)
        return True

    def read_positions_deg(self) -> Optional[List[float]]:
        if self.use_direct_modbus and self.modbus_client is not None:
            try:
                pos_deg = self.modbus_client.get_position()
                if pos_deg and len(pos_deg) >= 12:
                    return [float(x) for x in pos_deg[:12]]
            except Exception:
                pass

        if self._last_joint_positions_rad is not None:
            return [math.degrees(x) for x in self._last_joint_positions_rad]
        return None

    # ----------------- Smooth interpolation -----------------
    def move_smooth_timebased(
        self,
        start_deg: List[float],
        end_deg: List[float],
        duration_s: float,
        hz: float,
        executor: Optional[SingleThreadedExecutor] = None,
        max_speed_deg_s: Optional[float] = None,
    ):
        """
        Time-based interpolation (robust to jitter). Optionally apply slew-rate limiting.

        max_speed_deg_s:
          If set, caps |delta_deg| per second per joint (helps smoothness if timing jitter exists).
        """
        if len(start_deg) != 12 or len(end_deg) != 12:
            self.get_logger().error("start_deg and end_deg must be length 12.")
            return

        # Use monotonic time to avoid system clock jumps
        t0 = time.monotonic()
        t_end = t0 + max(0.0, duration_s)

        # Current commanded (for slew limiting)
        cmd_deg = start_deg[:]  # start at start_deg

        # Send the first command immediately
        self.send_positions_deg(cmd_deg)
        if executor is not None:
            executor.spin_once(timeout_sec=0.0)

        # Control loop period
        period = 1.0 / max(1.0, hz)
        next_tick = t0

        prev_tick = t0

        while self._running:
            now = time.monotonic()
            if now >= t_end:
                break

            # Compute normalized time
            alpha = (now - t0) / duration_s if duration_s > 1e-6 else 1.0
            alpha = clamp(alpha, 0.0, 1.0)

            # Ideal target at this time
            target_deg = [lerp(start_deg[i], end_deg[i], alpha) for i in range(12)]

            # Slew-rate limit (optional)
            if max_speed_deg_s is not None and max_speed_deg_s > 0:
                dt = max(1e-6, now - prev_tick)
                max_step = max_speed_deg_s * dt
                for i in range(12):
                    delta = target_deg[i] - cmd_deg[i]
                    if delta > max_step:
                        cmd_deg[i] += max_step
                    elif delta < -max_step:
                        cmd_deg[i] -= max_step
                    else:
                        cmd_deg[i] = target_deg[i]
            else:
                cmd_deg = target_deg

            self.send_positions_deg(cmd_deg)

            if executor is not None:
                executor.spin_once(timeout_sec=0.0)

            prev_tick = now

            # Sleep to maintain rate without drift
            next_tick += period
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                # We're behind; don't sleep (but also don't spin-lock)
                time.sleep(0.0)

        # Always finish by commanding the final pose once (cleanly)
        self.send_positions_deg(end_deg)
        if executor is not None:
            executor.spin_once(timeout_sec=0.0)

    def close_sequence(self, duration_s: float, hz: float, executor=None, max_speed_deg_s: Optional[float] = None):
        open_deg = build_open_deg()
        close_deg = build_close_deg()

        self.get_logger().info("Close: snap to zeros, then smooth ramp to (0,0,45,45)x3")
        self.send_positions_deg(open_deg)
        if executor is not None:
            executor.spin_once(timeout_sec=0.0)
        time.sleep(0.05)

        self.move_smooth_timebased(open_deg, close_deg, duration_s, hz, executor=executor, max_speed_deg_s=max_speed_deg_s)
        self.get_logger().info("✓ close done")

    def open_sequence(self, duration_s: float, hz: float, executor=None, max_speed_deg_s: Optional[float] = None):
        open_deg = build_open_deg()
        start_deg = self.read_positions_deg()
        if start_deg is None:
            start_deg = build_close_deg()

        self.get_logger().info("Open: smooth ramp back to zeros")
        self.move_smooth_timebased(start_deg, open_deg, duration_s, hz, executor=executor, max_speed_deg_s=max_speed_deg_s)
        self.get_logger().info("✓ open done")

    def disconnect(self):
        if self.modbus_client is not None:
            try:
                self.modbus_client.disconnect()
            except Exception:
                pass
            self.modbus_client = None


def main(args=None):
    parser = argparse.ArgumentParser(description="Simple DELTO 3F controller (Modbus default, smoother motion)")
    parser.add_argument("--ros", action="store_true", help="Force ROS2 backend (no Modbus)")
    parser.add_argument("--modbus-ip", type=str, default="169.254.186.72")
    parser.add_argument("--modbus-port", type=int, default=10000)
    parser.add_argument("--slave-id", type=int, default=1)

    # Motion tuning
    parser.add_argument("--hz", type=float, default=25.0, help="Command update rate (Hz). Modbus: 20–30 is usually smoother.")
    parser.add_argument("--duration", type=float, default=2.0, help="Move duration (seconds).")
    parser.add_argument("--max-speed-deg-s", type=float, default=180.0,
                        help="Optional slew-rate limit per joint (deg/s). Set <=0 to disable. Default 180 deg/s.")

    known_args, remaining = parser.parse_known_args(args)
    rclpy.init(args=remaining)

    node = SimpleGripperController(
        force_ros_backend=known_args.ros,
        modbus_ip=known_args.modbus_ip,
        modbus_port=known_args.modbus_port,
        slave_id=known_args.slave_id,
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    node.start_command_thread()

    max_speed = known_args.max_speed_deg_s if known_args.max_speed_deg_s and known_args.max_speed_deg_s > 0 else None

    try:
        while rclpy.ok() and node._running:
            executor.spin_once(timeout_sec=0.05)
            cmd = node.pop_command()
            if cmd is None:
                continue

            if cmd in ("q", "quit", "exit"):
                node.get_logger().info("Quitting...")
                node.stop()
                break

            if cmd == "c":
                node.close_sequence(duration_s=known_args.duration, hz=known_args.hz, executor=executor, max_speed_deg_s=max_speed)
            elif cmd == "o":
                node.open_sequence(duration_s=known_args.duration, hz=known_args.hz, executor=executor, max_speed_deg_s=max_speed)
            else:
                node.get_logger().info("Unknown command. Use: c / o / q")

    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt, exiting.")
    finally:
        node.stop()
        node.disconnect()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
