#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import time
import threading
import sys
import os

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from std_msgs.msg import Int32, Bool, Float32MultiArray, Int16MultiArray
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


# =========================
# USER "OPEN/CLOSE" PRESETS
# =========================
# 12 joints in DEGREES.
# Start with something safe and adjust.
OPEN_DEG  = [0, 0, 0, 0] * 3
CLOSE_DEG = [
  0, 0, 70, 100,   # Finger 1
  -60, 0, 70, 100,   # Finger 2
  60, 0, 70, 100    # Finger 3
]

MOVE_TIME_S = 1.5         # seconds for open/close move
KEY_RATE_HZ = 100.0        # command streaming rate for open/close
KEY_DT = 1.0 / KEY_RATE_HZ


class DeltoROSDriver(Node):
    def __init__(self):
        super().__init__('delto_3f_driver')

        qos_profile = QoSProfile(depth=2, reliability=QoSReliabilityPolicy.RELIABLE)
        fast_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=1,
            lifespan=Duration(seconds=1),
            history=QoSHistoryPolicy.KEEP_LAST
        )

        self.declare_parameter('ip', "169.254.186.72")
        self.declare_parameter('port', 10000)
        self.declare_parameter('slaveID', 1)
        self.declare_parameter('dummy', False)

        self.current_joint_state = [0.0]*12  # radians (for JointState publishing)
        self.joint_state_feedback = JointTrajectoryPoint()

        self.delto_client = delto_TCP.Communication()
        self.is_dummy = False
        self.is_connected = False

        self.lock = threading.Lock()
        self.stop_thread = False
        self._shutdown_requested = False

        self.publish_rate = 100
        self.joint_state_pub = self.create_publisher(JointState, 'gripper/joint_states', fast_qos)

        # Action Server (optional; leave for MoveIt)
        self.jcm_action_server = ActionServer(
            self,
            FollowJointTrajectory,
            'delto_controller/follow_joint_trajectory',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
        )

        # Timers: read + publish
        self.joint_state_timer = self.create_timer(1/self.publish_rate, self.timer_callback)
        self.read_joint_timer = self.create_timer(1/self.publish_rate, self.read_joint_callback)

        # --- NEW: keyboard thread ---
        self.key_thread = threading.Thread(target=self._keyboard_loop, daemon=True)
        self.key_thread.start()

    # -------------------------
    # Connection / IO
    # -------------------------
    def connect(self) -> bool:
        if self.is_dummy:
            print("Dummy mode")
            self.is_connected = True
            return True

        print("Connecting to the delto gripper...")
        ok = self.delto_client.connect(
            self.get_parameter('ip').value,
            self.get_parameter('port').value,
            self.get_parameter('slaveID').value
        )
        self.is_connected = bool(ok)
        print(f"Connected: {self.is_connected}")
        return self.is_connected

    def get_position_deg(self):
        if self.is_dummy:
            return [self._rad2deg(x) for x in self.current_joint_state]
        if not self.is_connected:
            return None
        return self.delto_client.get_position()  # degrees

    def set_position_deg(self, position_deg):
        if self.is_dummy:
            self.current_joint_state = [self._deg2rad(x) for x in position_deg]
            return
        if not self.is_connected:
            self.get_logger().error("Connection lost")
            return
        self.delto_client.set_position(position_deg)

    # -------------------------
    # Joint state read/publish
    # -------------------------
    def read_joint_callback(self):
        if not self.is_connected:
            return
        try:
            pos_deg = self.get_position_deg()
            if pos_deg is None:
                return
            self.current_joint_state = [float(self._deg2rad(x)) for x in pos_deg]
        except Exception as e:
            self.get_logger().error(f"Failed to read joint state: {e}")
            self.is_connected = False

    def joint_state_publisher(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['F1M1','F1M2','F1M3','F1M4','F2M1','F2M2','F2M3','F2M4','F3M1','F3M2','F3M3','F3M4']
        msg.position = self.current_joint_state
        self.joint_state_feedback.positions = msg.position
        self.joint_state_pub.publish(msg)

    def timer_callback(self):
        if self.is_connected:
            self.joint_state_publisher()

    # -------------------------
    # NEW: keyboard controls
    # -------------------------
    def _keyboard_loop(self):
        # Wait until connect() runs in main()
        while not self._shutdown_requested and not self.is_connected and not self.is_dummy:
            time.sleep(0.05)

        print("\nKeyboard controls:")
        print("  c + Enter : close")
        print("  o + Enter : open")
        print("  q + Enter : quit\n")

        while not self._shutdown_requested:
            try:
                cmd = input().strip().lower()
            except EOFError:
                break

            if cmd == 'q':
                print("Quitting...")
                self._shutdown_requested = True
                # ask ROS to shut down from main thread
                rclpy.shutdown()
                return

            if cmd == 'c':
                self.get_logger().info("Command: CLOSE")
                self._stream_move_to(CLOSE_DEG, MOVE_TIME_S, ease='out')   # fast then slow
            elif cmd == 'o':
                self.get_logger().info("Command: OPEN")
                self._stream_move_to(OPEN_DEG, MOVE_TIME_S, ease='in')   

            else:
                print("Commands: c=open/close? (c=close), o=open, q=quit")

    def _stream_move_to(self, target_deg, duration_s, ease='inout'):
        """
        Smoothly stream setpoints from current position -> target over duration_s.
        Uses KEY_RATE_HZ to avoid snapping.
        """
        if not self.is_connected and not self.is_dummy:
            self.get_logger().error("Not connected")
            return

        start_deg = self.get_position_deg()
        if start_deg is None:
            self.get_logger().error("Could not read start position")
            return

        n = max(2, int(duration_s * KEY_RATE_HZ))
        t0 = time.perf_counter()

        for k in range(n):
            if self._shutdown_requested:
                return
            # s = k / (n - 1)
            # # smootherstep easing (nicer than linear)
            # s = s*s*s*(s*(s*6 - 15) + 10)

            s = k / (n - 1)

            if ease == 'in':
                s = s ** 3                         # slow -> fast
            elif ease == 'out':
                s = 1.0 - (1.0 - s) ** 3           # fast -> slow
            elif ease == 'inout':
                s = s*s*s*(s*(s*6 - 15) + 10)      # smootherstep (slow-fast-slow)

            cmd = [a + (b - a) * s for a, b in zip(start_deg, target_deg)]

            try:
                self.set_position_deg(cmd)
            except Exception as e:
                self.get_logger().error(f"set_position failed: {e}")
                self.is_connected = False
                return

            # fixed-rate sleep
            t_next = t0 + (k + 1) * KEY_DT
            while True:
                now = time.perf_counter()
                if now >= t_next:
                    break
                time.sleep(0.0005)

    # -------------------------
    # Action server (leave stub or your improved version)
    # -------------------------
    def goal_callback(self, goal_request):
        self.get_logger().info('Received goal')
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        self.get_logger().info('Received cancel')
        return CancelResponse.ACCEPT

    async def execute_callback(self, goal_handle):
        # Keep your improved “stream full trajectory” version here if you want.
        # For now, just succeed so it doesn't crash if MoveIt calls it.
        goal_handle.succeed()
        result = FollowJointTrajectory.Result()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result

    # -------------------------
    # Conversions
    # -------------------------
    def _deg2rad(self, deg):
        return deg * math.pi / 180.0

    def _rad2deg(self, rad):
        return rad * 180.0 / math.pi


def main(args=None):
    rclpy.init(args=args)

    node = DeltoROSDriver()
    ok = node.connect()
    if not ok:
        node.get_logger().error("Init network connection failed.")

    node.get_logger().info("delto_driver initialized")

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()
