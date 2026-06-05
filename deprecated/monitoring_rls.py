#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Delto 3F Driver + Torque Watch (publishes M4 torque proxy raw + RLS estimates).

Publishes (always, if always_publish_torques=True):
  - gripper/torque_raw_m4   (Float32MultiArray len=3): [F1M4, F2M4, F3M4] raw torque proxy (Nm)
  - gripper/torque_hat_m4   (Float32MultiArray len=3): [F1M4, F2M4, F3M4] RLS-smoothed torque proxy (Nm)

Keyboard:
  c/o/m/t(q)/x/quit as before.

RLS responsiveness:
  - rls_lambda lower => more responsive (noisier). Try 0.99 / 0.98 / 0.97 / 0.95.
  - rls_P0 larger => faster initial adaptation.
"""

import math
import time
import threading
import sys
import os
from collections import deque
from typing import Deque, Tuple, Optional, List

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from std_msgs.msg import Bool, Float32MultiArray
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


# =========================
# USER "OPEN/CLOSE" PRESETS
# =========================
OPEN_DEG = [0, 0, 0, 0] * 3
CLOSE_DEG = [
    0, 0, 70, 100,      # Finger 1
    -60, 0, 70, 100,    # Finger 2
    60, 0, 70, 100      # Finger 3
]

MOVE_TIME_S = 1.5
KEY_RATE_HZ = 200.0
KEY_DT = 1.0 / KEY_RATE_HZ

# Progress monitor
MONITOR_HZ = 10.0
MONITOR_DT = 1.0 / MONITOR_HZ
ARRIVE_THRESHOLD = 0.5

# Torque-watch (base)
KT_NM_PER_A = 0.98
WINDOW_MS = 20.0
TAU_DELTA_THRESHOLD_NM = 0.1   # change back to 0.01 when ready
POLL_HZ = 80.0
DEBUG_CURRENTS = False

# Indices for M4 currents
IDX_F1M4 = 3
IDX_F2M4 = 7
IDX_F3M4 = 11


# =========================
# RLS helper (scalar constant model)
# =========================
class RLSScalar:
    """
    1D RLS for constant parameter theta (phi=1), with forgetting factor lambda_.

    Model: y_k ≈ theta
    """
    def __init__(self, theta0: float = 0.0, P0: float = 1000.0, lambda_: float = 0.995):
        self.theta = float(theta0)
        self.P = float(P0)
        self.lambda_ = float(lambda_)

    def update(self, y: float) -> float:
        denom = self.lambda_ + self.P
        K = self.P / denom
        e = float(y) - self.theta
        self.theta = self.theta + K * e
        self.P = (self.P * (1.0 - K)) / self.lambda_
        return self.theta


class DeltoROSDriver(Node):
    def __init__(self):
        super().__init__('delto_3f_driver')

        fast_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            depth=1,
            lifespan=Duration(seconds=1),
            history=QoSHistoryPolicy.KEEP_LAST
        )

        # -------- params --------
        self.declare_parameter('ip', "169.254.186.72")
        self.declare_parameter('port', 10000)
        self.declare_parameter('slaveID', 1)
        self.declare_parameter('dummy', False)

        # torque-watch params
        self.declare_parameter('kt_nm_per_a', KT_NM_PER_A)
        self.declare_parameter('window_ms', WINDOW_MS)
        self.declare_parameter('tau_delta_threshold_nm', TAU_DELTA_THRESHOLD_NM)
        self.declare_parameter('poll_hz', POLL_HZ)
        self.declare_parameter('debug_currents', DEBUG_CURRENTS)

        # current publisher rate
        self.declare_parameter('current_pub_hz', 50.0)

        # RLS params (RESPONSIVENESS)
        self.declare_parameter('rls_lambda', 0.85)
        self.declare_parameter('rls_P0', 1000.0)
        self.declare_parameter('rls_warmup_samples', 8)

        # open-on-trigger behavior
        self.declare_parameter('trigger_open_time_s', 1.5)
        self.declare_parameter('trigger_open_ease', 'inout')  # 'in','out','inout', or 'linear'

        # Publish torques for plotting/logging (rate limited by torque_pub_hz_limit)
        self.declare_parameter('publish_torques', True)
        self.declare_parameter('torque_pub_hz_limit', 50.0)

        # NEW: Always compute + publish torques (independent of watch)
        self.declare_parameter('always_publish_torques', True)
        self.declare_parameter('torque_stream_hz', 80.0)  # RLS update + publish loop

        # -------- state --------
        self.current_joint_state = [0.0] * 12  # radians
        self.last_currents_a: List[float] = [0.0] * 12
        self.joint_state_feedback = JointTrajectoryPoint()

        self.delto_client = delto_TCP.Communication()
        self.is_dummy = bool(self.get_parameter('dummy').value)
        self.is_connected = False
        self._shutdown_requested = False

        self.publish_rate = 100

        # Publishers
        self.joint_state_pub = self.create_publisher(JointState, 'gripper/joint_states', fast_qos)
        self.currents_pub = self.create_publisher(Float32MultiArray, 'gripper/motor_currents', fast_qos)
        self.watch_pub = self.create_publisher(Bool, 'gripper/torque_watch_enabled', fast_qos)

        # Torque topics for plotter
        self.tau_raw_pub = self.create_publisher(Float32MultiArray, 'gripper/torque_raw_m4', fast_qos)
        self.tau_hat_pub = self.create_publisher(Float32MultiArray, 'gripper/torque_hat_m4', fast_qos)
        self._last_tau_pub_t = 0.0

        # Latest torques shared across threads
        self._tau_lock = threading.Lock()
        self._latest_tau_raw: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._latest_tau_hat: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        # Action Server (optional)
        self.jcm_action_server = ActionServer(
            self,
            FollowJointTrajectory,
            'delto_controller/follow_joint_trajectory',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
        )

        # Timers
        self.joint_state_timer = self.create_timer(1 / self.publish_rate, self.timer_callback)
        self.read_joint_timer = self.create_timer(1 / self.publish_rate, self.read_joint_callback)

        current_pub_hz = max(1.0, float(self.get_parameter('current_pub_hz').value))
        self.current_timer = self.create_timer(1 / current_pub_hz, self.read_and_publish_currents)

        # NEW: Always-on torque stream timer (RLS update + publish)
        if bool(self.get_parameter('always_publish_torques').value):
            hz = max(1.0, float(self.get_parameter('torque_stream_hz').value))
            self.torque_stream_timer = self.create_timer(1.0 / hz, self._torque_stream_timer_cb)
        else:
            self.torque_stream_timer = None

        # Keyboard thread (terminal stays usable)
        self.key_thread = threading.Thread(target=self._keyboard_loop, daemon=True)
        self.key_thread.start()

        # Progress monitor state
        self.monitor_enabled = False
        self.last_move_start_deg: Optional[List[float]] = None
        self.last_target_deg: Optional[List[float]] = None
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

        # Torque-watch state
        self._watching = False
        self._tau_hist: Deque[Tuple[float, float, float, float]] = deque()  # (t, tauhat1, tauhat2, tauhat3)
        self._watch_thread = threading.Thread(target=self._torque_watch_loop, daemon=True)
        self._watch_thread.start()

        # RLS estimators (created on first use; not only on watch start anymore)
        self._rls1: Optional[RLSScalar] = None
        self._rls2: Optional[RLSScalar] = None
        self._rls3: Optional[RLSScalar] = None
        self._rls_n: int = 0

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

    def get_currents_a(self):
        if self.is_dummy:
            return [0.0] * 12
        if not self.is_connected:
            return None
        try:
            currents = self.delto_client.get_electric_current()
            if currents and len(currents) >= 12:
                return [float(x) for x in currents[:12]]
        except Exception as e:
            self.get_logger().error(f"get_electric_current failed: {e}")
        return None

    # -------------------------
    # Joint state read/publish
    # -------------------------
    def read_joint_callback(self):
        if not self.is_connected and not self.is_dummy:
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
        msg.name = [
            'F1M1','F1M2','F1M3','F1M4',
            'F2M1','F2M2','F2M3','F2M4',
            'F3M1','F3M2','F3M3','F3M4'
        ]
        msg.position = self.current_joint_state
        self.joint_state_feedback.positions = msg.position
        self.joint_state_pub.publish(msg)

    def timer_callback(self):
        if self.is_connected or self.is_dummy:
            self.joint_state_publisher()

    # -------------------------
    # Currents publish
    # -------------------------
    def read_and_publish_currents(self):
        if not self.is_connected and not self.is_dummy:
            return

        currents = self.get_currents_a()
        if currents is None:
            return

        self.last_currents_a = list(currents)

        msg = Float32MultiArray()
        msg.data = [float(x) for x in currents]
        self.currents_pub.publish(msg)

    # -------------------------
    # Keyboard controls
    # -------------------------
    def _keyboard_loop(self):
        while not self._shutdown_requested and not self.is_connected and not self.is_dummy:
            time.sleep(0.05)

        print("\nKeyboard controls:")
        print("  c + Enter : close")
        print("  o + Enter : open")
        print("  m + Enter : toggle progress monitor")
        print("  t/q + Enter : torque-watch ON (delta over window)")
        print("  x + Enter : torque-watch OFF")
        print("  quit/exit : quit\n")

        while not self._shutdown_requested:
            try:
                cmd = input().strip().lower()
            except EOFError:
                break

            if cmd in ('quit', 'exit'):
                print("Quitting...")
                self._shutdown_requested = True
                rclpy.shutdown()
                return

            if cmd == 'c':
                self.get_logger().info("Command: CLOSE")
                self._stream_move_to(CLOSE_DEG, MOVE_TIME_S, ease='out')
            elif cmd == 'o':
                self.get_logger().info("Command: OPEN")
                self._stream_move_to(OPEN_DEG, MOVE_TIME_S, ease='in')
            elif cmd == 'm':
                self.monitor_enabled = not self.monitor_enabled
                print(f"Progress Monitor: {'ON' if self.monitor_enabled else 'OFF'}")
            elif cmd in ('t', 'q'):
                self.set_torque_watch(True)
            elif cmd == 'x':
                self.set_torque_watch(False)
            else:
                print("Commands: c=close, o=open, m=monitor, t/q=watch on, x=watch off, quit")

    # -------------------------
    # Motion streaming
    # -------------------------
    @staticmethod
    def _ease_map_name(name: Optional[str]) -> Optional[str]:
        if name is None:
            return None
        name = str(name).strip().lower()
        if name in ('linear', 'none'):
            return None
        if name in ('in', 'out', 'inout'):
            return name
        return 'inout'

    def _stream_move_to(self, target_deg, duration_s, ease='inout'):
        if not self.is_connected and not self.is_dummy:
            self.get_logger().error("Not connected")
            return

        start_deg = self.get_position_deg()
        if start_deg is None:
            self.get_logger().error("Could not read start position")
            return

        self.last_move_start_deg = list(start_deg)
        self.last_target_deg = list(target_deg)

        ease = self._ease_map_name(ease)

        n = max(2, int(duration_s * KEY_RATE_HZ))
        t0 = time.perf_counter()

        for k in range(n):
            if self._shutdown_requested:
                return

            s = k / (n - 1)

            if ease == 'in':
                s = s ** 3
            elif ease == 'out':
                s = 1.0 - (1.0 - s) ** 3
            elif ease == 'inout':
                s = s*s*s*(s*(s*6 - 15) + 10)

            cmd = [a + (b - a) * s for a, b in zip(start_deg, target_deg)]

            try:
                self.set_position_deg(cmd)
            except Exception as e:
                self.get_logger().error(f"set_position failed: {e}")
                self.is_connected = False
                return

            t_next = t0 + (k + 1) * KEY_DT
            while True:
                now = time.perf_counter()
                if now >= t_next:
                    break
                time.sleep(0.0005)

    # -------------------------
    # RLS helpers
    # -------------------------
    def _reset_rls(self):
        self._rls1 = None
        self._rls2 = None
        self._rls3 = None
        self._rls_n = 0

    def _ensure_rls_initialized(self):
        if self._rls1 is not None:
            return
        lam = float(self.get_parameter('rls_lambda').value)
        P0 = float(self.get_parameter('rls_P0').value)
        self._rls1 = RLSScalar(theta0=0.0, P0=P0, lambda_=lam)
        self._rls2 = RLSScalar(theta0=0.0, P0=P0, lambda_=lam)
        self._rls3 = RLSScalar(theta0=0.0, P0=P0, lambda_=lam)
        self._rls_n = 0

    def _rls_update_m4(self, tau1: float, tau2: float, tau3: float) -> Tuple[float, float, float]:
        self._ensure_rls_initialized()
        self._rls_n += 1
        return (
            self._rls1.update(tau1),
            self._rls2.update(tau2),
            self._rls3.update(tau3),
        )

    # -------------------------
    # Always-on torque stream (raw + RLS + publish)
    # -------------------------
    def _torque_stream_timer_cb(self):
        if not bool(self.get_parameter('always_publish_torques').value):
            return
        if not self.is_connected and not self.is_dummy:
            return

        currents = self.get_currents_a()
        if currents is None:
            return

        kt = float(self.get_parameter('kt_nm_per_a').value)

        i1 = float(currents[IDX_F1M4])
        i2 = float(currents[IDX_F2M4])
        i3 = float(currents[IDX_F3M4])

        tau1, tau2, tau3 = kt * i1, kt * i2, kt * i3
        tauh1, tauh2, tauh3 = self._rls_update_m4(tau1, tau2, tau3)

        with self._tau_lock:
            self._latest_tau_raw = (tau1, tau2, tau3)
            self._latest_tau_hat = (tauh1, tauh2, tauh3)

        self._maybe_publish_torques((tau1, tau2, tau3), (tauh1, tauh2, tauh3))

    # -------------------------
    # Publish helper
    # -------------------------
    def _maybe_publish_torques(self, tau_raw: Tuple[float, float, float], tau_hat: Tuple[float, float, float]):
        if not bool(self.get_parameter('publish_torques').value):
            return

        now = time.monotonic()
        limit_hz = max(1.0, float(self.get_parameter('torque_pub_hz_limit').value))
        min_dt = 1.0 / limit_hz
        if (now - self._last_tau_pub_t) < min_dt:
            return

        self._last_tau_pub_t = now

        m1 = Float32MultiArray()
        m1.data = [float(tau_raw[0]), float(tau_raw[1]), float(tau_raw[2])]
        self.tau_raw_pub.publish(m1)

        m2 = Float32MultiArray()
        m2.data = [float(tau_hat[0]), float(tau_hat[1]), float(tau_hat[2])]
        self.tau_hat_pub.publish(m2)

    # -------------------------
    # Torque-watch (delta over window of tau_hat)
    # NOTE: uses latest tau_hat from always-on stream to avoid double-updating RLS.
    # -------------------------
    def set_torque_watch(self, on: bool):
        self._watching = bool(on)
        self._tau_hist.clear()

        b = Bool()
        b.data = self._watching
        self.watch_pub.publish(b)

        kt = float(self.get_parameter('kt_nm_per_a').value)
        window_ms = float(self.get_parameter('window_ms').value)
        thr = float(self.get_parameter('tau_delta_threshold_nm').value)
        poll_hz = float(self.get_parameter('poll_hz').value)
        lam = float(self.get_parameter('rls_lambda').value)

        if self._watching:
            print(f"[watch] ON  window={window_ms:.1f}ms  thr={thr:.4f}Nm  poll={poll_hz:.1f}Hz  Kt={kt:.3f}Nm/A  RLSλ={lam:.4f}")
        else:
            print("[watch] OFF")

    def _torque_watch_loop(self):
        while not self._shutdown_requested:
            if not self._watching:
                time.sleep(0.02)
                continue

            poll_hz = max(1.0, float(self.get_parameter('poll_hz').value))
            period = 1.0 / poll_hz

            window_s = max(0.001, float(self.get_parameter('window_ms').value) / 1000.0)
            thr = float(self.get_parameter('tau_delta_threshold_nm').value)
            warmup = int(self.get_parameter('rls_warmup_samples').value)

            # Pull latest RLS estimate (no extra RLS updates here)
            with self._tau_lock:
                tauh1, tauh2, tauh3 = self._latest_tau_hat

            t = time.monotonic()
            self._tau_hist.append((t, tauh1, tauh2, tauh3))

            cutoff = t - window_s
            while self._tau_hist and self._tau_hist[0][0] < cutoff:
                self._tau_hist.popleft()

            # don't trigger until estimator has warmed up
            if self._rls_n < warmup:
                time.sleep(period)
                continue

            if len(self._tau_hist) >= 2:
                _, a1, a2, a3 = self._tau_hist[0]
                _, b1, b2, b3 = self._tau_hist[-1]
                delta = abs(b1 - a1) + abs(b2 - a2) + abs(b3 - a3)

                if delta >= thr:
                    print(f"[watch] TRIGGER delta_tau_hat={delta:.4f}Nm >= {thr:.4f}Nm  -> OPEN (streamed)")

                    # stop watching + publish flag
                    self._watching = False
                    b = Bool()
                    b.data = False
                    self.watch_pub.publish(b)

                    self._tau_hist.clear()

                    # streamed open
                    # time.sleep(0.01)
                    open_time = float(self.get_parameter('trigger_open_time_s').value)
                    ease_name = str(self.get_parameter('trigger_open_ease').value)
                    self._stream_move_to(OPEN_DEG, 1, ease='out')

            time.sleep(period)

    # -------------------------
    # Action server stubs
    # -------------------------
    def goal_callback(self, goal_request):
        self.get_logger().info('Received goal')
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        self.get_logger().info('Received cancel')
        return CancelResponse.ACCEPT

    async def execute_callback(self, goal_handle):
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

    # -------------------------
    # Progress monitor
    # -------------------------
    def _monitor_loop(self):
        while not self._shutdown_requested:
            if not self.monitor_enabled:
                time.sleep(0.05)
                continue

            if not self.is_connected and not self.is_dummy:
                print("[monitor] not connected")
                time.sleep(MONITOR_DT)
                continue

            if self.last_move_start_deg is None or self.last_target_deg is None:
                print("[monitor] no target yet (press c or o first)")
                time.sleep(MONITOR_DT)
                continue

            cur = self.get_position_deg()
            if cur is None:
                time.sleep(MONITOR_DT)
                continue

            start = self.last_move_start_deg
            tgt = self.last_target_deg

            errors = []
            for a, b, c in zip(cur, tgt, start):
                denom = (b - c)
                if abs(denom) < 1e-4:
                    errors.append(0.0)
                else:
                    errors.append(abs((a - b) / denom))

            e_max = max(errors) if errors else 0.0
            arrived = all(e < ARRIVE_THRESHOLD for e in errors)

            print(f"[monitor] e_max={e_max:.3f}  arrived={arrived}")
            time.sleep(MONITOR_DT)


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
    except KeyboardInterrupt:
        pass
    finally:
        node._shutdown_requested = True
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
