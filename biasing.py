import socket
import struct
import threading
import time
from collections import deque
import tkinter as tk
from tkinter import ttk
import numpy as np

HOST = "169.254.186.72"
PORT = 10000

VEL_CONTACT_THRESH = 2
CUR_CONTACT_THRESH = 15

Kp = 1.5
Kd = 0.002

CLOSE_Kp = 3.0
CLOSE_Kd = 0.005

CLOSE_SYNC_GAIN = 0.35
CLOSE_SYNC_GROUPS = {
    1: [3, 4],
    2: [5, 7, 8],
    3: [9, 11, 12],
}

CONTROL_DT = 0.02

FT_RELEASE_FORCE_THRESH = 0.15
FT_RELEASE_SLOPE_THRESH = 0.0
FT_RELEASE_CONFIRM_SAMPLES = 3
FT_RELEASE_WINDOW_SAMPLES = 5
FT_RELEASE_STATIONARY_VEL_THRESH = 5.0
FT_RELEASE_SETTLE_TIME = 1.5
FT_MONITOR_GRIP_SCALE = 0.10
FT_OPEN_FORCE_GAIN = 0.30
FT_MONITOR_PRINT_INTERVAL = 0.25
FT_MONITOR_DELTA_THRESH = 0.01
FT_RELEASE_STATIC_THRESH = 0.5
FT_RELEASE_ALLOW_BOTH_SIGNS = True
FT_RELEASE_POS_OPEN_THRESH = 1.0

KT = 0.98 / 1000.0

# =========================
# TARGETS
# =========================

ZERO_TARGETS = {
    i: 0 for i in range(1, 13)
}

STANDARD_CLOSED_TARGETS = {
    1:0,   2:0,   3:600, 4:800,
    5:-600,6:0,   7:600, 8:800,
    9:600, 10:0, 11:600,12:800
}

ZERO_FIXED_CLOSED_TARGETS = STANDARD_CLOSED_TARGETS.copy()
ZERO_FIXED_CLOSED_TARGETS[5] = 0
ZERO_FIXED_CLOSED_TARGETS[9] = 0
ZERO_FIXED_CLOSED_TARGETS[6] = 45
ZERO_FIXED_CLOSED_TARGETS[10] = -45

def build_open_targets(closed_targets):

    open_targets = closed_targets.copy()

    for m in [3,7,11]:
        open_targets[m] -= 250

    for m in [4,8,12]:
        open_targets[m] -= 50

    return open_targets

STANDARD_OPEN_TARGETS = build_open_targets(
    STANDARD_CLOSED_TARGETS
)

ZERO_FIXED_OPEN_TARGETS = build_open_targets(
    ZERO_FIXED_CLOSED_TARGETS
)

# =========================
# CRC
# =========================

def crc16_arc(data):

    crc = 0

    for b in data:

        crc ^= b

        for _ in range(8):

            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1

    return crc & 0xFFFF

# =========================
# PACKETS
# =========================

def build_read():

    pkt = bytes([0x01, 0x05, 0xEE])

    return pkt + struct.pack("<H", crc16_arc(pkt))

def build_duty(duties):

    pkt = bytearray([0x03, 0x28])

    for i in range(1, 13):

        pkt.append(i)
        pkt += struct.pack(">h", duties.get(i, 0))

    pkt += struct.pack("<H", crc16_arc(pkt))

    return pkt

# =========================
# PARSE
# =========================

def parse(data):

    pos = {}
    cur = {}

    i = 2

    for _ in range(12):

        mid = data[i]

        p = int.from_bytes(
            data[i+1:i+3],
            'big',
            signed=True
        )

        c = int.from_bytes(
            data[i+3:i+5],
            'big',
            signed=True
        )

        pos[mid] = p
        cur[mid] = c

        i += 5

    return pos, cur

# =========================
# CONTROLLER
# =========================

class GripperController:

    def __init__(self):
        self.ros_ready = False

        try:

            import rclpy
            from rclpy.node import Node
            from rclpy.executors import SingleThreadedExecutor
            from sensor_msgs.msg import JointState
            from geometry_msgs.msg import WrenchStamped

            rclpy.init()

            self._rclpy = rclpy
            self._ros_node = Node('biasing_publisher')
            self._joint_pub = self._ros_node.create_publisher(JointState, 'gripper/joint_states', 10)
            self._ft_sub = self._ros_node.create_subscription(
                WrenchStamped,
                'ft_data',
                self._ft_cb,
                10
            )
            self._ros_executor = SingleThreadedExecutor()
            self._ros_executor.add_node(self._ros_node)
            self._ros_thread = threading.Thread(target=self._ros_executor.spin, daemon=True)
            self._ros_thread.start()

            self.JointStateMsg = JointState
            self.WrenchStampedMsg = WrenchStamped
            self.ros_ready = True

        except Exception as e:

            print(f"ROS2 unavailable: {e}")

        self.sock = None

        self.connected = False

        self.running = True

        self.mode = "idle"
        self.phase = "idle"

        self.status = "DISCONNECTED"

        self.pos = {i:0 for i in range(1,13)}
        self.cur = {i:0 for i in range(1,13)}

        self.prev_pos = {i:0 for i in range(1,13)}
        self.prev_err = {i:0 for i in range(1,13)}

        self.prev_time = time.time()

        self.ft_z = 0.0
        self.ft_prev_z = 0.0
        self.ft_bias_z = 0.0
        self.ft_bias_ready = False
        self.ft_release_count = 0
        self.release_open_progress = 0.0
        self.ft_z_window = deque(maxlen=FT_RELEASE_WINDOW_SAMPLES)
        self.ft_monitor_last_print_time = 0.0
        self.ft_monitor_last_rel_z = None

        self.joint_names = [
            'F1M1', 'F1M2', 'F1M3', 'F1M4',
            'F2M1', 'F2M2', 'F2M3', 'F2M4',
            'F3M1', 'F3M2', 'F3M3', 'F3M4'
        ]

        self.target_force = 20.0

        self.close_profile = "standard"
        self.close_targets = (
            STANDARD_CLOSED_TARGETS.copy()
        )
        self.open_targets = (
            STANDARD_OPEN_TARGETS.copy()
        )

        self.hold_time = 0.0

        self.release_triggered = False

        self.force_start_time = 0

        self.delay_close_start_time = 0
        self.delay_close_seconds = 5.0
        self.delay_close_targets = self.pos.copy()

        self.baseline_current = {}

        self.control_thread = threading.Thread(
            target=self.control_loop,
            daemon=True
        )

        self.control_thread.start()

    # =========================
    # CONNECT
    # =========================

    def connect(self):

        try:

            self.status = "CONNECTING..."

            if self.sock is not None:

                try:

                    self.sock.close()

                except:

                    pass

            self.sock = socket.socket()

            self.sock.settimeout(5)

            self.sock.connect((HOST, PORT))

            self.sock.settimeout(1)

            self.connected = True

            self.status = "CONNECTED"

            print("Connected")

        except Exception as e:

            self.status = f"CONNECT FAILED: {e}"

            self.connected = False

            if self.sock is not None:

                try:

                    self.sock.close()

                except:

                    pass

                self.sock = None

            print(e)

    # =========================
    # FORCE SETTER
    # =========================

    def set_force(self, force):

        self.target_force = float(force)

        print(f"Target force -> {self.target_force}")

    def set_close_profile(self, profile):

        if profile == "zero_fixed":

            self.close_profile = profile
            self.close_targets = (
                ZERO_FIXED_CLOSED_TARGETS.copy()
            )
            self.open_targets = (
                ZERO_FIXED_OPEN_TARGETS.copy()
            )

        else:

            self.close_profile = "standard"
            self.close_targets = (
                STANDARD_CLOSED_TARGETS.copy()
            )
            self.open_targets = (
                STANDARD_OPEN_TARGETS.copy()
            )

        print(f"Close profile -> {self.close_profile}")

    # =========================
    # MODE
    # =========================

    def set_mode(self, mode):

        self.mode = mode

        self.release_triggered = False
        self.release_open_progress = 0.0

        if mode == "zero":
            self.phase = "zero"

        elif mode == "handover":
            self.phase = "approach"

        elif mode == "lock":
            self.phase = "lock"

            for m in range(1, 13):
                self.prev_err[m] = 0

            for m in [3, 7, 11]:
                self.baseline_current[m] = self.cur[m]

            self.force_start_time = time.time()

        elif mode == "open":
            self.phase = "open"

        elif mode == "delay_close":
            self.phase = "delay_close"
            self.delay_close_start_time = time.time()
            self.delay_close_targets = self.pos.copy()

            for m in range(1, 13):
                self.prev_err[m] = 0

        elif mode == "idle":
            self.phase = "idle"

        print(f"MODE -> {self.mode}")
        print(f"PHASE -> {self.phase}")

    # =========================
    # READ
    # =========================

    def read_state(self):

        self.sock.send(build_read())

        data_raw = self.sock.recv(1024)

        self.pos, self.cur = parse(data_raw)

    # =========================
    # SEND
    # =========================

    def send_duties(self, duties):

        self.sock.send(build_duty(duties))

    # =========================
    # FT CALLBACK
    # =========================

    def _ft_cb(self, msg):

        try:

            self.ft_prev_z = self.ft_z
            self.ft_z = float(msg.wrench.force.z)
            self.ft_z_window.append(self.ft_z)

        except Exception:

            pass

    # =========================
    # JOINT STATE PUBLISH
    # =========================

    def publish_joint_state(self, velocities):
        if not self.ros_ready:
            return

        try:

            msg = self.JointStateMsg()

            try:
                msg.header.stamp = self._ros_node.get_clock().now().to_msg()
            except Exception:
                # fallback to time values if clock unavailable
                pass

            msg.name = self.joint_names
            msg.position = [float(self.pos[m]) for m in range(1, 13)]
            msg.velocity = [float(velocities[m]) for m in range(1, 13)]
            msg.effort = [float(self.cur[m]) for m in range(1, 13)]

            self._joint_pub.publish(msg)

        except Exception as e:

            print(f"Joint state publish failed: {e}")
            self.ros_ready = False

    # =========================
    # PD CONTROL
    # =========================

    def pd_control(self, targets, dt, kp=Kp, kd=Kd):

        duties = {}

        for m in range(1,13):

            error = targets[m] - self.pos[m]

            d_error = (
                error - self.prev_err[m]
            ) / max(dt, 1e-3)

            u = kp * error + kd * d_error

            duties[m] = int(
                max(min(u, 700), -500)
            )

            self.prev_err[m] = error

        return duties

    def apply_close_sync(self, duties, targets):

        finger_errors = {}

        for finger, motors in CLOSE_SYNC_GROUPS.items():

            errors = [
                targets[m] - self.pos[m]
                for m in motors
            ]

            finger_errors[finger] = float(
                np.mean(errors)
            )

        mean_error = float(
            np.mean(list(finger_errors.values()))
        )

        for finger, motors in CLOSE_SYNC_GROUPS.items():

            sync_adjust = (
                CLOSE_SYNC_GAIN
                * (finger_errors[finger] - mean_error)
            )

            for m in motors:

                duties[m] += int(sync_adjust)

                duties[m] = int(
                    np.clip(
                        duties[m],
                        -900,
                        900
                    )
                )

        return duties

    # =========================
    # TARGET CHECK
    # =========================

    def reached_target(self):

        BASE_THRESH = 500
        DIST_THRESH = 400
        VEL_THRESH = 5

        base_joints = [1,2,5,6,9,10]
        distal_joints = [3,4,7,8,11,12]

        for m in base_joints:

            if abs(
                self.close_targets[m]
                - self.pos[m]
            ) > BASE_THRESH:

                return False

            if abs(
                self.pos[m]
                - self.prev_pos[m]
            ) > VEL_THRESH:

                return False

        for m in distal_joints:

            if abs(
                self.close_targets[m]
                - self.pos[m]
            ) > DIST_THRESH:

                return False

            if abs(
                self.pos[m]
                - self.prev_pos[m]
            ) > VEL_THRESH:

                return False

        return True

    # =========================
    # CONTROL LOOP
    # =========================

    def control_loop(self):

        while self.running:

            if not self.connected:

                time.sleep(0.1)
                continue

            try:

                # =========================
                # READ
                # =========================

                self.read_state()

                now = time.time()

                dt = now - self.prev_time

                self.prev_time = now

                velocities = {}

                for m in range(1,13):

                    velocities[m] = (
                        self.pos[m]
                        - self.prev_pos[m]
                    ) / max(dt, 1e-3)

                duties = {
                    i:0 for i in range(1,13)
                }

                # =========================
                # IDLE
                # =========================

                if self.phase == "idle":

                    self.status = "IDLE"

                # =========================
                # ZERO
                # =========================

                elif self.phase == "zero":

                    self.status = "ZERO"

                    duties = self.pd_control(
                        ZERO_TARGETS,
                        dt
                    )

                # =========================
                # APPROACH
                # =========================

                elif self.phase == "approach":

                    self.status = "APPROACH"

                    duties = self.pd_control(
                        self.close_targets,
                        dt,
                        kp=CLOSE_Kp,
                        kd=CLOSE_Kd
                    )

                    duties = self.apply_close_sync(
                        duties,
                        self.close_targets
                    )

                    if self.reached_target():

                        self.hold_time += dt

                        if self.hold_time > 0.5:

                            print(
                                "FULLY REACHED TARGET"
                            )

                            self.phase = "contact"

                            self.hold_time = 0

                    else:

                        self.hold_time = 0

                # =========================
                # DELAY CLOSE
                # =========================

                elif self.phase == "delay_close":

                    elapsed = time.time() - self.delay_close_start_time
                    remaining = max(
                        0.0,
                        self.delay_close_seconds - elapsed
                    )

                    self.status = (
                        f"DELAYING CLOSE "
                        f"({remaining:.1f}s)"
                    )

                    duties = self.pd_control(
                        self.delay_close_targets,
                        dt,
                        kp=CLOSE_Kp,
                        kd=CLOSE_Kd
                    )

                    if remaining <= 0:

                        self.phase = "approach"
                        self.status = "APPROACH"

                # =========================
                # LOCK
                # =========================

                elif self.phase == "lock":

                    self.status = "LOCK"

                    duties = self.pd_control(
                        self.close_targets,
                        dt,
                        kp=CLOSE_Kp,
                        kd=CLOSE_Kd
                    )

                    duties = self.apply_close_sync(
                        duties,
                        self.close_targets
                    )

                    grip_effort = int(self.target_force * 10)

                    # keep full grip when explicitly locking
                    print(f"LOCK: baseline={ {m: self.baseline_current.get(m,None) for m in [3,7,11]} } grip_effort={grip_effort}")

                    for m in [3,7,11]:

                        current_meas = abs(
                            self.cur[m]
                        )

                        target_current = (
                            self.baseline_current[m]
                            + grip_effort
                        )

                        error = (
                            target_current
                            - current_meas
                        )

                        duty = (
                            target_current
                            + 1.0 * error
                        )

                        duties[m] = int(
                            np.clip(
                                duty,
                                -900,
                                900
                            )
                        )

                # =========================
                # CONTACT
                # =========================

                elif self.phase == "contact":

                    self.status = "CONTACT"

                    contact_detected = False

                    duties = self.pd_control(
                        self.close_targets,
                        dt,
                        kp=CLOSE_Kp,
                        kd=CLOSE_Kd
                    )

                    duties = self.apply_close_sync(
                        duties,
                        self.close_targets
                    )

                    for m in [3,7,11]:

                        vel = abs(
                            self.pos[m]
                            - self.prev_pos[m]
                        )

                        c = abs(self.cur[m])

                        if (
                            vel < VEL_CONTACT_THRESH
                            and c > CUR_CONTACT_THRESH
                        ):

                            contact_detected = True

                    if not contact_detected:

                        for m in [3,7,11]:

                            duties[m] = 200

                    else:

                        print(
                            "CONTACT DETECTED"
                        )

                        self.phase = "force"

                        self.force_start_time = (
                            time.time()
                        )

                        self.ft_z_window.clear()
                        self.ft_bias_ready = False
                        self.ft_bias_z = 0.0
                        self.ft_release_count = 0
                        self.release_open_progress = 0.0

                        for m in [3,7,11]:

                            self.baseline_current[m] = (
                                self.cur[m]
                            )

                        print(
                            self.baseline_current
                        )

                # =========================
                # FORCE
                # =========================

                elif self.phase == "force":

                    force_elapsed = time.time() - self.force_start_time

                    ft_window_ready = (
                        len(self.ft_z_window)
                        >= FT_RELEASE_WINDOW_SAMPLES
                    )

                    ft_avg_z = float(
                        np.mean(self.ft_z_window)
                    ) if ft_window_ready else self.ft_z

                    if (
                        force_elapsed >= FT_RELEASE_SETTLE_TIME
                        and ft_window_ready
                        and not self.ft_bias_ready
                    ):

                        self.ft_bias_z = ft_avg_z
                        self.ft_bias_ready = True
                        self.ft_release_count = 0
                        self.ft_monitor_last_print_time = 0.0
                        self.ft_monitor_last_rel_z = None

                        print(
                            f"FT REBIASED: z0={self.ft_bias_z:+.3f}"
                        )

                    self.status = (
                        f"FORCE "
                        f"({self.target_force:.1f})"
                    )

                    duties = self.pd_control(
                        self.close_targets,
                        dt,
                        kp=CLOSE_Kp,
                        kd=CLOSE_Kd
                    )

                    duties = self.apply_close_sync(
                        duties,
                        self.close_targets
                    )

                    # =========================
                    # FORCE HOLD
                    # =========================

                    grip_effort = int(
                        self.target_force * 10
                    )

                    for m in [3,7,11]:

                        current_meas = abs(
                            self.cur[m]
                        )

                        target_current = (
                            self.baseline_current[m]
                            + grip_effort
                        )

                        error = (
                            target_current
                            - current_meas
                        )

                        duty = (
                            target_current
                            + 1.0 * error
                        )

                        duties[m] = int(
                            np.clip(
                                duty,
                                -900,
                                900
                            )
                        )

                    if force_elapsed < FT_RELEASE_SETTLE_TIME or not self.ft_bias_ready:

                        self.status = (
                            f"FORCE SETTLING "
                            f"({FT_RELEASE_SETTLE_TIME - force_elapsed:.1f}s)"
                        )

                        self.ft_release_count = 0

                    else:

                        self.status = (
                            f"FORCE MONITOR "
                            f"({self.target_force:.1f})"
                        )

                        # =========================
                        # RELEASE DETECTION (FT Z)
                        # =========================

                        ft_rel_z = self.ft_z - self.ft_bias_z
                        ft_prev_rel_z = self.ft_prev_z - self.ft_bias_z

                        ft_avg_rel_z = ft_avg_z - self.ft_bias_z

                        # choose threshold: static 1N after rebias, otherwise adaptive
                        active_thresh = (
                            FT_RELEASE_STATIC_THRESH
                            if self.ft_bias_ready
                            else FT_RELEASE_FORCE_THRESH
                        )

                        now_monitor = time.time()
                        dz_rel = 0.0

                        if self.ft_monitor_last_rel_z is not None:
                            dz_rel = ft_rel_z - self.ft_monitor_last_rel_z

                        if (
                            self.ft_monitor_last_rel_z is None
                            or abs(dz_rel) >= FT_MONITOR_DELTA_THRESH
                            or (
                                now_monitor - self.ft_monitor_last_print_time
                            ) >= FT_MONITOR_PRINT_INTERVAL
                        ):

                            print(
                                f"FT MONITOR z={ft_rel_z:+.3f} "
                                f"dz={dz_rel:+.3f} avg={ft_avg_rel_z:+.3f}"
                            )

                            self.ft_monitor_last_print_time = now_monitor
                            self.ft_monitor_last_rel_z = ft_rel_z

                        # Immediate positive open trigger (post-rebias)
                        if self.ft_bias_ready and ft_rel_z >= FT_RELEASE_POS_OPEN_THRESH:

                            print(
                                f"FT POSITIVE OPEN TRIGGER: z={ft_rel_z:+.3f} >= {FT_RELEASE_POS_OPEN_THRESH:.3f}"
                            )

                            self.release_open_progress = 1.0
                            self.phase = "release"
                            self.release_triggered = True

                        gripper_speed = float(
                            np.mean([
                                abs(velocities[m])
                                for m in range(1, 13)
                            ])
                        )

                        if FT_RELEASE_ALLOW_BOTH_SIGNS:

                            ft_rising = (
                                ft_window_ready
                                and gripper_speed < FT_RELEASE_STATIONARY_VEL_THRESH
                                and abs(ft_avg_rel_z) > active_thresh
                                and abs(ft_rel_z) > active_thresh
                                and abs(ft_rel_z - ft_prev_rel_z) >= FT_RELEASE_SLOPE_THRESH
                            )

                        else:

                            ft_rising = (
                                ft_window_ready
                                and gripper_speed < FT_RELEASE_STATIONARY_VEL_THRESH
                                and ft_avg_rel_z < -active_thresh
                                and ft_rel_z < -active_thresh
                                and (ft_rel_z - ft_prev_rel_z) <= -FT_RELEASE_SLOPE_THRESH
                            )

                        if ft_rising:

                            self.ft_release_count += 1

                        else:

                            self.ft_release_count = 0

                        if (
                            self.ft_release_count >= FT_RELEASE_CONFIRM_SAMPLES
                            and not self.release_triggered
                        ):

                            pull_info = None

                            if FT_RELEASE_ALLOW_BOTH_SIGNS:

                                pull_amount = max(0.0, abs(ft_rel_z) - active_thresh)

                            else:

                                pull_amount = max(0.0, (-ft_rel_z) - active_thresh)

                            print(
                                f"FT RELEASE DETECTED: z={ft_rel_z:+.3f} avg={ft_avg_rel_z:+.3f} "
                                f"speed={gripper_speed:.2f} pull={pull_amount:.3f} thresh={active_thresh:.3f}"
                            )

                            self.phase = "release"

                            self.release_triggered = True

                # =========================
                # RELEASE
                # =========================

                # =========================
                # RELEASE
                # =========================

                elif self.phase == "release":

                    ft_rel_z = self.ft_z - self.ft_bias_z

                    # use static threshold post-rebias to define pull amount
                    active_thresh = (
                        FT_RELEASE_STATIC_THRESH
                        if self.ft_bias_ready
                        else FT_RELEASE_FORCE_THRESH
                    )

                    if FT_RELEASE_ALLOW_BOTH_SIGNS:

                        pull_force = max(
                            0.0,
                            abs(ft_rel_z) - active_thresh
                        )

                    else:

                        pull_force = max(
                            0.0,
                            (-ft_rel_z) - active_thresh
                        )

                    desired_progress = float(
                        np.clip(
                            pull_force * FT_OPEN_FORCE_GAIN,
                            0.0,
                            1.0
                        )
                    )

                    self.release_open_progress = max(
                        self.release_open_progress,
                        desired_progress
                    )

                    print(
                        f"RELEASE PHASE: z={ft_rel_z:+.3f} pull={pull_force:.3f} "
                        f"desired={desired_progress:.3f} prog={self.release_open_progress:.3f}"
                    )

                    self.status = (
                        f"RELEASE Z={ft_rel_z:+.2f} "
                        f"OPEN={self.release_open_progress:.2f}"
                    )

                    release_targets = {}

                    for m in range(1, 13):

                        release_targets[m] = int(
                            round(
                                self.close_targets[m]
                                + self.release_open_progress
                                * (
                                    self.open_targets[m]
                                    - self.close_targets[m]
                                )
                            )
                        )

                    duties = self.pd_control(
                        release_targets,
                        dt,
                        kp=CLOSE_Kp,
                        kd=CLOSE_Kd
                    )

                    duties = self.apply_close_sync(
                        duties,
                        release_targets
                    )

                    for m in [3,7,11]:

                        duties[m] -= int(
                            150 * self.release_open_progress
                        )

                    # clamp AFTER modification
                    for m in duties:

                        duties[m] = int(
                            np.clip(
                                duties[m],
                                -700,
                                700
                            )
                        )

                    # detect completion
                    opened = True

                    for m in [3,4,7,8,11,12]:

                        if abs(
                            release_targets[m]
                            - self.pos[m]
                        ) > 100:

                            opened = False

                    if opened and self.release_open_progress >= 0.95:

                        print("OPEN COMPLETE")

                        self.phase = "open"

                # =========================
                # OPEN
                # =========================

                elif self.phase == "open":

                    self.status = "OPEN"

                    duties = self.pd_control(
                        self.open_targets,
                        dt
                    )

                # =========================
                # SEND
                # =========================

                self.send_duties(duties)

                try:
                    self.publish_joint_state(velocities)
                except Exception:
                    pass

                self.prev_pos = self.pos.copy()

                time.sleep(CONTROL_DT)

            except Exception as e:

                print(e)

                self.status = f"ERROR: {e}"

                time.sleep(0.1)

    # =========================
    # STOP
    # =========================

    def stop(self):

        self.running = False

        try:

            stop = build_duty({
                i:0 for i in range(1,13)
            })

            for _ in range(5):

                self.sock.send(stop)

                time.sleep(0.05)

            if self.sock is not None:

                self.sock.close()

            try:

                if hasattr(self, '_ros_executor') and self._ros_executor is not None:

                    try:

                        self._ros_executor.shutdown()

                    except:

                        pass

                if hasattr(self, '_ros_node') and self._ros_node is not None:

                    try:

                        self._ros_executor.remove_node(self._ros_node)
                        self._ros_node.destroy_node()

                    except:

                        pass

                if hasattr(self, '_rclpy') and self._rclpy is not None:

                    try:

                        self._rclpy.shutdown()

                    except:

                        pass

            except Exception:

                pass

        except:
            pass

# =========================
# CONTROLLER
# =========================

controller = GripperController()

# =========================
# GUI
# =========================

root = tk.Tk()

root.title("3F Gripper Controller")

root.geometry("500x650")

# =========================
# STATUS
# =========================

status_var = tk.StringVar()

status_var.set("DISCONNECTED")

def update_status():

    status_var.set(
        f"MODE: {controller.mode}\n"
        f"PHASE: {controller.phase}\n"
        f"CLOSE: {controller.close_profile}\n"
        f"STATUS: {controller.status}"
    )

    root.after(100, update_status)

status_label = ttk.Label(
    root,
    textvariable=status_var,
    font=("Arial", 14)
)

status_label.pack(pady=20)

# =========================
# BUTTONS
# =========================

def connect_pressed():

    threading.Thread(
        target=controller.connect,
        daemon=True
    ).start()

def zero_pressed():

    controller.set_mode("zero")

def close_pressed():

    controller.set_mode("handover")

def lock_pressed():

    controller.set_mode("lock")

def delayed_close_pressed():

    controller.set_mode("delay_close")

close_profile_var = tk.StringVar()

def refresh_close_profile_label():

    if controller.close_profile == "zero_fixed":

        close_profile_var.set("CLOSE PRESET: ZERO FIXED")

    else:

        close_profile_var.set("CLOSE PRESET: STANDARD")

def toggle_close_profile():

    if controller.close_profile == "zero_fixed":

        controller.set_close_profile("standard")

    else:

        controller.set_close_profile("zero_fixed")

    refresh_close_profile_label()

def open_pressed():

    controller.set_mode("open")

def stop_pressed():

    controller.set_mode("idle")

btn_connect = ttk.Button(
    root,
    text="CONNECT",
    command=connect_pressed
)

btn_connect.pack(pady=10)

btn_zero = ttk.Button(
    root,
    text="START / ZERO",
    command=zero_pressed
)

btn_zero.pack(pady=10)

btn_close = ttk.Button(
    root,
    text="CLOSE + HANDOVER",
    command=close_pressed
)

btn_close.pack(pady=10)

btn_close_lock = ttk.Button(
    root,
    text="LOCK POSITION",
    command=lock_pressed
)

btn_close_lock.pack(pady=10)

btn_delayed_close = ttk.Button(
    root,
    text="CLOSE + HANDOVER (5S DELAY)",
    command=delayed_close_pressed
)

btn_delayed_close.pack(pady=10)

refresh_close_profile_label()

btn_close_profile = ttk.Button(
    root,
    textvariable=close_profile_var,
    command=toggle_close_profile
)

btn_close_profile.pack(pady=10)

btn_open = ttk.Button(
    root,
    text="OPEN",
    command=open_pressed
)

btn_open.pack(pady=10)

btn_stop = ttk.Button(
    root,
    text="STOP",
    command=stop_pressed
)

btn_stop.pack(pady=10)

# =========================
# FORCE SLIDER
# =========================

force_title = ttk.Label(
    root,
    text="Target Grip Force",
    font=("Arial", 13)
)

force_title.pack(pady=(30,10))

force_value_var = tk.StringVar()

force_value_var.set("20 N")

def force_slider_changed(value):

    controller.set_force(float(value))

    force_value_var.set(
        f"{float(value):.1f} N"
    )

force_slider = tk.Scale(
    root,
    from_=0,
    to=100,
    orient=tk.HORIZONTAL,
    length=350,
    resolution=1,
    command=force_slider_changed
)

force_slider.set(20)

force_slider.pack()

force_value_label = ttk.Label(
    root,
    textvariable=force_value_var,
    font=("Arial", 12)
)

force_value_label.pack(pady=10)

# =========================
# CLEAN EXIT
# =========================

def on_close():

    controller.stop()

    root.destroy()

root.protocol(
    "WM_DELETE_WINDOW",
    on_close
)

update_status()

try:

    while True:

        root.update()

        time.sleep(0.01)

except KeyboardInterrupt:

    print("KeyboardInterrupt")

    controller.stop()

    root.destroy()

except tk.TclError:

    controller.stop()

finally:

    print("Exiting safely")