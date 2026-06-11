import signal
import socket
import struct
import json
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import ttk

import numpy as np
import pinocchio as pin

import matplotlib.pyplot as plt

from std_msgs.msg import String

HOST = "169.254.186.72"
PORT = 10000
CONTROL_DT = 0.02

Kp = 2
Kd = 0.002

STANDARD_CLOSED_TARGETS = {
    1: 0, 2: 0, 3: 1400, 4: 200,
    5: -600, 6: 0, 7: 1400, 8: 200,
    9: 600, 10: 0, 11: 1400, 12: 200,
}

STANDARD_OPEN_TARGETS = {
    1: 0, 2: 0, 3: 350, 4: 400,
    5: -600, 6: 0, 7: 350, 8: 400,
    9: 600, 10: 0, 11: 350, 12: 400,
}

HAND_TOPIC = "/person/depth"
HAND_CONFIRM_SAMPLES = 3
HAND_CLOSE_EPS = 0.0

FT_TOPIC = "ft_data"
FT_FORCE_RELEASE_THRESH = 1.0
FT_FORCE_CONFIRM_SAMPLES = 2
FT_BIAS_SETTLE_TIME = 1.5
FT_BIAS_WINDOW_SAMPLES = 5

LOOSEN_BLEND = 0.35
REGRIP_EXTRA_CLOSE = 80
LOOSEN_DUTY_SCALE = 0.1
REGRIP_DUTY_SCALE = 1.20
GRIP_MOTORS = (3, 4, 7, 8, 11, 12)
REBIAS_CLOSE_TOLERANCE = 50

OBJECT_ERROR_THRESH = 50
OBJECT_DUTY_THRESH = 150

# Contact detection parameters (velocity + current, same as working standalone script)
VEL_CONTACT_THRESH = 2       # encoder units/cycle — finger considered stopped
CUR_CONTACT_THRESH = 15      # mA — finger must be drawing current (actually pushing)
CONTACT_CONFIRM_CYCLES = 3   # consecutive cycles both conditions must hold
CONTACT_APPROACH_DUTY = 300  # fixed open-loop duty applied to tip motors during approach
                             # PD near target produces ~0 duty so fingers stop short;
                             # this constant push ensures fingers actually reach the object
CONTACT_HOLD_DUTY = 200      # duty to hold after contact detected

# Finger synchronization during closing
SYNC_LAG_THRESH = 20         # encoder counts — lag below this is ignored
SYNC_KP = 0.8                # proportional gain on lag → extra duty
SYNC_MAX_EXTRA_DUTY = 150    # cap on catch-up boost so it doesn't overshoot

# Base joint strict position control (motors 1,2,5,6,9,10)
# These are always overridden regardless of grip phase.
BASE_JOINT_TARGETS = {
    1: 0, 2: 0,       # finger 1 base, mid
    5: -600, 6: 0,    # finger 2 base, mid
    9: 600, 10: 0,    # finger 3 base, mid
}
BASE_KP = 5.0        # tighter than default Kp=2 — these joints must not drift
BASE_KD = 0.005
BASE_MAX_DUTY = 800


def crc16_arc(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def build_read():
    packet = bytes([0x01, 0x05, 0xEE])
    return packet + struct.pack("<H", crc16_arc(packet))


def build_duty(duties):
    packet = bytearray([0x03, 0x28])
    for motor_id in range(1, 13):
        packet.append(motor_id)
        packet += struct.pack(">h", duties.get(motor_id, 0))
    packet += struct.pack("<H", crc16_arc(packet))
    return packet


def parse(data):
    pos = {}
    cur = {}
    index = 2
    for _ in range(12):
        motor_id = data[index]
        pos[motor_id] = int.from_bytes(data[index + 1 : index + 3], "big", signed=True)
        cur[motor_id] = int.from_bytes(data[index + 3 : index + 5], "big", signed=True)
        index += 5
    return pos, cur


def blend_targets(tight_targets, loose_targets, blend):
    blend = float(np.clip(blend, 0.0, 1.0))
    mixed = {}
    for motor_id in range(1, 13):
        mixed[motor_id] = int(round(
            tight_targets[motor_id] + blend * (loose_targets[motor_id] - tight_targets[motor_id])
        ))
    return mixed


def nudge_closed_targets(targets, delta):
    tightened = targets.copy()
    for motor_id, value in targets.items():
        if value > 0:
            tightened[motor_id] = value + delta
        elif value < 0:
            tightened[motor_id] = value - delta
    return tightened


class GripperApp:
    def __init__(self):
        from collections import deque

        self.percent_blue = 0.0
        self.is_close = False

        self.ft_history = deque(maxlen=100000)

        self.wait_force_history = deque(maxlen=1000)
        self.in_wait_force_segment = False

        self.ft_x = 0.0
        self.ft_y = 0.0
        self.ft_z = 0.0

        self.handover_logged = False

        self.sock = None
        self.connected = False
        self.running = True

        self.pos = {i: 0 for i in range(1, 13)}
        self.cur = {i: 0 for i in range(1, 13)}
        self.prev_pos = {i: 0 for i in range(1, 13)}
        self.prev_err = {i: 0 for i in range(1, 13)}
        self.base_prev_err = {m: 0 for m in BASE_JOINT_TARGETS}
        self.prev_time = time.time()

        self.tight_targets = STANDARD_CLOSED_TARGETS.copy()
        self.loose_targets = blend_targets(STANDARD_CLOSED_TARGETS, STANDARD_OPEN_TARGETS, LOOSEN_BLEND)
        self.regrip_targets = nudge_closed_targets(STANDARD_CLOSED_TARGETS, REGRIP_EXTRA_CLOSE)
        self.open_targets = STANDARD_OPEN_TARGETS.copy()

        self.status = "DISCONNECTED"
        self.grip_state = "tight"

        # runtime thresholds (can be tuned from GUI)
        # self.hand_reset_thresh = float(HAND_RESET_THRESH)
        self.ft_force_release_thresh = float(FT_FORCE_RELEASE_THRESH)

        self.ft_z = 0.0
        self.ft_prev_z = 0.0
        self.ft_bias_z = 0.0
        self.ft_bias_ready = False
        self.ft_start_time = time.time()
        self.ft_window = deque(maxlen=FT_BIAS_WINDOW_SAMPLES)
        self.ft_force_count = 0

        self.hand_xyz = None
        self.hand_distance = None
        self.hand_near_count = 0
        self.hand_far_count = 0
        self.manual_mode = None
        self.grabbed = False

        # AUTO state machine
        self.auto_phase = "idle"
        self.auto_open_hold_until = 0.0
        self.auto_green_latched = False
        self.auto_delay_start = 0.0

        self._status_lock = threading.Lock()

        self.ros_ready = False
        self._rclpy = None
        self._ros_node = None
        self._ros_executor = None
        self._ros_thread = None
        self._ft_sub = None
        self._hand_sub = None

        self._start_ros()

        self.control_thread = threading.Thread(target=self.control_loop, daemon=True)
        self.control_thread.start()

        self.closed = False
        self.reached_duties = {}
        self.contact_detected = False
        self.contact_positions = {}
        self.last_duties = {i: 0 for i in range(1, 13)}
        self.urdf_path = "delto_gripper_3f.urdf"

        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.data = self.model.createData()
        self.frame_ids = {
            3: self.model.getFrameId("F1_TIP"),
            7: self.model.getFrameId("F2_TIP"),
            11: self.model.getFrameId("F3_TIP"),
        }

        self.KT = 0.98 / 1000.0

        # Contact detection state (velocity + current based)
        self._prev_close_pos = {i: 0 for i in range(1, 13)}
        self._contact_cur_count = {i: 0 for i in range(1, 13)}
        self._contact_motors = set()
        self._contact_pos = {}
        self._close_cycle = 0

    def save_handover_plot(self):

        samples = list(self.ft_history)

        if len(samples) < 10:
            print("Not enough FT data to plot")
            return

        t_raw = np.array([s["t"] for s in samples])
        fx = np.array([s["fx"] for s in samples])
        fy = np.array([s["fy"] for s in samples])
        fz = np.array([s["fz"] for s in samples])

        f_mag = np.sqrt(fx**2 + fy**2 + fz**2)

        # ---- peak detection ----
        peak_idx = np.argmax(f_mag)
        t_peak = t_raw[peak_idx]

        # ---- window size (seconds) ----
        WINDOW = 0.5

        # ---- mask ±1s around peak ----
        mask = (t_raw >= t_peak - WINDOW) & (t_raw <= t_peak + WINDOW)

        t = t_raw[mask] - t_peak
        fx = fx[mask]
        fy = fy[mask]
        fz = fz[mask]
        f_mag = f_mag[mask]

        plt.figure(figsize=(10, 6))

        plt.plot(t, fx, label="Fx")
        plt.plot(t, fy, label="Fy")
        plt.plot(t, fz, label="Fz")
        plt.plot(t, f_mag, "--", label="|F|")

        plt.axvline(0, linestyle="--", color="k", alpha=0.6)

        plt.title("FT Window Around Peak Force (±1s)")
        plt.xlabel("Time relative to peak (s)")
        plt.ylabel("Force (N)")
        plt.legend()
        plt.grid(True)

        filename = f"ft_peak_window_{int(time.time())}.png"
        plt.savefig(filename)
        plt.close()

        print(f"Saved {filename}")

    def publish_gripper_state(self):
        if not self.ros_ready:
            return

        try:
            msg = String()

            payload = {
                "grip_state": self.grip_state,
                "auto_phase": self.auto_phase,
                "grabbed": self.grabbed,
                "ft_z": self.ft_z,
                "ft_rel_z": (
                    self.ft_z - self.ft_bias_z
                    if self.ft_bias_ready
                    else self.ft_z
                ),
                "contact_detected": self.contact_detected,
            }

            msg.data = json.dumps(payload)
            self._state_pub.publish(msg)

        except Exception as e:
            print("State publish error:", e)


    def _reset_contact_state(self):
        self._contact_cur_count = {i: 0 for i in range(1, 13)}
        self._contact_motors.clear()
        self._contact_pos.clear()
        self._prev_close_pos = self.pos.copy()
        self._close_cycle = 0

    def compute_force_hold_duties(self, desired_force=15.0):
        duties = {i: 0 for i in range(1, 13)}
        q = np.zeros(self.model.nq)
        POSITION_SCALE = 0.001

        for i in range(min(12, self.model.nq)):
            q[i] = self.pos[i + 1] * POSITION_SCALE

        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        pin.computeJointJacobians(self.model, self.data, q)
        tau_gravity = pin.computeGeneralizedGravity(self.model, self.data, q)

        F_per_finger = np.array([0.0, 0.0, desired_force / 3.0])

        for motor_id in [3, 7, 11]:
            frame_id = self.frame_ids[motor_id]
            J = pin.computeFrameJacobian(
                self.model, self.data, q, frame_id,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            Jv = J[:3, :]
            tau_contact = Jv.T @ F_per_finger
            tau_des = tau_gravity + tau_contact
            joint_idx = motor_id
            desired_current = tau_des[joint_idx] / self.KT
            measured_current = self.cur[motor_id]
            current_error = desired_current - measured_current
            duty = 1.0 * desired_current + 2.0 * current_error
            duties[motor_id] = int(np.clip(duty, -900, 900))

        return duties

    def _set_status(self, value):
        with self._status_lock:
            self.status = value

    def _start_ros(self):
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from geometry_msgs.msg import WrenchStamped
            from std_msgs.msg import String

            rclpy.init()
            self._rclpy = rclpy
            self._ros_node = Node("hand_tracker_force_biasing")

            self._ft_sub = self._ros_node.create_subscription(
                WrenchStamped, FT_TOPIC, self._ft_cb, 10,
            )
            self._hand_sub = self._ros_node.create_subscription(
                String, HAND_TOPIC, self._hand_cb, 10,
            )

            self._ros_executor = SingleThreadedExecutor()
            self._ros_executor.add_node(self._ros_node)
            self._ros_thread = threading.Thread(target=self._ros_executor.spin, daemon=True)
            self._ros_thread.start()

            self._state_pub = self._ros_node.create_publisher(
                String,
                "/gripper_state",
                10
            )

            self.ros_ready = True
            print(f"ROS2 ready: FT={FT_TOPIC} HAND={HAND_TOPIC} kind=json-string")
        except Exception as exc:
            self.ros_ready = False
            self._set_status(f"ROS2 unavailable: {exc}")
            print(f"ROS2 unavailable: {exc}")

    def connect(self):
        try:
            self._set_status("CONNECTING...")
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
            self.sock = socket.socket()
            self.sock.settimeout(5)
            self.sock.connect((HOST, PORT))
            self.sock.settimeout(1)
            self.connected = True
            self._set_status("CONNECTED")
            print("Connected")
        except Exception as exc:
            self.connected = False
            self._set_status(f"CONNECT FAILED: {exc}")
            print(exc)
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None

    def _extract_position(self, hand_data):
        if not isinstance(hand_data, dict):
            return None

        # ------------------------------------------------------------
        # Case A: {"position": {"x":..,"y":..,"z":..}}
        # ------------------------------------------------------------
        position = hand_data.get("position")
        if isinstance(position, dict):
            if all(k in position for k in ("x", "y", "z")):
                return (
                    float(position["x"]),
                    float(position["y"]),
                    float(position["z"]),
                )

        # ------------------------------------------------------------
        # Case B: {"x":..,"y":..,"z":..} (flat format)
        # ------------------------------------------------------------
        if all(k in hand_data for k in ("x", "y", "z")):
            return (
                float(hand_data["x"]),
                float(hand_data["y"]),
                float(hand_data["z"]),
            )

        # ------------------------------------------------------------
        # Case C: pixel fallback (optional)
        # ------------------------------------------------------------
        mcp = hand_data.get("mcp_pixel_position")
        if isinstance(mcp, dict) and all(k in mcp for k in ("x", "y")):
            return float(mcp["x"]), float(mcp["y"]), None

        return None

    def _hand_cb(self, msg):
        try:
            payload = json.loads(getattr(msg, "data", "{}"))
        except Exception:
            return

        self.grabbed = payload.get("grabbed", False)
        self.percent_blue = float(payload.get("percent_blue", 0.0))
        self.is_close = float(payload.get("is_close", False))

    def _ft_cb(self, msg):

        try:
            self.ft_x = float(msg.wrench.force.x)
            self.ft_y = float(msg.wrench.force.y)
            self.ft_z = float(msg.wrench.force.z)

            self.ft_prev_z = self.ft_z

            self.ft_window.append(self.ft_z)

            self.ft_history.append({
                "t": time.time(),
                "fx": self.ft_x,
                "fy": self.ft_y,
                "fz": self.ft_z,
                "phase": self.auto_phase 
            })

        except Exception:
            pass

    def read_state(self):
        self.sock.send(build_read())
        data_raw = self.sock.recv(1024)
        self.pos, self.cur = parse(data_raw)

    def send_duties(self, duties, dt=CONTROL_DT):
        # Always enforce base joint positions before transmitting,
        # regardless of what the calling phase set for those motors.
        self._apply_base_joint_control(duties, dt)
        self.last_duties = duties.copy()
        self.sock.send(build_duty(duties))

    def pd_control(self, targets, dt, kp=Kp, kd=Kd):
        duties = {}
        for motor_id in range(1, 13):
            error = targets[motor_id] - self.pos[motor_id]
            d_error = (error - self.prev_err[motor_id]) / max(dt, 1e-3)
            duty = kp * error + kd * d_error
            duties[motor_id] = int(np.clip(duty, -800, 800))
            self.prev_err[motor_id] = error
        return duties

    def _apply_base_joint_control(self, duties, dt):
        """Override base/mid joint duties with strict high-gain PD.
        Called on every duties dict before send_duties, regardless of grip phase.
        Motors 1,2 (finger 1), 5,6 (finger 2), 9,10 (finger 3) are always controlled here.
        """
        for m, target in BASE_JOINT_TARGETS.items():
            error = target - self.pos[m]
            d_error = (error - self.base_prev_err[m]) / max(dt, 1e-3)
            duty = BASE_KP * error + BASE_KD * d_error
            duties[m] = int(np.clip(duty, -BASE_MAX_DUTY, BASE_MAX_DUTY))
            self.base_prev_err[m] = error
        return duties

    def _update_ft_bias(self, elapsed):
        if self.ft_bias_ready:
            return
        if elapsed < FT_BIAS_SETTLE_TIME:
            return
        if len(self.ft_window) < FT_BIAS_WINDOW_SAMPLES:
            return
        self.ft_bias_z = float(np.mean(self.ft_window))
        self.ft_bias_ready = True
        self.ft_force_count = 0
        print(f"FT biased at z0={self.ft_bias_z:+.3f}")

    def _rebias_ft_from_window(self):
        if len(self.ft_window) == 0:
            print("No FT data available, skipping rebias")
            return True
        if len(self.ft_window) < FT_BIAS_WINDOW_SAMPLES:
            return False
        self.ft_bias_z = float(np.mean(self.ft_window))
        self.ft_bias_ready = True
        self.ft_force_count = 0
        self.ft_prev_z = self.ft_z
        print(f"FT rebiased at z0={self.ft_bias_z:+.3f}")
        return True

    def _is_at_closed_position(self):
        for motor_id in GRIP_MOTORS:
            if abs(self.pos[motor_id] - self.tight_targets[motor_id]) > REBIAS_CLOSE_TOLERANCE:
                return False
        return True

    # def set_hand_near_thresh(self, value):
    #     try:
    #         self.hand_near_thresh = float(value)
    #     except Exception:
    #         pass

    def set_hand_reset_thresh(self, value):
        try:
            self.hand_reset_thresh = float(value)
        except Exception:
            pass

    def set_ft_force_release_thresh(self, value):
        try:
            self.ft_force_release_thresh = float(value)
        except Exception:
            pass

    # def _target_from_hand(self):
    #     if self.hand_distance is None:
    #         return self.tight_targets.copy(), "tight", 1.0

    #     if self.hand_distance <= self.hand_near_thresh:
    #         proximity = 1.0 - float(np.clip(
    #             self.hand_distance / max(self.hand_near_thresh, 1e-6), 0.0, 1.0
    #         ))
    #         duty_scale = 1.0 - proximity * (1.0 - LOOSEN_DUTY_SCALE)
    #         duty_scale = 1 # DELETE THIS LINE!!!!!!!!
    #         print(
    #             f"hand={self.hand_distance:.1f} "
    #             f"proximity={proximity:.2f} "
    #             f"duty_scale={duty_scale:.2f}"
    #         )
    #         return self.tight_targets.copy(), "loosen", duty_scale

    #     if self.hand_distance > self.hand_reset_thresh:
    #         return self.tight_targets.copy(), "regrip", REGRIP_DUTY_SCALE

    #     return self.tight_targets.copy(), "tight", 1.0

    def _apply_grip_duty_scale(self, duties, scale):
        scaled = duties.copy()
        for motor_id in GRIP_MOTORS:
            scaled[motor_id] = int(np.clip(scaled[motor_id] * scale, -700, 700))
        return scaled

    def set_manual_mode(self, mode):
        if mode not in (None, "open", "close", "auto_delay"):
            raise ValueError(f"Unsupported manual mode: {mode}")
        self.manual_mode = mode
        if mode is None:
            # entering AUTO: begin with a close phase
            self.auto_phase = "close"
            self.auto_open_hold_until = 0.0
            self.auto_green_latched = False
            self.auto_delay_start = 0.0
            self._reset_contact_state()
            self._set_status("AUTO")
        elif mode == "auto_delay":
            self.auto_phase = "delay"
            self.auto_open_hold_until = 0.0
            self.auto_green_latched = False
            self.auto_delay_start = time.time()
            self._set_status("AUTO DELAY")
        else:
            self._set_status(mode.upper())

    def control_loop(self):
        while self.running:
            if not self.connected or self.sock is None:
                time.sleep(0.1)
                continue

            try:
                self.read_state()

                now = time.time()
                dt = now - self.prev_time
                self.prev_time = now

                self._update_ft_bias(now - self.ft_start_time)

                if self.manual_mode == "open":
                    self.grip_state = "manual_open"
                    duties = self.pd_control(self.open_targets, dt)
                    self.send_duties(duties, dt)
                    self.prev_pos = self.pos.copy()
                    time.sleep(CONTROL_DT)
                    continue

                # if self.manual_mode == "close":
                #     self.grip_state = "manual_close"
                #     duties = self.pd_control(self.tight_targets, dt)
                #     self.send_duties(duties, dt)
                #     self.prev_pos = self.pos.copy()
                #     time.sleep(CONTROL_DT)
                #     continue

                if self.manual_mode == "auto_delay":
                    elapsed_delay = now - self.auto_delay_start
                    if elapsed_delay < 5.0:
                        self.grip_state = "auto_delay_wait"
                        duties = self.pd_control(self.open_targets, dt)
                        self.send_duties(duties, dt)
                        self.prev_pos = self.pos.copy()
                        self._set_status(f"AUTO OPEN WAIT {5.0 - elapsed_delay:.1f}s")
                        time.sleep(CONTROL_DT)
                        continue

                    self.manual_mode = None
                    self.auto_phase = "close"
                    self._reset_contact_state()

                ft_rel_z = self.ft_z - self.ft_bias_z if self.ft_bias_ready else self.ft_z
                force_detected = abs(ft_rel_z) >= self.ft_force_release_thresh

                if force_detected:
                    self.ft_force_count += 1
                else:
                    self.ft_force_count = max(0, self.ft_force_count - 1)

                hand_near = self.grabbed
                green_now = hand_near and force_detected

                if not green_now:
                    self.auto_green_latched = False

                if hand_near:
                    self.hand_near_count += 1
                    self.hand_far_count = 0
                else:
                    self.hand_far_count += 1
                    self.hand_near_count = 0

                # hand_targets, hand_state, hand_duty_scale = self._target_from_hand()

                # ----------------------------------------------------------------
                # AUTO state machine
                # ----------------------------------------------------------------
                if self.manual_mode is None:

                    self.publish_gripper_state()

                    # -- CLOSE phase: drive tip motors open-loop; detect contact by vel+current --
                    if self.auto_phase == "close":
                        self.grip_state = "auto_close"
                        self._close_cycle += 1
                        duties = self.pd_control(self.tight_targets, dt)

                        # Drive tip motors with a fixed open-loop duty so fingers
                        # actually push into the object. PD control near the target
                        # produces near-zero duty and fingers stop short.
                        for m in [3, 4, 7, 8, 11, 12]:
                            if m not in self._contact_motors:
                                target_sign = 1 if self.tight_targets[m] > 0 else -1
                                duties[m] = target_sign * CONTACT_APPROACH_DUTY

                        # Finger sync: find the most-advanced tip (highest absolute pos
                        # toward its target) and add a catch-up boost to any finger
                        # lagging behind. This ensures simultaneous contact arrival.
                        free_motors = [m for m in [3, 4, 7, 8, 11, 12] if m not in self._contact_motors]
                        if len(free_motors) > 1:
                            # Progress = how far each finger has moved toward its target
                            progress = {
                                m: abs(self.pos[m]) for m in free_motors
                            }
                            max_progress = max(progress.values())
                            for m in free_motors:
                                lag = max_progress - progress[m]
                                if lag > SYNC_LAG_THRESH:
                                    target_sign = 1 if self.tight_targets[m] > 0 else -1
                                    catchup = int(np.clip(SYNC_KP * lag, 0, SYNC_MAX_EXTRA_DUTY))
                                    duties[m] = target_sign * (CONTACT_APPROACH_DUTY + catchup)

                        # Contact detection: low velocity AND current above threshold
                        for m in [3, 4, 7, 8, 11, 12]:
                            vel = abs(self.pos[m] - self._prev_close_pos[m])
                            c = abs(self.cur[m])
                            if vel < VEL_CONTACT_THRESH and c > CUR_CONTACT_THRESH:
                                self._contact_cur_count[m] += 1
                            else:
                                self._contact_cur_count[m] = 0

                            if (
                                self._contact_cur_count[m] >= CONTACT_CONFIRM_CYCLES
                                and m not in self._contact_motors
                            ):
                                self._contact_motors.add(m)
                                self._contact_pos[m] = self.pos[m]
                                print(
                                    f"Contact on motor {m} at pos={self.pos[m]} "
                                    f"vel={vel} cur={c}"
                                )

                        # Hold contacted fingers steady with constant duty
                        for m in self._contact_motors:
                            target_sign = 1 if self.tight_targets[m] > 0 else -1
                            duties[m] = target_sign * CONTACT_HOLD_DUTY

                        self._prev_close_pos = self.pos.copy()

                        object_grasped = len(self._contact_motors) >= 2
                        self.closed = self._is_at_closed_position()

                        if self.closed or object_grasped:
                            self.contact_detected = True
                            # Build full 12-motor hold targets: use detected contact
                            # position for tip motors, current pos for all others
                            self.contact_positions = {
                                m: self._contact_pos.get(m, self.pos[m])
                                for m in range(1, 13)
                            }
                            self.reached_duties = duties.copy()
                            self._reset_contact_state()
                            self.auto_phase = "rebias"
                            self._set_status("AUTO-CLOSED")
                        else:
                            contacted = sorted(self._contact_motors)
                            self._set_status(
                                f"AUTO-CLOSE contacted={contacted} "
                                f"counts={[self._contact_cur_count[m] for m in [3,7,11]]}"
                            )

                        self.send_duties(duties, dt)
                        self.prev_pos = self.pos.copy()
                        time.sleep(CONTROL_DT)
                        continue

                    # -- REBIAS phase: settle FT bias at closed/contact position --
                    if self.auto_phase == "rebias":
                        self.grip_state = "auto_rebias"

                        # Hold contact: use detected contact positions to maintain gentle force
                        hold_targets = self.contact_positions if self.contact_positions else self.tight_targets
                        duties = self.pd_control(hold_targets, dt)

                        # Apply small constant hold duty on contacted motors
                        for m in [3, 4, 7, 8, 11, 12]:
                            if m in (self.contact_positions or {}):
                                target_sign = 1 if self.tight_targets[m] > 0 else -1
                                duties[m] = target_sign * CONTACT_HOLD_DUTY

                        self.send_duties(duties, dt)
                        self.prev_pos = self.pos.copy()

                        if self._rebias_ft_from_window():
                            self.auto_phase = "wait_force"
                            self.wait_force_history.clear()
                            self.in_wait_force_segment = True
                            self._set_status("AUTO-WAIT")
                        else:
                            self._set_status("AUTO-REBIASING")
                        time.sleep(CONTROL_DT)
                        self.auto_phase = "wait_force"
                        self.wait_force_history.clear()
                        self.in_wait_force_segment = True
                        self._set_status("AUTO-WAIT")
                        continue

                    # -- WAIT_FORCE phase: hold object; loosen as hand approaches; release on FT+hand --
                    if self.auto_phase == "wait_force":
                        self.grip_state = "auto_wait_force"

                        hold_targets = self.contact_positions if self.contact_positions else self.tight_targets
                        duties = self.pd_control(hold_targets, dt)

                        # Scale down grip duty as hand gets closer, same as legacy loosen logic.
                        # proximity=0 at hand_near_thresh, proximity=1 at distance=0.
                        if hand_near:
                            duty_scale = 0.5
                            for m in [3, 7, 11]:
                                if m in (self.contact_positions or {}):
                                    target_sign = 1 if self.tight_targets[m] > 0 else -1
                                    loosened = int(np.clip(
                                        target_sign * CONTACT_HOLD_DUTY * duty_scale,
                                        -800, 800
                                    ))
                                    duties[m] = loosened
                            self.grip_state = "auto_loosen"
                        else:
                            # Hand not near — hold at full contact duty
                            for m in [3, 7, 11]:
                                if m in (self.contact_positions or {}):
                                    target_sign = 1 if self.tight_targets[m] > 0 else -1
                                    duties[m] = target_sign * CONTACT_HOLD_DUTY

                        self.send_duties(duties, dt)
                        self.prev_pos = self.pos.copy()

                        # Release when hand is near AND FT exceeds threshold
                        if green_now and not self.auto_green_latched:
                            self.auto_green_latched = True
                            self.auto_phase = "open_hold"
                            self.auto_open_hold_until = now + 0.75
                            self._set_status(
                                f"AUTO-OPEN ft={ft_rel_z:+.3f} "
                                f"hand={self.hand_distance if self.hand_distance is not None else float('nan'):.3f}"
                            )
                        else:
                            self._set_status(
                                f"AUTO-WAIT "
                                f"hand={self.hand_distance if self.hand_distance is not None else float('nan'):.3f} "
                                f"ft={ft_rel_z:+.3f}"
                            )
                        time.sleep(CONTROL_DT)
                        continue

                    # -- OPEN_HOLD phase: release gripper for a short time, then rearm --
                    if self.auto_phase == "open_hold":
                        self.grip_state = "auto_release"
                        duties = self.pd_control(self.open_targets, dt)
                        self.send_duties(duties, dt)
                        self.prev_pos = self.pos.copy()
                        if now >= self.auto_open_hold_until and self.percent_blue > 0.5 and self.is_close:
                            print("trying to close again!")
                            if not self.handover_logged:
                                self.save_handover_plot()
                                self.handover_logged = True
                            self._reset_contact_state()
                            self.handover_logged = False
                            self.auto_phase = "close"
                            self._set_status("AUTO-REARM")
                        time.sleep(CONTROL_DT)
                        continue

                # ----------------------------------------------------------------
                # Legacy hand-reactive / manual-auto fallback
                # ----------------------------------------------------------------
                if hand_near and self.ft_force_count >= FT_FORCE_CONFIRM_SAMPLES:
                    self.grip_state = "release"
                    target_pose = self.open_targets.copy()
                    hand_duty_scale = 1.0
                    self._set_status(
                        f"RELEASE ft={ft_rel_z:+.3f} "
                        f"hand={self.hand_distance if self.hand_distance is not None else float('nan'):.3f}"
                    )
                elif hand_near and self.hand_near_count >= HAND_CONFIRM_SAMPLES:
                    self.grip_state = hand_state
                    target_pose = hand_targets
                    # self._set_status(
                    #     f"{self.grip_state.upper()} hand={self.hand_distance:.3f} ft={ft_rel_z:+.3f}"
                    # )
                else:
                    self.grip_state = "regrip" if self.hand_far_count >= HAND_CONFIRM_SAMPLES else "tight"
                    target_pose = self.tight_targets.copy()
                    hand_duty_scale = REGRIP_DUTY_SCALE if self.grip_state == "regrip" else 1.0
                    self._set_status(
                        f"{self.grip_state.upper()} "
                        f"hand={self.hand_distance if self.hand_distance is not None else float('nan'):.3f} "
                        f"ft={ft_rel_z:+.3f}"
                    )

                duties = self.pd_control(target_pose, dt)
                duties = self._apply_grip_duty_scale(duties, hand_duty_scale)
                self.send_duties(duties, dt)
                self.prev_pos = self.pos.copy()
                time.sleep(CONTROL_DT)

            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._set_status(f"ERROR: {type(exc).__name__}: {exc}")
                print(f"ERROR: {type(exc).__name__}: {exc}")
                time.sleep(0.1)

    def stop(self):
        self.running = False
        try:
            if self.sock is not None:
                stop_packet = build_duty({i: 0 for i in range(1, 13)})
                for _ in range(5):
                    try:
                        self.sock.send(stop_packet)
                    except Exception:
                        break
                    time.sleep(0.05)
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
        finally:
            self.connected = False
            try:
                if self._ros_executor is not None:
                    try:
                        self._ros_executor.shutdown()
                    except Exception:
                        pass
                if self._ros_node is not None:
                    try:
                        self._ros_node.destroy_node()
                    except Exception:
                        pass
                if self._rclpy is not None:
                    try:
                        self._rclpy.shutdown()
                    except Exception:
                        pass
            except Exception:
                pass


class GripperGUI:
    def __init__(self, root):
        self.root = root
        self.app = GripperApp()

        self.style = ttk.Style()
        self.style.configure("App.TFrame", background="#f2f2f2")
        self.style.configure("App.TLabel", background="#f2f2f2", foreground="#111111")
        self.style.configure("App.TButton", padding=4)
        self.style.configure("App.Horizontal.TScale", background="#f2f2f2")

        root.title("Hand Tracker FT Biasing")
        root.geometry("600x320")
        root.configure(background="#f2f2f2")

        self.status_var = tk.StringVar(value="DISCONNECTED")
        self.hand_var = tk.StringVar(value="HAND: none")
        self.force_var = tk.StringVar(value="FT: 0.000")
        self.state_var = tk.StringVar(value="STATE: tight")
        self.mode_var = tk.StringVar(value="MODE: auto")
        self.topic_var = tk.StringVar(value=f"HAND TOPIC: {HAND_TOPIC}")
        self.duties_var = tk.StringVar(value="DUTIES tip: -- base: --")

        title = ttk.Label(
            root, text="Hand + FT Gripper Biasing",
            font=("TkDefaultFont", 16, "bold"), style="App.TLabel"
        )
        title.pack(pady=(16, 8))

        self.status_label = ttk.Label(root, textvariable=self.status_var, style="App.TLabel")
        self.status_label.pack(pady=3)

        self.state_label = ttk.Label(root, textvariable=self.state_var, style="App.TLabel")
        self.state_label.pack(pady=3)

        self.mode_label = ttk.Label(root, textvariable=self.mode_var, style="App.TLabel")
        self.mode_label.pack(pady=3)

        self.hand_label = ttk.Label(root, textvariable=self.hand_var, style="App.TLabel")
        self.hand_label.pack(pady=3)

        self.force_label = ttk.Label(root, textvariable=self.force_var, style="App.TLabel")
        self.force_label.pack(pady=3)

        self.duties_label = ttk.Label(
            root, textvariable=self.duties_var,
            style="App.TLabel", font=("TkFixedFont", 9)
        )
        self.duties_label.pack(pady=2)

        self.topic_label = ttk.Label(root, textvariable=self.topic_var, style="App.TLabel")
        self.topic_label.pack(pady=3)

        # # Threshold controls
        # thresh_frame = ttk.Frame(root, style="App.TFrame")
        # thresh_frame.pack(pady=6)

        # self.hand_thresh_label = ttk.Label(
        #     thresh_frame, text=f"Hand near mm: {self.app.hand_near_thresh:.1f}",
        #     style="App.TLabel"
        # )
        # self.hand_thresh_label.grid(row=0, column=0, padx=6)

        # self.hand_thresh_scale = ttk.Scale(
        #     thresh_frame, from_=30.0, to=600.0, orient=tk.HORIZONTAL,
        #     style="App.Horizontal.TScale", command=self.on_hand_thresh_change
        # )
        # self.hand_thresh_scale.set(self.app.hand_near_thresh)
        # self.hand_thresh_scale.grid(row=0, column=1, padx=6)

        # self.ft_thresh_label = ttk.Label(
        #     thresh_frame, text=f"FT thresh N: {self.app.ft_force_release_thresh:.2f}",
        #     style="App.TLabel"
        # )
        # self.ft_thresh_label.grid(row=1, column=0, padx=6)

        # self.ft_thresh_scale = ttk.Scale(
        #     thresh_frame, from_=0.01, to=1.0, orient=tk.HORIZONTAL,
        #     style="App.Horizontal.TScale", command=self.on_ft_thresh_change
        # )
        # self.ft_thresh_scale.set(self.app.ft_force_release_thresh)
        # self.ft_thresh_scale.grid(row=1, column=1, padx=6)

        button_row = ttk.Frame(root, style="App.TFrame")
        button_row.pack(pady=18)

        self.connect_btn = ttk.Button(
            button_row, text="CONNECT", command=self.on_connect, style="App.TButton"
        )
        self.connect_btn.grid(row=0, column=0, padx=6)

        self.open_btn = ttk.Button(
            button_row, text="OPEN", command=self.on_open, style="App.TButton"
        )
        self.open_btn.grid(row=0, column=1, padx=6)

        self.close_btn = ttk.Button(
            button_row, text="CLOSE", command=self.on_close_gripper, style="App.TButton"
        )
        self.close_btn.grid(row=0, column=2, padx=6)

        self.auto_btn = ttk.Button(
            button_row, text="AUTO", command=self.on_auto, style="App.TButton"
        )
        self.auto_btn.grid(row=0, column=3, padx=6)

        self.auto_delay_btn = ttk.Button(
            button_row, text="AUTO 5S", command=self.on_auto_delay, style="App.TButton"
        )
        self.auto_delay_btn.grid(row=1, column=0, columnspan=2, padx=6, pady=(10, 0))

        self.stop_btn = ttk.Button(
            button_row, text="STOP", command=self.on_stop, style="App.TButton"
        )
        self.stop_btn.grid(row=1, column=2, columnspan=2, padx=6, pady=(10, 0))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.refresh_ui()

    def on_connect(self):
        threading.Thread(target=self.app.connect, daemon=True).start()

    # def on_hand_thresh_change(self, val):
    #     try:
    #         v = float(val)
    #         self.app.set_hand_near_thresh(v)
    #         self.hand_thresh_label.config(text=f"Hand near mm: {v:.1f}")
    #     except Exception:
    #         pass

    def on_ft_thresh_change(self, val):
        try:
            v = float(val)
            self.app.set_ft_force_release_thresh(v)
            self.ft_thresh_label.config(text=f"FT thresh N: {v:.2f}")
        except Exception:
            pass

    def on_open(self):
        self.app.set_manual_mode("open")

    def on_close_gripper(self):
        self.app.set_manual_mode("close")

    def on_auto(self):
        self.app.set_manual_mode(None)

    def on_auto_delay(self):
        self.app.set_manual_mode("auto_delay")

    def on_stop(self):
        self.app.stop()
        self.root.after(50, self.root.destroy)

    def on_close(self):
        self.on_stop()

    def _set_background(self, color):
        self.root.configure(background=color)
        self.style.configure("App.TFrame", background=color)
        self.style.configure("App.TLabel", background=color)
        self.style.configure("App.Horizontal.TScale", background=color)

    def _update_background_state(self):
        # hand_near = (
        #     self.app.hand_distance is not None
        #     and self.app.hand_distance <= self.app.hand_near_thresh
        # )
        hand_near = self.app.grabbed
        ft_rel_z = (
            self.app.ft_z - self.app.ft_bias_z
            if self.app.ft_bias_ready
            else self.app.ft_z
        )

        force_detected = abs(ft_rel_z) >= self.app.ft_force_release_thresh
        grabbed = bool(self.app.grabbed)

        if grabbed and force_detected:
            self._set_background("#3cb371")
        elif grabbed:
            self._set_background("#f5d742")
        elif force_detected:
            self._set_background("#5b8ff9")
        else:
            self._set_background("#f2f2f2")

    def refresh_ui(self):
        self._update_background_state()
        self.status_var.set(self.app.status)
        self.mode_var.set(
            f"MODE: {'manual ' + self.app.manual_mode if self.app.manual_mode else 'auto'}"
        )
        if self.app.hand_distance is None:
            self.hand_var.set("HAND: none")
        else:
            x, y, z = self.app.hand_xyz if self.app.hand_xyz is not None else (float("nan"),) * 3
            self.hand_var.set(
                f"HAND: d={self.app.hand_distance:.3f} xyz=({x:.3f}, {y:.3f}, {z:.3f})"
            )
        self.force_var.set(
            f"FT: {self.app.ft_z - self.app.ft_bias_z:+.3f} (raw {self.app.ft_z:+.3f})"
        )
        self.state_var.set(f"STATE: {self.app.grip_state}")
        self.topic_var.set(f"HAND TOPIC: {HAND_TOPIC}")

        # Tip motors (3,7,11) and base motors (1,5,9) — the ones that vary
        d = self.app.last_duties
        tip_str  = f"3:{d.get(3,0):+4d}  7:{d.get(7,0):+4d}  11:{d.get(11,0):+4d}"
        base_str = f"1:{d.get(1,0):+4d}  5:{d.get(5,0):+4d}   9:{d.get(9,0):+4d}"
        self.duties_var.set(f"TIP  {tip_str}    BASE  {base_str}")

        if self.app.running:
            self.root.after(100, self.refresh_ui)


def main():
    root = tk.Tk()
    gui = GripperGUI(root)

    def on_sigint(signum, frame):
        print("\nReceived Ctrl+C, disconnecting...")
        gui.on_stop()

    signal.signal(signal.SIGINT, on_sigint)
    root.mainloop()


if __name__ == "__main__":
    main()