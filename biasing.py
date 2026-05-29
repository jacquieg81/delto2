import socket
import struct
import threading
import time
import tkinter as tk
from tkinter import ttk
import numpy as np
import roslibpy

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

        self.ros_client = None
        self.joint_state_topic = None
        self.ros_ready = False

        try:

            self.ros_client = roslibpy.Ros(
                host='localhost',
                port=9090
            )
            self.joint_state_topic = roslibpy.Topic(
                self.ros_client,
                'gripper/joint_states',
                'sensor_msgs/JointState'
            )
            self.ros_client.run()
            self.ros_ready = True

        except Exception as e:

            print(f"ROS bridge unavailable: {e}")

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

            self.sock = socket.socket()

            self.sock.connect((HOST, PORT))

            self.sock.settimeout(1)

            self.connected = True

            self.status = "CONNECTED"

            print("Connected")

        except Exception as e:

            self.status = f"CONNECT FAILED: {e}"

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

        if mode == "zero":
            self.phase = "zero"

        elif mode == "handover":
            self.phase = "approach"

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
    # JOINT STATE PUBLISH
    # =========================

    def publish_joint_state(self, velocities):

        if not self.ros_ready:
            return

        try:

            stamp = time.time()

            msg = {
                'header': {
                    'stamp': {
                        'secs': int(stamp),
                        'nsecs': int((stamp % 1.0) * 1e9),
                    },
                    'frame_id': '',
                },
                'name': self.joint_names,
                'position': [
                    float(self.pos[m])
                    for m in range(1, 13)
                ],
                'velocity': [
                    float(velocities[m])
                    for m in range(1, 13)
                ],
                'effort': [
                    float(self.cur[m])
                    for m in range(1, 13)
                ],
            }

            self.joint_state_topic.publish(
                roslibpy.Message(msg)
            )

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

                    # =========================
                    # RELEASE DETECTION
                    # =========================

                    avg_vel = np.mean([
                        abs(velocities[m])
                        for m in [4,8,12]
                    ])

                    t_since_force = (
                        time.time()
                        - self.force_start_time
                    )

                    ready_to_release = (
                        t_since_force > 4.0
                    )

                    if (
                        ready_to_release
                        and avg_vel > 50
                        and not self.release_triggered
                    ):

                        print(
                            "PULL DETECTED"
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

                    self.status = "RELEASE"

                    duties = self.pd_control(
                        self.open_targets,
                        dt
                    )

                    # add opening bias
                    for m in [3,7,11]:

                        duties[m] -= 150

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
                            self.open_targets[m]
                            - self.pos[m]
                        ) > 100:

                            opened = False

                    if opened:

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
                self.publish_joint_state(velocities)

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

            self.sock.close()

            if self.joint_state_topic is not None:

                self.joint_state_topic.unadvertise()

            if self.ros_client is not None:

                self.ros_client.terminate()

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