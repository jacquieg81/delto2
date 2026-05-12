import socket
import struct
import time
import numpy as np
import pinocchio as pin
import matplotlib.pyplot as plt
from collections import deque

HOST = "169.254.186.72"
PORT = 10000

VEL_CONTACT_THRESH = 2
CUR_CONTACT_THRESH = 15

# 🔥 controls how aggressively robot fights pull
EXT_FORCE_THRESH = 80
POS_GAIN = 20.0

# ===== URDF =====
urdf_path = "/home/mithril/Devel/ros2_dg3f_ws/src/DELTO_ROS2/delto_description/urdf/delto_gripper_3f.urdf"

model = pin.buildModelFromUrdf(urdf_path)
data = model.createData()

# ===== PLOT =====
plt.ion()
time_window = 200

fig, axs = plt.subplots(1, 1, figsize=(8, 4))

time_data = deque(maxlen=time_window)
force_plot = deque(maxlen=time_window)
external_plot = deque(maxlen=time_window)

t0 = time.time()

# ===== TORQUE CONSTANT =====
KT = 0.98 / 1000.0

# ===== FRAME MAPPING =====
finger_frames = {3: "F1_TIP", 7: "F2_TIP", 11: "F3_TIP"}
frame_ids = {}

for m, name in finger_frames.items():
    try:
        frame_ids[m] = model.getFrameId(name)
        print(f"✅ Motor {m} → {name}")
    except:
        print(f"❌ Missing frame {name}")

# ===== CRC =====
def crc16_arc(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if (crc & 1) else crc >> 1
    return crc & 0xFFFF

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

def parse(data):
    pos, cur = {}, {}
    i = 2
    for _ in range(12):
        mid = data[i]
        pos[mid] = int.from_bytes(data[i+1:i+3], 'big', signed=True)
        cur[mid] = int.from_bytes(data[i+3:i+5], 'big', signed=True)
        i += 5
    return pos, cur

# ===== FORCE =====
def compute_finger_force(q, motor_id, current):
    if motor_id not in frame_ids:
        return np.zeros(3)

    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    pin.computeJointJacobians(model, data, q)

    J = pin.computeFrameJacobian(
        model, data, q, frame_ids[motor_id],
        pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )

    Jv = J[0:3, :]
    tau = np.zeros(model.nv)

    idx = motor_id - 1
    if idx >= model.nv:
        return np.zeros(3)

    tau[idx] = KT * current
    return np.linalg.lstsq(Jv.T, tau, rcond=None)[0]

# ===== MAIN =====
def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.settimeout(1)

    print("Connected")

    prev_pos = {i:0 for i in range(1,13)}
    prev_time = time.time()

    phase = "approach"
    hold_position = None

    targets = {
        1:0,2:0,3:700,4:900,
        5:-600,6:0,7:700,8:900,
        9:600,10:0,11:700,12:900
    }

    while True:
        s.send(build_read())
        pos, cur = parse(s.recv(1024))

        now = time.time()
        dt = now - prev_time
        prev_time = now

        q = np.zeros(model.nq)
        for i in range(min(12, model.nq)):
            q[i] = pos[i+1] * 0.001

        velocities = {
            m: (pos[m] - prev_pos[m]) / max(dt, 1e-3)
            for m in range(1,13)
        }

        duties = {}

        # ===== APPROACH =====
        if phase == "approach":
            for m in range(1,13):
                duties[m] = int(np.clip(1.5*(targets[m]-pos[m]), -400, 600))

            if all(abs(pos[m]-targets[m]) < 100 for m in targets):
                phase = "contact"

        # ===== CONTACT =====
        elif phase == "contact":
            contact = False
            for m in [3,7,11]:
                if abs(velocities[m]) < VEL_CONTACT_THRESH and abs(cur[m]) > CUR_CONTACT_THRESH:
                    contact = True

            if not contact:
                for m in [3,7,11]:
                    duties[m] = 120
            else:
                print("🤝 Contact")
                phase = "force"
                hold_position = pos.copy()

        # ===== FORCE (HYBRID CONTROL) =====
        elif phase == "force":

            # ---- compute forces ----
            total_force = np.zeros(3)
            for m in [3,7,11]:
                total_force += compute_finger_force(q, m, cur[m])

            force_mag = np.linalg.norm(total_force)

            external_force_est = np.mean(
                [abs(velocities[m]) for m in [4,8,12]]
            )

            # 🔥 SMOOTH BLENDING
            alpha = np.clip(external_force_est / EXT_FORCE_THRESH, 0, 1)

            for m in [3,7,11]:

                # ----- force control -----
                force_duty = 120

                # ----- position recovery -----
                pos_error = hold_position[m] - pos[m]
                pos_duty = POS_GAIN * pos_error

                # ----- blend -----
                duty = (1 - alpha)*force_duty + alpha*pos_duty

                duties[m] = int(np.clip(duty, -600, 600))

            # ---- plotting ----
            t = time.time() - t0

            time_data.append(t)
            force_plot.append(force_mag)
            external_plot.append(external_force_est)

            n = min(len(time_data), len(force_plot), len(external_plot))

            axs.cla()
            axs.plot(list(time_data)[-n:], list(force_plot)[-n:], label="Grip Force")
            axs.plot(list(time_data)[-n:], list(external_plot)[-n:], label="External")

            axs.legend()
            axs.grid()

            plt.pause(0.001)

        # ===== SEND =====
        s.send(build_duty(duties))
        prev_pos = pos.copy()
        time.sleep(0.02)

# ===== RUN =====
if __name__ == "__main__":
    main()