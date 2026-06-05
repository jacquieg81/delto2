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

# ===== URDF =====
urdf_path = "/home/mithril/Devel/ros2_dg3f_ws/src/DELTO_ROS2/delto_description/urdf/delto_gripper_3f.urdf"   # <<< CHANGE THIS

model = pin.buildModelFromUrdf(urdf_path)
data = model.createData()

# ===== LIVE PLOT SETUP =====
plt.ion()

time_window = 200

fig, axs = plt.subplots(4, 1, figsize=(8, 10))
total_force_history = {
    "Fx": deque(maxlen=time_window),
    "Fy": deque(maxlen=time_window),
    "Fz": deque(maxlen=time_window),
    "mag": deque(maxlen=time_window)
}


force_history = {
    3: {"Fx": deque(maxlen=time_window),
        "Fy": deque(maxlen=time_window),
        "Fz": deque(maxlen=time_window),
        "mag": deque(maxlen=time_window)},
    7: {"Fx": deque(maxlen=time_window),
        "Fy": deque(maxlen=time_window),
        "Fz": deque(maxlen=time_window),
        "mag": deque(maxlen=time_window)},
    11: {"Fx": deque(maxlen=time_window),
         "Fy": deque(maxlen=time_window),
         "Fz": deque(maxlen=time_window),
         "mag": deque(maxlen=time_window)}
}

time_data = deque(maxlen=time_window)
t0 = time.time()

print("nq:", model.nq, "nv:", model.nv)

# ===== TORQUE CONSTANT =====
KT = 0.98 / 1000.0   # Nm per mA

# ===== FRAME MAPPING =====
finger_frames = {
    3: "F1_TIP",
    7: "F2_TIP",
    11: "F3_TIP"
}

frame_ids = {}

for m, name in finger_frames.items():
    try:
        fid = model.getFrameId(name)
        if fid >= len(model.frames):
            raise ValueError
        frame_ids[m] = fid
        print(f"✅ Motor {m} → Frame '{name}' (id={fid})")
    except:
        print(f"❌ ERROR: Frame '{name}' not found for motor {m}")

# ===== CRC =====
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

# ===== PACKETS =====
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

# ===== PARSE =====
def parse(data):
    pos = {}
    cur = {}
    i = 2
    for _ in range(12):
        mid = data[i]
        p = int.from_bytes(data[i+1:i+3], 'big', signed=True)
        c = int.from_bytes(data[i+3:i+5], 'big', signed=True)
        pos[mid] = p
        cur[mid] = c
        i += 5
    return pos, cur

# ===== FORCE FUNCTION =====
def compute_finger_force(q, motor_id, current):
    try:
        if motor_id not in frame_ids:
            print(f"⚠️ No frame for motor {motor_id}")
            return np.zeros(3)

        frame_id = frame_ids[motor_id]

        # REQUIRED PINOCCHIO CALLS
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        pin.computeJointJacobians(model, data, q)

        J = pin.computeFrameJacobian(
            model,
            data,
            q,
            frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

        Jv = J[0:3, :]

        tau = np.zeros(model.nv)

        joint_index = motor_id - 1
        if joint_index >= model.nv:
            return np.zeros(3)

        tau[joint_index] = KT * current

        # STABLE SOLVE (NO SEGFAULT)
        F = np.linalg.lstsq(Jv.T, tau, rcond=None)[0]

        return F

    except Exception as e:
        print("Force computation error:", e)
        return np.zeros(3)

# ===== MAIN =====
def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.settimeout(1)

    print("Connected")

    Kp = 1.5
    Kd = 0.002
    TARGET_CURRENT = 20

    prev_err = {i:0 for i in range(1,13)}
    prev_pos = {i:0 for i in range(1,13)}
    prev_time = time.time()

    phase = "approach"
    hold_time = 0.0
    baseline_current = {}

    prev_duty = {m: 0 for m in range(1,13)}

    targets = {
        1:0,   2:0,   3:700, 4:900,
        5:-600,6:0,   7:700, 8:900,
        9:600, 10:0, 11:700,12:900
    }

    def reached_target(pos, prev_pos):
        BASE_THRESH = 50
        DIST_THRESH = 100
        VEL_THRESH = 5

        base_joints = [1,2,5,6,9,10]
        distal_joints = [3,4,7,8,11,12]

        for m in base_joints:
            if abs(targets[m] - pos[m]) > BASE_THRESH:
                return False
            if abs(pos[m] - prev_pos[m]) > VEL_THRESH:
                return False

        for m in distal_joints:
            if abs(targets[m] - pos[m]) > DIST_THRESH:
                return False
            if abs(pos[m] - prev_pos[m]) > VEL_THRESH:
                return False

        return True

    try:
        while True:
            # ---- READ ----
            s.send(build_read())
            data_raw = s.recv(1024)
            pos, cur = parse(data_raw)

            now = time.time()
            dt = now - prev_time
            prev_time = now

            duties = {}

            # ===== BUILD q =====
            q = np.zeros(model.nq)
            for i in range(min(12, model.nq)):
                q[i] = pos[i+1] * 0.001   # ⚠️ tune scale

            # =========================
            # CONTROL (UNCHANGED)
            # =========================
            if phase == "approach":
                for m in range(1,13):
                    error = targets[m] - pos[m]
                    d_error = (error - prev_err[m]) / max(dt, 1e-3)
                    u = Kp * error + Kd * d_error
                    duties[m] = int(max(min(u, 600), -400))
                    prev_err[m] = error

                if reached_target(pos, prev_pos):
                    hold_time += dt
                    if hold_time > 0.5:
                        print("✅ FULLY REACHED TARGET")
                        phase = "contact"
                        hold_time = 0
                else:
                    hold_time = 0

            elif phase == "contact":
                contact_detected = False
                for m in range(1,13):
                    duties[m] = 0

                for m in [3,7,11]:
                    vel = abs(pos[m] - prev_pos[m])
                    c = abs(cur[m])
                    if vel < VEL_CONTACT_THRESH and c > CUR_CONTACT_THRESH:
                        contact_detected = True

                if not contact_detected:
                    for m in [3,7,11]:
                        duties[m] = 120
                else:
                    print("🤝 CONTACT DETECTED")
                    phase = "force"
                    for m in [3,7,11]:
                        baseline_current[m] = cur[m]

            elif phase == "force":
                for m in range(1,13):
                    duties[m] = 0

                t = time.time() - t0

                for m in [3,7,11]:
                    current = abs(cur[m])

                    # 🎯 desired trajectory
                    target = 20 + 5 * np.sin(2*np.pi*0.5*t)

                    # ===== FEEDFORWARD =====
                    Kff = 5.0   # 🔥 tune this
                    duty_ff = Kff * target

                    # ===== FEEDBACK =====
                    error = target - current
                    Kp = 2.0
                    duty_fb = Kp * error

                    # ===== TOTAL =====
                    duty = duty_ff + duty_fb

                    # clamp
                    duty = int(np.clip(duty, 0, 500))

                    duties[m] = duty

            # =========================
            # FORCE ESTIMATION
            # =========================
            # print("---- FORCE ESTIMATION ----")

            # for m in [3, 7, 11]:
            #     F = compute_finger_force(q, m, cur[m])

            #     Fx, Fy, Fz = F
            #     mag = np.linalg.norm(F)

            #     print(f"Finger {m}: "
            #           f"Fx={Fx:7.3f}, Fy={Fy:7.3f}, Fz={Fz:7.3f}, |F|={mag:7.3f}")

            t = time.time() - t0
            time_data.append(t)

            F_total = np.zeros(3)

            # ---- per finger ----
            for idx, m in enumerate([3, 7, 11]):
                F = compute_finger_force(q, m, cur[m])

                Fx, Fy, Fz = F
                mag = np.linalg.norm(F)

                F_total += F

                force_history[m]["Fx"].append(Fx)
                force_history[m]["Fy"].append(Fy)
                force_history[m]["Fz"].append(Fz)
                force_history[m]["mag"].append(mag)

                axs[idx].cla()
                axs[idx].plot(time_data, force_history[m]["Fx"], label="Fx")
                axs[idx].plot(time_data, force_history[m]["Fy"], label="Fy")
                axs[idx].plot(time_data, force_history[m]["Fz"], label="Fz")
                axs[idx].plot(time_data, force_history[m]["mag"], label="|F|", linewidth=2)

                axs[idx].set_title(f"Finger {m}")
                axs[idx].legend()
                axs[idx].grid()

            # ---- TOTAL FORCE ----
            Fx, Fy, Fz = F_total
            mag = np.linalg.norm(F_total)

            total_force_history["Fx"].append(Fx)
            total_force_history["Fy"].append(Fy)
            total_force_history["Fz"].append(Fz)
            total_force_history["mag"].append(mag)

            axs[3].cla()
            axs[3].plot(time_data, total_force_history["Fx"], label="Fx")
            axs[3].plot(time_data, total_force_history["Fy"], label="Fy")
            axs[3].plot(time_data, total_force_history["Fz"], label="Fz")
            axs[3].plot(time_data, total_force_history["mag"], label="|F|", linewidth=2)

            axs[3].set_title("Total Object Force")
            axs[3].legend()
            axs[3].grid()

            plt.pause(0.001)

            # ---- SEND ----
            s.send(build_duty(duties))
            prev_pos = pos.copy()

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("Stopping")
        stop = build_duty({i:0 for i in range(1,13)})
        for _ in range(5):
            s.send(stop)
            time.sleep(0.05)

    finally:
        s.close()

if __name__ == "__main__":
    main()