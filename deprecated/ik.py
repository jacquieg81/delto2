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
# plt.ion()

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

ext_force_history = {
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

total_ext_force_history = {
    "Fx": deque(maxlen=time_window),
    "Fy": deque(maxlen=time_window),
    "Fz": deque(maxlen=time_window),
    "mag": deque(maxlen=time_window)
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

def send_trigger(cmd):
    try:
        s = socket.socket()
        s.settimeout(0.2)
        s.connect(("127.0.0.1", 5555))
        s.send(cmd.encode())
        s.close()
    except Exception as e:
        print(f"⚠️ FT trigger failed: {e}")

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
    release_triggered = False
    hold_time = 0.0
    baseline_current = {}

    prev_duty = {m: 0 for m in range(1,13)}

    targets = {
        1:0,   2:0,   3:700, 4:900,
        5:-600,6:0,   7:700, 8:900,
        9:600, 10:0, 11:700,12:900
    }

    steady_counter = 0


    def reached_target(pos, prev_pos):
        BASE_THRESH = 500
        DIST_THRESH = 400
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

            velocities = {}

            for m in range(1, 13):
                velocities[m] = (pos[m] - prev_pos[m]) / max(dt, 1e-3)

            # =========================
            # CONTROL (UNCHANGED)
            # =========================
            if phase == "approach":
                for m in range(1,13):
                    error = targets[m] - pos[m]
                    d_error = (error - prev_err[m]) / max(dt, 1e-3)
                    u = Kp * error + Kd * d_error
                    duties[m] = int(max(min(u, 700), -500))
                    prev_err[m] = error

                if reached_target(pos, prev_pos):
                    hold_time += dt
                    if hold_time > 0.5:
                        print("✅ FULLY REACHED TARGET")
                        phase = "contact"
                        hold_time = 0
                else:
                    hold_time = 0
                    print("not in reached target")

            elif phase == "contact":
                contact_detected = False
                for m in range(1,13):
                    error = targets[m] - pos[m]
                    d_error = (error - prev_err[m]) / max(dt, 1e-3)
                    u = Kp * error + Kd * d_error
                    duties[m] = int(max(min(u, 700), -500))
                    prev_err[m] = error

                for m in [3,7,11]:
                    vel = abs(pos[m] - prev_pos[m])
                    c = abs(cur[m])
                    if vel < VEL_CONTACT_THRESH and c > CUR_CONTACT_THRESH:
                        contact_detected = True

                if not contact_detected:
                    for m in [3,7,11]:
                        duties[m] = 200
                else:
                    print("🤝 CONTACT DETECTED")
                    send_trigger("start")
                    phase = "force"
                    for m in [3,7,11]:
                        baseline_current[m] = cur[m]
                    print(baseline_current)

            # =========================
            # FORCE PHASE (FIXED)
            # =========================
            elif phase == "force":

                # ===== CONSTANT GRIP FORCE =====
                Fz = 20.0   # 🔥 desired grip force (tune this)
                F_total_des = np.array([0.0, 0.0, Fz])
                F_per_finger = F_total_des / 3.0

                for m in range(1,13):
                    error = targets[m] - pos[m]
                    d_error = (error - prev_err[m]) / max(dt, 1e-3)
                    u = Kp * error + Kd * d_error
                    duties[m] = int(max(min(u, 700), -500))
                    prev_err[m] = error

                # ===== FORCE CONTROL =====
                for m in [3,7,11]:
                    if m not in frame_ids:
                        continue

                    frame_id = frame_ids[m]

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

                    tau_full = Jv.T @ F_per_finger
                    joint_index = m - 1
                    tau_cmd = tau_full[joint_index]

                    target_current = tau_cmd / KT
                    target_current = baseline_current[m] + target_current

                    current_meas = abs(cur[m])
                    error = target_current - current_meas

                    # 🔥 stable hold (FF + small feedback)
                    duty = target_current + 1.0 * error

                    duties[m] = int(np.clip(duty, -900, 900))

                # =========================
                # 🔥 RELEASE DETECTION (velocity-based)
                # =========================

                avg_vel = np.mean([abs(velocities[m]) for m in [4,8,12]])
                vel_flag = all(abs(velocities[m]) > 1 for m in [4,8,12])

                t_since_force = time.time() - t0
                ready_to_release = False

                # wait for system to settle
                if t_since_force > 4.0:
                    ready_to_release = True

                # trigger on motion
                if ready_to_release and avg_vel > 50 and not release_triggered:
                    print("🚨 PULL DETECTED → RELEASING")
                    phase = "release"
                    release_triggered = True
                    

                # =========================
                # OPTIONAL PLOT (velocity)
                # =========================
                time_data.append(time.time() - t0)

                # for idx, m in enumerate([3,7,11]):
                #     vel = velocities[m]
                #     force_history[m]["mag"].append(abs(vel))

                #     axs[idx].cla()
                #     axs[idx].plot(time_data, force_history[m]["mag"], label="velocity")
                #     axs[idx].legend()
                #     axs[idx].grid()

                # plt.pause(0.001)


            # =========================
            # RELEASE (FIXED)
            # =========================
            elif phase == "release":
                print("🟢 RELEASING GRIP")

                for m in range(1,13):
                    error = targets[m] - pos[m]
                    d_error = (error - prev_err[m]) / max(dt, 1e-3)
                    u = Kp * error + Kd * d_error
                    duties[m] = int(max(min(u, 700), -500))
                    prev_err[m] = error

                for m in [3,7,11]:
                    duties[m] = -500

                # 🔥 FIX: persist in release
                s.send(build_duty(duties))
                prev_pos = pos.copy()
                time.sleep(0.02)
                continue
            # ---- SEND ----
            s.send(build_duty(duties))
            prev_pos = pos.copy()

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("Stopping")
        send_trigger("stop")
        stop = build_duty({i:0 for i in range(1,13)})
        for _ in range(5):
            s.send(stop)
            time.sleep(0.05)

    finally:
        s.close()

if __name__ == "__main__":
    main()