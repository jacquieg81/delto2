#!/usr/bin/env python3

import socket
import struct
import time
import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin
import random

# ===== CONFIG =====
HOST = "169.254.186.72"
PORT = 10000

KT = 0.98 / 1000.0

URDF_PATH = "/home/mithril/Devel/ros2_dg3f_ws/src/DELTO_ROS2/delto_description/urdf/delto_gripper_3f.urdf"

# ===== PINOCCHIO =====
model = pin.buildModelFromUrdf(URDF_PATH)
data = model.createData()
model.gravity.linear = np.array([0, 0, -9.81])

joint_names = [
    'F1M1','F1M2','F1M3','F1M4',
    'F2M1','F2M2','F2M3','F2M4',
    'F3M1','F3M2','F3M3','F3M4'
]

name_to_idx = {n: model.getJointId(n) for n in joint_names}

def compute_tau(q, qd, qdd):
    q_full = pin.neutral(model)
    qd_full = np.zeros(model.nv)
    qdd_full = np.zeros(model.nv)

    tau = np.zeros(12)

    for i, name in enumerate(joint_names):
        j = model.joints[name_to_idx[name]]
        q_full[j.idx_q] = q[i]
        qd_full[j.idx_v] = qd[i]
        qdd_full[j.idx_v] = qdd[i]

    tau_full = pin.rnea(model, data, q_full, qd_full, qdd_full)

    for i, name in enumerate(joint_names):
        j = model.joints[name_to_idx[name]]
        tau[i] = tau_full[j.idx_v]

    return tau


# ===== SOCKET =====
def crc16_arc(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc & 0xFFFF

def build_read():
    pkt = bytes([0x01, 0x05, 0xEE])
    return pkt + struct.pack("<H", crc16_arc(pkt))

def build_duty(d):
    pkt = bytearray([0x03, 0x28])
    for i in range(1, 13):
        pkt.append(i)
        pkt += struct.pack(">h", d.get(i, 0))
    pkt += struct.pack("<H", crc16_arc(pkt))
    return pkt

def parse(data):
    pos, cur = {}, {}
    i = 2
    for _ in range(12):
        m = data[i]
        pos[m] = int.from_bytes(data[i+1:i+3], 'big', signed=True)
        cur[m] = int.from_bytes(data[i+3:i+5], 'big', signed=True)
        i += 5
    return pos, cur


# ===== RANDOM POSE =====
def random_pose():
    m3 = random.randint(-200, 900)
    m4 = random.randint(-300, 900)

    p = {i:0 for i in range(1,13)}
    p[3] = m3
    p[4] = m4
    return p


# ===== CONTROL + LOGGING =====
def run_motion(s, target, t0, log, state, duration=3.0):
    Kp, Kd = 1.0, 0.005

    prev_err = state["prev_err"]
    prev_q = state["prev_q"]
    prev_qd = state["prev_qd"]
    prev_time = state["prev_time"]

    t_start = time.time()

    while time.time() - t_start < duration:
        s.send(build_read())
        pos, cur = parse(s.recv(1024))

        now = time.time()
        dt = max(now - prev_time, 1e-3)

        q = np.array([pos[i+1] for i in range(12)]) * 0.1 * np.pi / 180

        if prev_q is None:
            qd = np.zeros(12)
        else:
            qd = (q - prev_q) / dt

        if prev_qd is not None:
            qd = 0.8 * prev_qd + 0.2 * qd

        if prev_qd is None:
            qdd = np.zeros(12)
        else:
            qdd = (qd - prev_qd) / dt

        tau = compute_tau(q, qd, qdd)

        # ===== CONTROL =====
        duties = {}
        for m in range(1, 13):
            e = target[m] - pos[m]
            de = (e - prev_err[m]) / dt
            duties[m] = int(np.clip(Kp*e + Kd*de, -500, 500))
            prev_err[m] = e

        s.send(build_duty(duties))

        # ===== LOG =====
        log["t"].append(time.time() - t0)

        # positions
        log["q3"].append(pos[3])
        log["q4"].append(pos[4])

        # velocities
        log["qd3"].append(qd[2])
        log["qd4"].append(qd[3])

        # torques
        log["tau3_actual"].append(KT * cur[3])
        log["tau4_actual"].append(KT * cur[4])

        log["tau3_model"].append(-tau[2])
        log["tau4_model"].append(-tau[3])

        state["prev_q"] = q
        state["prev_qd"] = qd
        state["prev_time"] = now

        time.sleep(0.02)


# ===== MAIN =====
def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.settimeout(1)

    log = {
        "t":[],
        "q3":[], "q4":[],
        "qd3":[], "qd4":[],
        "tau3_actual":[], "tau4_actual":[],
        "tau3_model":[], "tau4_model":[]
    }

    t0 = time.time()

    state = {
        "prev_err": {i:0 for i in range(1,13)},
        "prev_q": None,
        "prev_qd": None,
        "prev_time": time.time()
    }

    print("Collecting data...")

    for i in range(15):
        print(f"Motion {i+1}/15")
        pose = random_pose()
        run_motion(s, pose, t0, log, state, duration=2.0)
        run_motion(s, pose, t0, log, state, duration=3.0)

    s.close()

    # ===== DATA =====
    q3 = np.array(log["q3"])
    q4 = np.array(log["q4"])
    qd3 = np.array(log["qd3"])
    qd4 = np.array(log["qd4"])

    tm3 = np.array(log["tau3_model"])
    ta3 = np.array(log["tau3_actual"])

    tm4 = np.array(log["tau4_model"])
    ta4 = np.array(log["tau4_actual"])

    # ===== NORMALIZE =====
    q3_n = q3 / 1000.0
    q4_n = q4 / 1000.0
    qd3_n = qd3 / 10.0
    qd4_n = qd4 / 10.0

    dir3 = np.sign(qd3)
    dir4 = np.sign(qd4)

    # ===== MODEL JOINT 3 =====
    X3 = np.vstack([
        tm3,
        tm3*q3_n,
        tm3*q4_n,
        qd3_n,
        dir3,
        np.ones_like(tm3)
    ]).T

    p3 = np.linalg.lstsq(X3, ta3, rcond=None)[0]
    tau3_corr = X3 @ p3

    # ===== MODEL JOINT 4 =====
    X4 = np.vstack([
        tm4,
        tm4*q4_n,
        tm4*q3_n,
        qd4_n,
        dir4,
        np.ones_like(tm4)
    ]).T

    p4 = np.linalg.lstsq(X4, ta4, rcond=None)[0]
    tau4_corr = X4 @ p4

    # ===== BIN FUNCTION =====
    def bin_avg(x, y, bins=80):
        edges = np.linspace(np.min(x), np.max(x), bins)
        cx, cy = [], []
        for i in range(len(edges)-1):
            m = (x>=edges[i]) & (x<edges[i+1])
            if np.any(m):
                cx.append((edges[i]+edges[i+1])/2)
                cy.append(np.mean(y[m]))
        return np.array(cx), np.array(cy)

    # ===== PLOTTING (FULL UPGRADED) =====

    # ---- CONVERT TO DEGREES ----
    q3_deg = q3 * 0.1
    q4_deg = q4 * 0.1

    t = np.array(log["t"])

    # ---- COLORS ----
    FORWARD_COLOR = "tab:blue"
    BACKWARD_COLOR = "tab:orange"

    # ---- BIN FUNCTION ----
    def bin_avg(x, y, bins=80):
        edges = np.linspace(np.min(x), np.max(x), bins)
        cx, cy = [], []
        for i in range(len(edges)-1):
            m = (x>=edges[i]) & (x<edges[i+1])
            if np.any(m):
                cx.append((edges[i]+edges[i+1])/2)
                cy.append(np.mean(y[m]))
        return np.array(cx), np.array(cy)

    # ===== PLOTTING (FINAL POLISHED) =====

    # ---- CONVERT TO DEGREES ----
    q3_deg = q3 * 0.1
    q4_deg = q4 * 0.1

    t = np.array(log["t"])

    # ---- COLORS ----
    FORWARD_COLOR = "tab:blue"
    BACKWARD_COLOR = "tab:orange"

    # ---- BIN FUNCTION ----
    def bin_avg(x, y, bins=120):
        edges = np.linspace(np.min(x), np.max(x), bins)
        cx, cy = [], []
        for i in range(len(edges)-1):
            m = (x>=edges[i]) & (x<edges[i+1])
            if np.any(m):
                cx.append((edges[i]+edges[i+1])/2)
                cy.append(np.mean(y[m]))
        return np.array(cx), np.array(cy)

    # ---- SMOOTHING FUNCTION ----
    def smooth(y, k=5):
        return np.convolve(y, np.ones(k)/k, mode='same')


    # =========================
    # ===== JOINT 3 ===========
    # =========================
    plt.figure(figsize=(12,10))
    plt.suptitle("Joint 3 Torque Modeling and Hysteresis", fontsize=14)

    # --- 1. TORQUE VS TIME ---
    plt.subplot(2,2,1)
    plt.plot(t, tau3_corr, label="Model", color=FORWARD_COLOR)
    plt.plot(t, ta3, '--', label="Actual", color=BACKWARD_COLOR)

    plt.title("Torque vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.grid()

    # --- 2. MODEL VS ACTUAL ---
    plt.subplot(2,2,2)

    plt.scatter(tau3_corr, ta3, s=6, alpha=0.6)

    minv = min(np.min(tau3_corr), np.min(ta3))
    maxv = max(np.max(tau3_corr), np.max(ta3))
    plt.plot([minv, maxv], [minv, maxv], 'r--', label="Perfect fit")

    rmse3 = np.sqrt(np.mean((tau3_corr - ta3)**2))
    plt.text(0.05, 0.9, f"RMSE = {rmse3:.4f} Nm", transform=plt.gca().transAxes)

    plt.title("Model vs Actual")
    plt.xlabel("Model Torque (Nm)")
    plt.ylabel("Actual Torque (Nm)")
    plt.legend()
    plt.grid()

    # --- 3. RAW HYSTERESIS ---
    plt.subplot(2,2,3)

    f = qd3 > 0
    b = qd3 < 0

    plt.scatter(q3_deg[f], ta3[f], s=5, alpha=0.5,
                color=FORWARD_COLOR, label="Closing (loading)")
    plt.scatter(q3_deg[b], ta3[b], s=5, alpha=0.5,
                color=BACKWARD_COLOR, label="Opening (unloading)")

    plt.title("Hysteresis (Raw Data)")
    plt.xlabel("Joint 3 Angle (deg)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.grid()

    # --- 4. CLEAN HYSTERESIS ---
    plt.subplot(2,2,4)

    cf, mf = bin_avg(q3_deg[f], ta3[f])
    cb, mb = bin_avg(q3_deg[b], ta3[b])

    # smooth curves
    mf = smooth(mf)
    mb = smooth(mb)

    plt.plot(cf, mf, linewidth=2, color=FORWARD_COLOR,
            label="Closing (loading)")
    plt.plot(cb, mb, linewidth=2, color=BACKWARD_COLOR,
            label="Opening (unloading)")

    # hysteresis gap metric
    min_len = min(len(mf), len(mb))
    gap = np.abs(mf[:min_len] - mb[:min_len])
    mean_gap = np.mean(gap)

    plt.text(0.05, 0.85,
            f"Mean gap = {mean_gap:.4f} Nm",
            transform=plt.gca().transAxes)

    # reference vertical line (~mid configuration)
    mid_angle = np.mean(q3_deg)
    plt.axvline(mid_angle, linestyle='--', color='gray', alpha=0.5)

    plt.title("Hysteresis (Averaged)")
    plt.xlabel("Joint 3 Angle (deg)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.grid()

    plt.tight_layout()


    # =========================
    # ===== JOINT 4 ===========
    # =========================
    plt.figure(figsize=(12,10))
    plt.suptitle("Joint 4 Torque Modeling and Hysteresis", fontsize=14)

    # --- 1. TORQUE VS TIME ---
    plt.subplot(2,2,1)
    plt.plot(t, tau4_corr, label="Model", color=FORWARD_COLOR)
    plt.plot(t, ta4, '--', label="Actual", color=BACKWARD_COLOR)

    plt.title("Torque vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.grid()

    # --- 2. MODEL VS ACTUAL ---
    plt.subplot(2,2,2)

    plt.scatter(tau4_corr, ta4, s=6, alpha=0.6)

    minv = min(np.min(tau4_corr), np.min(ta4))
    maxv = max(np.max(tau4_corr), np.max(ta4))
    plt.plot([minv, maxv], [minv, maxv], 'r--', label="Perfect fit")

    rmse4 = np.sqrt(np.mean((tau4_corr - ta4)**2))
    plt.text(0.05, 0.9, f"RMSE = {rmse4:.4f} Nm", transform=plt.gca().transAxes)

    plt.title("Model vs Actual")
    plt.xlabel("Model Torque (Nm)")
    plt.ylabel("Actual Torque (Nm)")
    plt.legend()
    plt.grid()

    # --- 3. RAW HYSTERESIS ---
    plt.subplot(2,2,3)

    f = qd4 > 0
    b = qd4 < 0

    plt.scatter(q4_deg[f], ta4[f], s=5, alpha=0.5,
                color=FORWARD_COLOR, label="Closing (loading)")
    plt.scatter(q4_deg[b], ta4[b], s=5, alpha=0.5,
                color=BACKWARD_COLOR, label="Opening (unloading)")

    plt.title("Hysteresis (Raw Data)")
    plt.xlabel("Joint 4 Angle (deg)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.grid()

    # --- 4. CLEAN HYSTERESIS ---
    plt.subplot(2,2,4)

    cf, mf = bin_avg(q4_deg[f], ta4[f])
    cb, mb = bin_avg(q4_deg[b], ta4[b])

    mf = smooth(mf)
    mb = smooth(mb)

    plt.plot(cf, mf, linewidth=2, color=FORWARD_COLOR,
            label="Closing (loading)")
    plt.plot(cb, mb, linewidth=2, color=BACKWARD_COLOR,
            label="Opening (unloading)")

    min_len = min(len(mf), len(mb))
    gap = np.abs(mf[:min_len] - mb[:min_len])
    mean_gap = np.mean(gap)

    plt.text(0.05, 0.85,
            f"Mean gap = {mean_gap:.4f} Nm",
            transform=plt.gca().transAxes)

    mid_angle = np.mean(q4_deg)
    plt.axvline(mid_angle, linestyle='--', color='gray', alpha=0.5)

    plt.title("Hysteresis (Averaged)")
    plt.xlabel("Joint 4 Angle (deg)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.grid()

    plt.tight_layout()

    # ===== SHOW =====
    plt.show()


if __name__ == "__main__":
    main()