import socket
import struct
import time
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# =========================
# CONNECTION
# =========================
HOST = "169.254.186.72"
PORT = 10000

# =========================
# LOAD MODEL
# =========================
data = np.load("ll_model2.npz")

print("NPZ keys:", data.files)
print("W1:", data["W1"].shape)
print("delays:", data["delays"])

# =========================
# NORMALIZATION (FROM MATLAB)
# =========================
mu_Q = np.array([
    -0.0009, 0.0045, 0.0063, 0.0312,
     0.5410, 0.3621, 1.3369, 2.4906
]) * 1e4

sigma_Q = np.array([
    0.0007, 0.0013, 0.0247, 0.0485,
    0.0635, 1.2219, 2.4081, 4.6573
]) * 1e4

mu_T = np.array([0, 0, 0.6821, -0.2875])
sigma_T = np.array([0, 0, 18.8073, 17.4680])

# =========================
# MODEL
# =========================
class TorquePredictorRT:
    def __init__(self, W1, b1, W2, b2, delays):
        self.W1 = W1
        self.b1 = b1.reshape(-1)
        self.W2 = W2
        self.b2 = b2.reshape(-1)

        self.delays = np.array(delays, dtype=int)
        self.buf = deque(maxlen=int(np.max(self.delays)))

        print("Expected input dim:", self.W1.shape[1])

    def update(self, q3, q4):
        # 🔥 FORCE ZERO VELOCITY (for debugging)
        qd = np.zeros(2)

        # feature = [q3, q4, q3dot, q4dot]
        feat = np.array([q3, q4, qd[0], qd[1]])

        # normalize
        idx = [2, 3, 6, 7]
        feat = (feat - mu_Q[idx]) / sigma_Q[idx]

        self.buf.appendleft(feat)

        if len(self.buf) < np.max(self.delays):
            return None

        seq = list(self.buf)

        x_list = []
        for d in self.delays:
            x_list.append(seq[d-1])

        x = np.concatenate(x_list)

        # forward pass
        h = np.tanh(self.W1 @ x + self.b1)
        y = self.W2 @ h + self.b2

        # denormalize
        y = y * sigma_T[[2,3]] + mu_T[[2,3]]

        return float(y[0]), float(y[1])


# =========================
# BUILD MODEL
# =========================
predictor = TorquePredictorRT(
    data["W1"],
    data["b1"],
    data["W2"],
    data["b2"],
    data["delays"]
)

print("✅ Predictor ready")

# =========================
# CRC
# =========================
def crc16_arc(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if (crc & 1) else (crc >> 1)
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


# =========================
# STEP → HOLD TEST
# =========================
def excitation(t):
    if t < 2:
        return 0, 0
    elif t < 6:
        return 300, 300
    elif t < 10:
        return 0, 0   # HOLD
    elif t < 14:
        return -300, -300
    elif t < 18:
        return 0, 0   # HOLD
    else:
        return 0, 0


# =========================
# MAIN
# =========================
def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.settimeout(1)

    print("✅ Connected")

    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1)

    t_buf = deque(maxlen=500)
    y3_hat_buf = deque(maxlen=500)
    y3_meas_buf = deque(maxlen=500)

    y4_hat_buf = deque(maxlen=500)
    y4_meas_buf = deque(maxlen=500)

    t0 = time.time()

    try:
        while True:
            s.send(build_read())
            data_raw = s.recv(1024)
            pos, cur = parse(data_raw)

            t = time.time() - t0

            q3 = pos[3]
            q4 = pos[4]

            pred = predictor.update(q3, q4)

            if pred is not None:
                tau3_hat, tau4_hat = pred

                t_buf.append(t)
                y3_hat_buf.append(tau3_hat)
                y3_meas_buf.append(cur[3])

                y4_hat_buf.append(tau4_hat)
                y4_meas_buf.append(cur[4])

            d3, d4 = excitation(t)

            duties = {i: 0 for i in range(1, 13)}
            duties[3] = d3
            duties[4] = d4

            s.send(build_duty(duties))

            # plotting
            if len(t_buf) > 10:
                ax1.cla()
                ax1.plot(t_buf, y3_hat_buf, label="pred")
                ax1.plot(t_buf, y3_meas_buf, label="meas")
                ax1.set_title("Joint 3 (Step/Hold)")
                ax1.legend()
                ax1.grid()

                ax2.cla()
                ax2.plot(t_buf, y4_hat_buf, label="pred")
                ax2.plot(t_buf, y4_meas_buf, label="meas")
                ax2.set_title("Joint 4 (Step/Hold)")
                ax2.legend()
                ax2.grid()

                plt.pause(0.001)

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("🛑 Stopping")

    finally:
        stop = build_duty({i: 0 for i in range(1, 13)})
        for _ in range(5):
            s.send(stop)
            time.sleep(0.05)
        s.close()


if __name__ == "__main__":
    main()

