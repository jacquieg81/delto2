import socket
import struct
import time
import csv
import numpy as np
from datetime import datetime

# =========================
# CONNECTION
# =========================
HOST = "169.254.186.72"
PORT = 10000

# =========================
# CRC + PACKETS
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
# MAIN COLLECTOR
# =========================
class LowLevelCollector:

    def __init__(self):
        print("=" * 70)
        print("ADVANCED LOW-LEVEL DATA COLLECTION")
        print("=" * 70)

        self.s = socket.socket()
        self.s.connect((HOST, PORT))
        self.s.settimeout(1)

        print("✅ Connected")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_filename = f"rich_dataset_{timestamp}.csv"

        self.csv_file = open(self.csv_filename, "w", newline="")
        self.writer = csv.writer(self.csv_file)

        self.writer.writerow([
            "timestamp",
            "motor1_pos","motor2_pos","motor3_pos","motor4_pos",
            "motor1_curr","motor2_curr","motor3_curr","motor4_curr",
            "duty_m3","duty_m4"
        ])

        print(f"✓ Logging to {self.csv_filename}")

    # =========================
    # ADVANCED EXCITATION
    # =========================
    def excitation(self, t):
        """
        Multi-mode excitation:
        - multi-frequency sinusoids
        - amplitude modulation
        - step reversals
        - hold regions
        """

        # ---- amplitude schedule ----
        if t < 30:
            A = 150
        elif t < 60:
            A = 300
        elif t < 90:
            A = 500
        else:
            A = 250

        # ---- multi-frequency base ----
        d3 = A * (
            0.6*np.sin(0.5*t) +
            0.3*np.sin(1.3*t) +
            0.2*np.sin(2.1*t)
        )

        d4 = A * (
            0.6*np.cos(0.4*t) +
            0.3*np.sin(1.1*t) +
            0.2*np.cos(1.7*t)
        )

        # ---- add step reversals every 20s ----
        if int(t // 20) % 2 == 1:
            d3 *= -1
            d4 *= -1

        # ---- hold region (friction capture) ----
        if 10 < (t % 40) < 12:
            d3 = 0
            d4 = 0

        return int(np.clip(d3, -600, 600)), int(np.clip(d4, -600, 600))

    # =========================
    # MAIN LOOP
    # =========================
    def run(self, duration=180):

        t0 = time.time()

        try:
            while time.time() - t0 < duration:

                # ---- READ ----
                self.s.send(build_read())
                data_raw = self.s.recv(1024)
                pos, cur = parse(data_raw)

                t = time.time() - t0

                # ---- CONTROL ----
                d3, d4 = self.excitation(t)

                duties = {i: 0 for i in range(1, 13)}
                duties[3] = d3
                duties[4] = d4

                self.s.send(build_duty(duties))

                # ---- LOG ----
                row = [
                    f"{t:.4f}",
                    pos[1], pos[2], pos[3], pos[4],
                    cur[1], cur[2], cur[3], cur[4],
                    d3, d4
                ]

                self.writer.writerow(row)

                time.sleep(0.01)  # 100 Hz

        except KeyboardInterrupt:
            print("🛑 Stopped by user")

        finally:
            self.cleanup()

    def cleanup(self):
        print("Cleaning up...")

        stop = build_duty({i: 0 for i in range(1, 13)})
        for _ in range(5):
            self.s.send(stop)
            time.sleep(0.05)

        self.csv_file.close()
        self.s.close()

        print(f"✓ Saved: {self.csv_filename}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    collector = LowLevelCollector()
    input("Press Enter to start collection...")
    collector.run(duration=600)
