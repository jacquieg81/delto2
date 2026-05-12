import socket
import struct
import time

HOST = "169.254.186.72"
PORT = 10000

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
    pkt = bytearray()
    pkt.append(0x03)
    pkt.append(0x28)

    for i in range(1, 13):
        pkt.append(i)
        pkt += struct.pack(">h", duties.get(i, 0))

    pkt += struct.pack("<H", crc16_arc(pkt))
    return pkt

def parse_positions(data):
    positions = {}

    i = 2  # 🔥 correct start

    for _ in range(12):
        motor_id = data[i]

        pos = int.from_bytes(data[i+1:i+3], 'big', signed=True)
        cur = int.from_bytes(data[i+3:i+5], 'big', signed=True)

        positions[motor_id] = pos

        i += 5

    return positions


def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.settimeout(1)

    print("Connected")

    # 🔥 Tuned gains
    Kp = 1.0
    Kd = 0.005

    # 🔥 Adjust these based on your testing
    direction = {
        1:1, 2:1, 3:1, 4:1,
        5:1, 6:1, 7:1, 8:1,
        9:1,10:1,11:1,12:1
    }

    # 🔥 Targets
    targets = {
        1:0, 2:0, 3:700, 4:900,
        5:-600, 6:0, 7:700, 8:900,
        9:600,10:0,11:700,12:900
    }

    prev_errors = {i:0 for i in range(1,13)}
    prev_time = time.time()

    try:
        while True:
            # ---- READ ----
            s.send(build_read())
            data = s.recv(1024)
            positions = parse_positions(data)

            now = time.time()
            dt = now - prev_time
            prev_time = now

            duties = {}

            # ---- CONTROL ALL MOTORS ----
            for m in range(1, 13):
                pos = positions.get(m, 0)
                target = targets[m]

                error = target - pos
                d_error = (error - prev_errors[m]) / max(dt, 1e-3)

                u = direction[m] * (Kp * error + Kd * d_error)

                duty = int(max(min(u, 500), -500))  # 🔥 cap ±300

                duties[m] = duty
                prev_errors[m] = error

                print(f"M{m:02d} pos={pos:5d} target={target:3d} duty={duty:4d}")

            # ---- SEND ----
            s.send(build_duty(duties))

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("Stopping")

        stop_pkt = build_duty({i:0 for i in range(1,13)})
        for _ in range(5):
            s.send(stop_pkt)
            time.sleep(0.05)

    finally:
        s.close()


if __name__ == "__main__":
    main()