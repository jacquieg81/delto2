import socket
import struct
import time

HOST = "169.254.186.72"
PORT = 10000

VEL_CONTACT_THRESH = 2      # very small motion
CUR_CONTACT_THRESH = 15    # mA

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


# ===== MAIN =====
def main():
    s = socket.socket()
    s.connect((HOST, PORT))
    s.settimeout(1)

    print("Connected")

    # ---- GAINS (stable) ----
    Kp = 1.5
    Kd = 0.002

    Kp_I = 1.0
    Ki_I = 0.4
    Kd_I = 0.2 

    prev_error_I = {m: 0.0 for m in [3,7,11]}
    TARGET_CURRENT = 20   # start small (tune this!)

    integral_I = {m: 0.0 for m in [3,7,11]}

    # ---- TARGETS ----
    targets = {
        1:0,   2:0,   3:700, 4:900,
        5:-600,6:0,   7:700, 8:900,
        9:600, 10:0, 11:700,12:900
    }

    prev_err = {i:0 for i in range(1,13)}
    prev_pos = {i:0 for i in range(1,13)}
    prev_time = time.time()

    phase = "approach"
    hold_time = 0.0
    baseline_current = {}

    POS_THRESH = 100
    VEL_THRESH = 5

    prev_duty = {m: 0 for m in range(1,13)}

    def reached_target(pos, prev_pos):
        # 🔥 tighter thresholds for base joints
        BASE_THRESH = 50     # 5 degrees
        DIST_THRESH = 100    # 10 degrees
        VEL_THRESH = 5

        base_joints = [1,2,5,6,9,10]
        distal_joints = [3,4,7,8,11,12]

        # ---- base joints (STRICT) ----
        for m in base_joints:
            err = abs(targets[m] - pos[m])
            vel = abs(pos[m] - prev_pos[m])

            if err > BASE_THRESH:
                return False
            if vel > VEL_THRESH:
                return False

        # ---- distal joints (NORMAL) ----
        for m in distal_joints:
            err = abs(targets[m] - pos[m])
            vel = abs(pos[m] - prev_pos[m])

            if err > DIST_THRESH:
                return False
            if vel > VEL_THRESH:
                return False

        return True

    try:
        while True:
            # ---- READ ----
            s.send(build_read())
            data = s.recv(1024)
            pos, cur = parse(data)

            now = time.time()
            dt = now - prev_time
            prev_time = now

            duties = {}

            # =========================
            # PHASE 1: APPROACH
            # =========================
            if phase == "approach":
                for m in range(1,13):
                    error = targets[m] - pos[m]
                    d_error = (error - prev_err[m]) / max(dt, 1e-3)

                    u = Kp * error + Kd * d_error
                    duty = int(max(min(u, 600), -400))

                    duties[m] = duty
                    prev_err[m] = error

                if reached_target(pos, prev_pos):
                    hold_time += dt
                    if hold_time > 0.5:
                        print("✅ FULLY REACHED TARGET")
                        phase = "contact"
                        hold_time = 0
                else:
                    hold_time = 0

            # =========================
            # PHASE 2: CONTACT
            # =========================
            elif phase == "contact":
                contact_detected = False

                for m in range(1,13):
                    duties[m] = 0

                for m in [3,7,11]:
                    vel = abs(pos[m] - prev_pos[m])
                    c = abs(cur[m])

                    print(f"M{m} vel={vel} cur={c}")

                    if vel < VEL_CONTACT_THRESH and c > CUR_CONTACT_THRESH:
                        contact_detected = True

                # 🔥 KEEP TRYING TO CLOSE until pushback detected
                if not contact_detected:
                    for m in [3,7,11]:
                        duties[m] = 120   # keep closing

                else:
                    print("🤝 CONTACT DETECTED (pushback)")
                    phase = "force"

                    for m in [3,7,11]:
                        baseline_current[m] = cur[m]

            # =========================
            # PHASE 3: FORCE
            # =========================
            elif phase == "force":
                for m in range(1,13):
                    duties[m] = 0

                for m in [3,7,11]:
                    current = abs(cur[m])

                    error = TARGET_CURRENT - current

                    # 🔥 incremental update (THIS is the key)
                    duty = prev_duty[m] + 0.5 * error

                    # clamp
                    duty = int(max(min(duty, 500), 0))

                    duties[m] = duty
                    prev_duty[m] = duty

                    print(f"M{m} I={current} err={error} duty={duty}")

            # ---- DEBUG ----
            for m in range(1,13):
                print(f"M{m:02d} pos={pos[m]:5d} cur={cur[m]:5d}")

            print(f"PHASE: {phase}")
            print("----")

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