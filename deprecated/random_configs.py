import sys
import os
import time
import threading
import csv
import random
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


class Finger1Random20CollectorSimple:
    """
    Finger 1 random configuration data logger (simple, no speed shaping)

    Behavior:
    - Choose 20 random valid configurations within joint limits
    - Command each target once (no interpolation, no velocity limiting)
    - Wait 2 seconds at each target (lets the gripper move "on its own")
    - Log at 100 Hz to CSV (same format as your other scripts)
    """

    def __init__(self):
        print("=" * 70)
        print("FINGER 1 RANDOM-20 CONFIG DATA COLLECTION (SIMPLE)")
        print("=" * 70)
        print("\nConnecting to gripper...")
        self.gripper = delto_TCP.Communication()
        if not self.gripper.connect("169.254.186.72", 10000, 1):
            print("Failed to connect!")
            raise SystemExit(1)

        # Joint limits for Finger 1 (Motor1-4, indices 0-3)
        self.joint_limits = [
            (-80, 80),    # Motor1
            (-100, 100),  # Motor2
            (-5, 140),    # Motor3
            (-75, 115),   # Motor4
        ]

        self.current_duty = [0.0] * 12
        self.running = True
        self.log_data_flag = True

        # CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_filename = f"/home/mithril/Devel/Gripper/finger1_random100_0.25_{timestamp}.csv"
        self.csv_file = open(self.csv_filename, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow(
            [
                "timestamp",
                "motor1_pos",
                "motor2_pos",
                "motor3_pos",
                "motor4_pos",
                "motor1_curr",
                "motor2_curr",
                "motor3_curr",
                "motor4_curr",
                "target_motor1",
                "target_motor2",
                "target_motor3",
                "target_motor4",
            ]
        )

        self.log_thread = threading.Thread(target=self.log_data, daemon=True)
        self.log_thread.start()

        print("✓ Gripper connected!")
        print(f"✓ Logging to: {self.csv_filename}")
        print("✓ Sampling rate: 100Hz")
        print("✓ 20 random configurations; 2s pause at each")
        print("=" * 70)
        print()

    def clamp_to_limits(self, pos4):
        out = []
        for x, (lo, hi) in zip(pos4, self.joint_limits):
            x = float(x)
            if x < lo:
                x = lo
            elif x > hi:
                x = hi
            out.append(x)
        return out

    def sample_random_configuration(self):
        """
        Only randomize Motor3 and Motor4.
        Motor1 and Motor2 are held at 0.
        """
        m1 = 0.0
        m2 = 0.0
        lo3, hi3 = self.joint_limits[2]
        lo4, hi4 = self.joint_limits[3]
        m3 = random.uniform(lo3, hi3)
        m4 = random.uniform(lo4, hi4)
        return [m1, m2, m3, m4]

    def set_finger1_position(self, motor1, motor2, motor3, motor4):
        cmd4 = self.clamp_to_limits([motor1, motor2, motor3, motor4])
        self.current_duty[0:4] = cmd4
        self.gripper.set_position(self.current_duty)

    def log_data(self):
        start_time = time.time()
        sample_count = 0
        flush_every = 100  # flush about once/sec

        while self.running:
            try:
                if self.log_data_flag:
                    pos = self.gripper.get_position()
                    curr = self.gripper.get_electric_current()

                    if pos and curr:
                        finger1_pos = pos[0:4]
                        finger1_curr = curr[0:4]
                        finger1_target = self.current_duty[0:4]

                        timestamp = time.time() - start_time
                        row = (
                            [f"{timestamp:.4f}"]
                            + [f"{x:.4f}" for x in finger1_pos]
                            + [f"{x:.4f}" for x in finger1_curr]
                            + [f"{x:.1f}" for x in finger1_target]
                        )
                        self.csv_writer.writerow(row)
                        sample_count += 1
                        if sample_count % flush_every == 0:
                            self.csv_file.flush()

                time.sleep(0.01)  # 100 Hz
            except Exception as e:
                print(f"Log error: {e}")
                time.sleep(0.1)

        try:
            self.csv_file.flush()
        except Exception:
            pass
        print(f"\n✓ Total samples logged: {sample_count}")

    def run(self, n_configs=20, pause_s=2.0, seed=None):
        if seed is not None:
            random.seed(seed)

        print("Commanding neutral (0,0,0,0) and waiting 2s...")
        self.set_finger1_position(0, 0, 0, 0)
        time.sleep(2.0)

        print(f"\nStarting random sequence: {n_configs} configurations\n")
        for i in range(1, n_configs + 1):
            tgt = self.sample_random_configuration()
            m1, m2, m3, m4 = tgt

            print(f"[{i}/{n_configs}] Commanding target: "
                  f"M1={m1:6.1f}° M2={m2:6.1f}° M3={m3:6.1f}° M4={m4:6.1f}°")

            # Single command; gripper moves with its own internal profile
            self.set_finger1_position(m1, m2, m3, m4)

            # Pause at target for data collection
            time.sleep(pause_s)

        print("\nCommanding neutral and waiting 2s...")
        self.set_finger1_position(0, 0, 0, 0)
        time.sleep(2.0)

        print("\n" + "=" * 70)
        print("✓ Random-20 collection complete!")
        print(f"✓ Data saved to: {self.csv_filename}")
        print("=" * 70)

    def cleanup(self):
        print("\nCleaning up...")
        self.running = False
        time.sleep(0.1)

        try:
            self.current_duty = [0.0] * 12
            self.gripper.set_position(self.current_duty)
        except Exception:
            pass

        time.sleep(1)

        try:
            self.csv_file.close()
        except Exception:
            pass

        try:
            self.gripper.disconnect()
        except Exception:
            pass

        print("✓ Cleanup complete")


def main():
    collector = Finger1Random20CollectorSimple()
    try:
        input("Press Enter to start random-20 collection (Ctrl+C to abort)...")
        collector.run(n_configs=100, pause_s=0.25, seed=None)
    except KeyboardInterrupt:
        print("\n\nAborted by user")
    finally:
        collector.cleanup()


if __name__ == "__main__":
    main()