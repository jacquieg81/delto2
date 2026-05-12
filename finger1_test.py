import sys
import os
import time
import threading
import csv
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


class Finger1TestSequence:
    """
    Finger 1 TEST Sequence - Short version for model testing

    Changes vs original to reduce momentum/stop/shake:
    - Smooth minimum-jerk interpolation
    - Higher, fixed command update rate (rate_hz)
    - Per-joint velocity limiting (max_deg_per_s) to prevent slamming
    - More stable timing using time.perf_counter scheduling
    - Logging flush reduced (no flush every sample)
    - Optional hold that keeps sending commands at rate_hz (instead of sleep)
    """

    def __init__(self):
        print("=" * 70)
        print("FINGER 1 TEST SEQUENCE (SHORT) - SMOOTHER MOTION")
        print("=" * 70)
        print("\nConnecting to gripper...")
        self.gripper = delto_TCP.Communication()
        if not self.gripper.connect("169.254.186.72", 10000, 1):
            print("Failed to connect!")
            exit()

        # Joint limits for Finger 1
        self.joint_limits = [
            (-80, 80),    # Motor1
            (-100, 100),  # Motor2
            (-5, 140),    # Motor3
            (-75, 115),   # Motor4
        ]

        self.current_duty = [0.0] * 12
        self.running = True
        self.log_data_flag = True

        # Motion tuning knobs (start conservative; increase max_deg_per_s if too slow)
        self.cmd_rate_hz = 200          # command update rate to gripper
        self.max_deg_per_s = 25.0       # software velocity cap (deg/s) to reduce shake
        self.default_steps = None       # not used; rate-based

        # Create CSV file with timestamp - NOTE: "test" in filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_filename = f"/home/mithril/Devel/Gripper/finger1_test_{timestamp}.csv"
        self.csv_file = open(self.csv_filename, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)

        # Write header - IDENTICAL to training data format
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

        # Start logging thread
        self.log_thread = threading.Thread(target=self.log_data, daemon=True)
        self.log_thread.start()

        print("✓ Gripper connected!")
        print(f"✓ Test data logging to: {self.csv_filename}")
        print("✓ Sampling rate: 100Hz")
        print("✓ Motion smoothing: min-jerk + velocity limit + fixed command rate")
        print(f"✓ Command rate: {self.cmd_rate_hz} Hz")
        print(f"✓ Max joint speed cap: {self.max_deg_per_s} deg/s")
        print("=" * 70)
        print()

    def log_data(self):
        """Logging thread - runs continuously at 100Hz"""
        start_time = time.time()
        sample_count = 0
        flush_every = 100  # flush ~1 Hz at 100 Hz logging

        while self.running:
            try:
                if self.log_data_flag:
                    pos = self.gripper.get_position()
                    curr = self.gripper.get_electric_current()

                    if pos and curr:
                        # Extract only Finger 1 data (first 4 joints)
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

                time.sleep(0.01)  # 100Hz sampling
            except Exception as e:
                print(f"Log error: {e}")
                time.sleep(0.1)

        # Final flush
        try:
            self.csv_file.flush()
        except Exception:
            pass

        print(f"\n✓ Total test samples logged: {sample_count}")

    def clamp_to_limits(self, pos4):
        """Clamp a 4-element list to finger joint limits."""
        out = []
        for x, (lo, hi) in zip(pos4, self.joint_limits):
            if x < lo:
                out.append(lo)
            elif x > hi:
                out.append(hi)
            else:
                out.append(x)
        return out

    def set_finger1_position(self, motor1, motor2, motor3, motor4):
        """Set Finger 1 joint positions"""
        cmd = self.clamp_to_limits([motor1, motor2, motor3, motor4])
        self.current_duty[0:4] = cmd
        self.gripper.set_position(self.current_duty)

    @staticmethod
    def min_jerk_scale(s):
        """Minimum jerk time-scaling (0..1 -> 0..1), zero vel/acc at endpoints."""
        return (10 * s ** 3) - (15 * s ** 4) + (6 * s ** 5)

    def smooth_move(
        self,
        target_pos,
        duration,
        rate_hz=None,
        max_deg_per_s=None,
        hold_after_s=0.0,
    ):
        """
        Move to target position smoothly with:
        - minimum-jerk desired trajectory
        - per-joint velocity limiting (deg/s) to prevent slamming & ringing
        - fixed-rate scheduling for consistent command intervals
        """
        if rate_hz is None:
            rate_hz = self.cmd_rate_hz
        if max_deg_per_s is None:
            max_deg_per_s = self.max_deg_per_s

        target_pos = self.clamp_to_limits(list(target_pos))
        start_pos = self.current_duty[0:4].copy()

        dt = 1.0 / float(rate_hz)
        steps = max(1, int(duration * rate_hz))

        # Per-update max change (deg/update) to cap velocity
        max_step = float(max_deg_per_s) * dt

        # What we actually command (rate-limited toward "desired")
        cmd = start_pos[:]

        t0 = time.perf_counter()

        for i in range(steps + 1):
            s = i / steps
            scale = self.min_jerk_scale(s)

            desired = [
                a + scale * (b - a)
                for a, b in zip(start_pos, target_pos)
            ]

            # Rate limit each joint
            for j in range(4):
                delta = desired[j] - cmd[j]
                if delta > max_step:
                    delta = max_step
                elif delta < -max_step:
                    delta = -max_step
                cmd[j] += delta

            self.set_finger1_position(*cmd)

            # Fixed-rate timing
            next_t = t0 + (i + 1) * dt
            sleep_time = next_t - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Optional hold, but keep sending at rate_hz (avoid "sleep stop")
        if hold_after_s and hold_after_s > 0:
            hold_steps = int(hold_after_s * rate_hz)
            for _ in range(hold_steps):
                self.set_finger1_position(*target_pos)
                time.sleep(dt)

    def run_test_sequence(self):
        """
        Execute SHORT test sequence - smoother motion version.

        Notes:
        - If you still see shake at endpoints: lower max_deg_per_s or increase durations.
        - If too slow: increase max_deg_per_s gradually.
        """
        print("Starting TEST sequence...\n")

        test_sequence = [
            # (motor1, motor2, motor3, motor4, duration, description)

            (0, 0, 0, 0, 2.0, "Neutral start"),

            # Mid-range
            (35, 45, 55, 40, 2.5, "Mid-range test 1"),
            (-25, -35, 85, -30, 2.5, "Mid-range test 2"),
            (60, -70, 25, 65, 3.0, "Asymmetric test 1"),

            # Previously "quick" transitions -> give them time to decelerate
            (-50, 60, 110, 50, 3.0, "Transition 1 (slower)"),
            (70, -50, 40, -60, 3.0, "Transition 2 (slower)"),

            # Partial sweep
            (15, 0, 30, 0, 2.0, "Partial sweep start"),
            (15, 0, 60, 0, 2.0, "Partial sweep mid"),
            (15, 0, 90, 0, 2.0, "Partial sweep end"),

            # Combined patterns
            (-65, -75, 65, 80, 3.0, "Combined test 1"),
            (45, 85, 105, -45, 3.0, "Combined test 2"),

            # Near limits (not at limits)
            (75, 90, 130, 105, 3.5, "Near max limits"),
            (-70, -90, 0, -65, 3.5, "Near min limits"),

            # Fast changes -> slow them down to reduce ringing
            (25, -25, 75, 25, 2.5, "Change 1 (smoother)"),
            (-15, 15, 45, -15, 2.5, "Change 2 (smoother)"),

            (0, 0, 0, 0, 2.5, "Return to neutral"),
        ]

        total_movements = len(test_sequence)

        for idx, (m1, m2, m3, m4, duration, description) in enumerate(test_sequence, 1):
            print(f"[{idx}/{total_movements}] {description}")
            print(
                f"  Target: M1={m1:6.1f}° M2={m2:6.1f}° M3={m3:6.1f}° M4={m4:6.1f}°"
            )

            # hold_after_s: keep small (or 0) to avoid repeated hard stops
            self.smooth_move(
                [m1, m2, m3, m4],
                duration=duration,
                rate_hz=self.cmd_rate_hz,
                max_deg_per_s=self.max_deg_per_s,
                hold_after_s=0.05,  # tiny settle; set 0.0 for fully continuous feel
            )

        print("\n" + "=" * 70)
        print("✓ TEST sequence complete!")
        print(f"✓ Test data saved to: {self.csv_filename}")
        print("=" * 70)

    def cleanup(self):
        """Cleanup on exit"""
        print("\nCleaning up...")
        self.running = False
        time.sleep(0.1)

        # Return to neutral
        self.current_duty = [0.0] * 12
        try:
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
    tester = Finger1TestSequence()
    try:
        input("Press Enter to start TEST sequence (Ctrl+C to abort)...")
        tester.run_test_sequence()
    except KeyboardInterrupt:
        print("\n\nAborted by user")
    finally:
        tester.cleanup()


if __name__ == "__main__":
    main()