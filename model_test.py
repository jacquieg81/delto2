import os
import sys
import time
import random
import threading
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


def tansig(x):
    return np.tanh(x)


class TorquePredictorRT:
    """
    Real-time MLP predictor for joints 3&4 output from past joint angles.

    Feature layout (interleaved, newest->oldest by default):
      x = [q3(t-1), q4(t-1), q3(t-2), q4(t-2), ... , q3(t-d), q4(t-d)]  (2*d,)

    Toggle:
      oldest_first=True  -> uses oldest->newest instead
    """
    def __init__(self, W1, b1, W2, b2, delays, oldest_first=False):
        self.W1 = np.asarray(W1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32).reshape(-1)
        self.W2 = np.asarray(W2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32).reshape(-1)

        self.delays = list(np.asarray(delays).astype(int).tolist())
        self.d = int(max(self.delays))
        self.buf = deque(maxlen=self.d)
        self.oldest_first = bool(oldest_first)

        in_dim = int(self.W1.shape[1])
        if in_dim != 2 * self.d:
            raise ValueError(f"Expected W1 input dim {2*self.d}, got {in_dim}")

    def update(self, q3, q4):
        self.buf.appendleft(np.array([q3, q4], dtype=np.float32))
        if len(self.buf) < self.d:
            return None

        seq = list(self.buf)  # newest -> oldest
        if self.oldest_first:
            seq = list(reversed(seq))  # oldest -> newest

        x = np.concatenate(seq, axis=0).astype(np.float32)  # (2*d,)

        h = tansig(self.W1 @ x + self.b1)
        y = (self.W2 @ h + self.b2)
        return float(y[0]), float(y[1])


class Finger1TorquePlotter:
    def __init__(
        self,
        predictor: TorquePredictorRT,
        ip="169.254.186.72",
        port=10000,
        unit=1,
        sample_hz=100.0,
        plot_window_s=12.0,
        use_radians=False,
    ):
        self.predictor = predictor
        self.dt = 1.0 / float(sample_hz)
        self.use_radians = bool(use_radians)

        self.gripper = delto_TCP.Communication()
        if not self.gripper.connect(ip, port, unit):
            raise SystemExit("Failed to connect to gripper")

        self.joint_limits = [
            (-80, 80),    # M1
            (-100, 100),  # M2
            (-5, 140),    # M3
            (-75, 115),   # M4
        ]

        self.cmd = [0.0] * 12
        self.running = True

        # Lock to prevent plot/data alignment errors
        self.buf_lock = threading.Lock()

        self.window_s = float(plot_window_s)
        self.maxlen = int(self.window_s / self.dt)

        self.t_buf = deque(maxlen=self.maxlen)
        self.y3_hat_buf = deque(maxlen=self.maxlen)
        self.y4_hat_buf = deque(maxlen=self.maxlen)
        self.y3_meas_buf = deque(maxlen=self.maxlen)
        self.y4_meas_buf = deque(maxlen=self.maxlen)

        # NEW: store full-run samples for accuracy metrics
        self.all_y3_hat = []
        self.all_y4_hat = []
        self.all_y3_meas = []
        self.all_y4_meas = []

        self.start_time = time.time()
        self.data_thread = threading.Thread(target=self._data_loop, daemon=True)
        self.data_thread.start()

        plt.ion()
        self.fig, (self.ax3, self.ax4) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
        self.fig.suptitle("Finger1 J3/J4: Predicted vs Measured (measured=current proxy)")

        (self.l3_hat,) = self.ax3.plot([], [], label="pred", linewidth=2)
        (self.l3_mea,) = self.ax3.plot([], [], label="meas", linewidth=1)
        self.ax3.set_ylabel("Joint3")
        self.ax3.grid(True)
        self.ax3.legend(loc="upper right")

        (self.l4_hat,) = self.ax4.plot([], [], label="pred", linewidth=2)
        (self.l4_mea,) = self.ax4.plot([], [], label="meas", linewidth=1)
        self.ax4.set_ylabel("Joint4")
        self.ax4.set_xlabel("Time (s)")
        self.ax4.grid(True)
        self.ax4.legend(loc="upper right")

    def _clamp(self, x, lo, hi):
        return min(max(float(x), lo), hi)

    def set_finger1(self, m1, m2, m3, m4):
        m1 = self._clamp(m1, *self.joint_limits[0])
        m2 = self._clamp(m2, *self.joint_limits[1])
        m3 = self._clamp(m3, *self.joint_limits[2])
        m4 = self._clamp(m4, *self.joint_limits[3])
        self.cmd[0:4] = [m1, m2, m3, m4]
        self.gripper.set_position(self.cmd)

    def sample_random_m3_m4(self):
        lo3, hi3 = self.joint_limits[2]
        lo4, hi4 = self.joint_limits[3]
        return 0.0, 0.0, random.uniform(lo3, hi3), random.uniform(lo4, hi4)

    def _read_measured_current(self):
        curr = self.gripper.get_electric_current()
        if not curr:
            return None
        return float(curr[2]), float(curr[3])

    def _data_loop(self):
        while self.running:
            loop_t0 = time.time()
            try:
                pos = self.gripper.get_position()
                meas = self._read_measured_current()
                if (not pos) or (meas is None):
                    time.sleep(self.dt)
                    continue

                q3 = float(pos[2])
                q4 = float(pos[3])
                if self.use_radians:
                    q3 *= (np.pi / 180.0)
                    q4 *= (np.pi / 180.0)

                pred = self.predictor.update(q3, q4)
                if pred is not None:
                    y3_hat, y4_hat = pred
                    y3_meas, y4_meas = meas
                    t = time.time() - self.start_time

                    with self.buf_lock:
                        self.t_buf.append(t)
                        self.y3_hat_buf.append(y3_hat)
                        self.y4_hat_buf.append(y4_hat)
                        self.y3_meas_buf.append(y3_meas)
                        self.y4_meas_buf.append(y4_meas)

                        # accumulate for metrics
                        self.all_y3_hat.append(y3_hat)
                        self.all_y4_hat.append(y4_hat)
                        self.all_y3_meas.append(y3_meas)
                        self.all_y4_meas.append(y4_meas)

            except Exception as e:
                print(f"Data loop error: {e}")
                time.sleep(0.1)

            elapsed = time.time() - loop_t0
            time.sleep(max(0.0, self.dt - elapsed))

    def _update_plot(self):
        with self.buf_lock:
            n = len(self.t_buf)
            if n < 2:
                return
            n = min(n, len(self.y3_hat_buf), len(self.y4_hat_buf), len(self.y3_meas_buf), len(self.y4_meas_buf))

            t = np.asarray(list(self.t_buf)[-n:], dtype=float)
            y3_hat = np.asarray(list(self.y3_hat_buf)[-n:], dtype=float)
            y4_hat = np.asarray(list(self.y4_hat_buf)[-n:], dtype=float)
            y3_meas = np.asarray(list(self.y3_meas_buf)[-n:], dtype=float)
            y4_meas = np.asarray(list(self.y4_meas_buf)[-n:], dtype=float)

        self.l3_hat.set_data(t, y3_hat)
        self.l3_mea.set_data(t, y3_meas)
        self.l4_hat.set_data(t, y4_hat)
        self.l4_mea.set_data(t, y4_meas)

        tmax = float(t[-1])
        tmin = max(0.0, tmax - self.window_s)
        self.ax4.set_xlim(tmin, tmax)

        self.ax3.relim()
        self.ax3.autoscale_view(scalex=False, scaley=True)
        self.ax4.relim()
        self.ax4.autoscale_view(scalex=False, scaley=True)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    @staticmethod
    def _metrics(y_hat, y):
        """
        Returns dict with:
          rmse, mae, r2, corr
        """
        y_hat = np.asarray(y_hat, dtype=float)
        y = np.asarray(y, dtype=float)
        if y_hat.size < 2:
            return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "corr": np.nan, "n": int(y_hat.size)}

        err = y_hat - y
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))

        # R^2 (coefficient of determination)
        y_mean = float(np.mean(y))
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y_mean) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan

        # Pearson correlation
        y_std = float(np.std(y))
        yhat_std = float(np.std(y_hat))
        if y_std < 1e-12 or yhat_std < 1e-12:
            corr = np.nan
        else:
            corr = float(np.corrcoef(y_hat, y)[0, 1])

        return {"rmse": rmse, "mae": mae, "r2": r2, "corr": corr, "n": int(y_hat.size)}

    def print_accuracy_report(self, label="FULL RUN"):
        with self.buf_lock:
            y3_hat = np.array(self.all_y3_hat, dtype=float)
            y4_hat = np.array(self.all_y4_hat, dtype=float)
            y3_mea = np.array(self.all_y3_meas, dtype=float)
            y4_mea = np.array(self.all_y4_meas, dtype=float)

        m3 = self._metrics(y3_hat, y3_mea)
        m4 = self._metrics(y4_hat, y4_mea)

        print("\n" + "=" * 70)
        print(f"ACCURACY REPORT ({label})")
        print("Measured = motor current (proxy), Predicted = model output")
        print("-" * 70)
        print(f"Joint3: n={m3['n']}  RMSE={m3['rmse']:.6g}  MAE={m3['mae']:.6g}  R2={m3['r2']:.6g}  Corr={m3['corr']:.6g}")
        print(f"Joint4: n={m4['n']}  RMSE={m4['rmse']:.6g}  MAE={m4['mae']:.6g}  R2={m4['r2']:.6g}  Corr={m4['corr']:.6g}")
        print("=" * 70 + "\n")

    def run_random_sequence(self, n_configs=5, pause_s=2.0, seed=None):
        if seed is not None:
            random.seed(seed)

        print("Commanding neutral (0,0,0,0) and waiting 2s...")
        self.set_finger1(0, 0, 0, 0)
        t0 = time.time()
        while time.time() - t0 < 2.0:
            self._update_plot()
            time.sleep(0.02)

        print(f"\nStarting random sequence: {n_configs} configurations, pause {pause_s}s\n")
        for i in range(1, n_configs + 1):
            m1, m2, m3, m4 = self.sample_random_m3_m4()
            print(f"[{i}/{n_configs}] Commanding target: M3={m3:6.1f}° M4={m4:6.1f}° (M1=M2=0)")
            self.set_finger1(m1, m2, m3, m4)

            t_pause = time.time()
            while time.time() - t_pause < pause_s:
                self._update_plot()
                time.sleep(0.02)

        print("\nCommanding neutral and waiting 2s...")
        self.set_finger1(0, 0, 0, 0)
        t1 = time.time()
        while time.time() - t1 < 2.0:
            self._update_plot()
            time.sleep(0.02)

        # NEW: print report at end of run
        self.print_accuracy_report(label=f"{n_configs} configs, pause={pause_s}s")

        print("\nDone. Close the plot window or Ctrl+C to exit.")
        while self.running and plt.fignum_exists(self.fig.number):
            self._update_plot()
            time.sleep(0.05)

    def cleanup(self):
        self.running = False
        time.sleep(0.1)
        try:
            self.cmd = [0.0] * 12
            self.gripper.set_position(self.cmd)
        except Exception:
            pass
        try:
            self.gripper.disconnect()
        except Exception:
            pass


def load_predictor_from_matlab_npz(npz_path: str, oldest_first=False) -> TorquePredictorRT:
    data = np.load(npz_path, allow_pickle=True)

    W1 = np.asarray(data["arr_0"], dtype=np.float32)              # (30, 30)
    b1 = np.asarray(data["arr_1"], dtype=np.float32).reshape(-1)  # (30,)
    W2 = np.asarray(data["arr_2"], dtype=np.float32)              # (2, 30)
    b2 = np.asarray(data["arr_3"], dtype=np.float32).reshape(-1)  # (2,)
    delays = np.asarray(data["arr_6"]).astype(int).tolist()       # (15,)

    return TorquePredictorRT(W1=W1, b1=b1, W2=W2, b2=b2, delays=delays, oldest_first=oldest_first)


def main():
    # ---- USER SETTINGS ----
    npz_path = "torque_model_export_34.npz"
    n_configs = 5
    pause_s = 2.0
    sample_hz = 100.0

    oldest_first = False
    use_radians = False
    # -----------------------

    predictor = load_predictor_from_matlab_npz(npz_path, oldest_first=oldest_first)
    plotter = Finger1TorquePlotter(predictor=predictor, sample_hz=sample_hz, use_radians=use_radians)

    try:
        input("Press Enter to start sequence with live plot (Ctrl+C to abort)...")
        plotter.run_random_sequence(n_configs=n_configs, pause_s=pause_s, seed=None)
    except KeyboardInterrupt:
        print("\nAborted by user")
    finally:
        plotter.cleanup()


if __name__ == "__main__":
    main()