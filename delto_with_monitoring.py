#!/usr/bin/env python3
"""
DELTO 3F Modbus-only controller + reactive torque monitor.

Commands (interactive):
  c     -> close smoothly to custom close pose
  o     -> open smoothly to zeros
  q     -> TORQUE-WATCH mode (monitors M4 currents via Modbus; triggers open on spike)
  x     -> exit TORQUE-WATCH mode
  quit  -> quit program

Notes:
- Reads motor currents directly from Modbus input registers (MOTOR1_ELECTRIC_CURRENT .. +11).
- Uses Kt (Nm/A) to convert current->torque proxy: tau = Kt * I.
- "Combined torque change across the 4th joint in each finger" is computed as:
      delta = |Δtau_F1M4| + |Δtau_F2M4| + |Δtau_F3M4|
  across a sliding time window.
- Modbus TCP rarely supports true 5ms windows in practice; use 20–50ms if needed.
"""

import os
import sys
import time
import math
import argparse
import threading
from collections import deque
from typing import List, Optional, Deque, Tuple

# delto_utility modbus client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from delto_utility import delto_modbus_TCP as delto_TCP


# ----------------- helpers -----------------

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x

def build_open_deg() -> List[float]:
    return [0.0] * 12

def build_close_deg() -> List[float]:
    tgt = [0.0] * 12
    tgt[4] = -60.0
    tgt[8] = 60.0
    for finger in range(3):
        base = finger * 4
        tgt[base + 2] = 70.0
        tgt[base + 3] = 100.0
    return tgt


class GatedSender:
    """
    Prevent spamming firmware:
      - rate limit actual writes
      - deadband small changes
    """
    def __init__(self, send_hz: float = 25.0, deadband_deg: float = 0.25):
        self.min_period = 1.0 / max(send_hz, 1e-6)
        self.deadband_deg = max(0.0, deadband_deg)
        self._last_sent: Optional[List[float]] = None
        self._last_send_t: float = 0.0

    @staticmethod
    def _max_abs_diff(a: List[float], b: List[float]) -> float:
        return max(abs(x - y) for x, y in zip(a, b))

    def should_send(self, target_deg: List[float]) -> bool:
        now = time.monotonic()
        if (now - self._last_send_t) < self.min_period:
            return False
        if self._last_sent is None:
            return True
        return self._max_abs_diff(target_deg, self._last_sent) >= self.deadband_deg

    def note_sent(self, target_deg: List[float]) -> None:
        self._last_sent = target_deg[:]
        self._last_send_t = time.monotonic()


class DeltoModbusReactive:
    def __init__(
        self,
        ip: str,
        port: int,
        slave_id: int,
        motion_step: Optional[int],
        # motion
        hz: float,
        duration_s: float,
        max_speed_deg_s: Optional[float],
        # gating
        gate_hz: float,
        deadband_deg: float,
        # reactive
        kt_nm_per_a: float,
        window_ms: float,
        delta_tau_threshold_nm: float,
        poll_hz: float,
        debug_currents: bool,
    ):
        self.ip = ip
        self.port = port
        self.slave_id = slave_id

        self.hz = hz
        self.duration_s = duration_s
        self.max_speed_deg_s = max_speed_deg_s

        self.gate = GatedSender(send_hz=gate_hz, deadband_deg=deadband_deg)

        self.kt = kt_nm_per_a
        self.window_s = max(0.001, window_ms / 1000.0)
        self.delta_tau_threshold = delta_tau_threshold_nm
        self.poll_hz = max(1.0, poll_hz)
        self.debug_currents = debug_currents

        self._running = True
        self._watching = False

        self._cmd_queue = deque()
        self._cmd_lock = threading.Lock()

        # for reactive watch window
        self._tau_hist: Deque[Tuple[float, float, float, float]] = deque()  # (t, tau1, tau2, tau3)

        # connect
        self.client = delto_TCP.Communication()
        ok = self.client.connect(self.ip, self.port, self.slave_id)
        if not ok:
            raise RuntimeError(f"Failed to connect Modbus to {self.ip}:{self.port} slave={self.slave_id}")

        if motion_step is not None:
            try:
                self.client.set_step(int(motion_step))
                print(f"[modbus] Set MOTION_STEP={int(motion_step)}")
            except Exception as e:
                print(f"[modbus] WARNING: set_step failed: {e}")

        # start input thread
        self._start_command_thread()

        # start watcher thread
        self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._watch_thread.start()

        print("Connected. Commands: c/o/q/x/quit")

    # ----------------- IO / threads -----------------

    def _start_command_thread(self):
        def loop():
            while self._running:
                try:
                    cmd = input().strip().lower()
                except (EOFError, KeyboardInterrupt):
                    cmd = "quit"
                with self._cmd_lock:
                    self._cmd_queue.append(cmd)
                if cmd in ("quit", "exit"):
                    break
        th = threading.Thread(target=loop, daemon=True)
        th.start()

    def pop_command(self) -> Optional[str]:
        with self._cmd_lock:
            if self._cmd_queue:
                return self._cmd_queue.popleft()
        return None

    def stop(self):
        self._running = False
        self._watching = False

    # ----------------- Modbus read/write -----------------

    def read_positions_deg(self) -> Optional[List[float]]:
        try:
            pos = self.client.get_position()
            if pos and len(pos) >= 12:
                return [float(x) for x in pos[:12]]
        except Exception:
            pass
        return None

    def _send_positions_deg_raw(self, deg12: List[float]) -> bool:
        try:
            self.client.set_position([float(x) for x in deg12])
            return True
        except Exception as e:
            print(f"[modbus] set_position failed: {e}")
            return False

    def send_positions_deg_gated(self, deg12: List[float]) -> bool:
        if not self.gate.should_send(deg12):
            return False
        ok = self._send_positions_deg_raw(deg12)
        if ok:
            self.gate.note_sent(deg12)
        return ok

    def read_currents_a(self) -> Optional[List[float]]:
        """Read all 12 motor currents from Modbus input registers."""
        try:
            currents = self.client.get_electric_current()
            if currents and len(currents) >= 12:
                return [float(x) for x in currents[:12]]
        except Exception as e:
            print(f"[modbus] get_electric_current failed: {e}")
        return None

    # ----------------- Motion (no snap finalize) -----------------

    def move_smooth_timebased(self, start_deg: List[float], end_deg: List[float], duration_s: float):
        if len(start_deg) != 12 or len(end_deg) != 12:
            print("start/end must be length 12")
            return

        t0 = time.monotonic()
        t_end = t0 + max(0.0, duration_s)

        cmd_deg = start_deg[:]
        self._send_positions_deg_raw(cmd_deg)
        self.gate.note_sent(cmd_deg)

        period = 1.0 / max(1.0, self.hz)
        next_tick = t0
        prev_tick = t0

        while self._running:
            now = time.monotonic()
            if now >= t_end:
                break

            alpha = (now - t0) / duration_s if duration_s > 1e-6 else 1.0
            alpha = clamp(alpha, 0.0, 1.0)
            target_deg = [lerp(start_deg[i], end_deg[i], alpha) for i in range(12)]

            if self.max_speed_deg_s is not None and self.max_speed_deg_s > 0:
                dt = max(1e-6, now - prev_tick)
                max_step = self.max_speed_deg_s * dt
                for i in range(12):
                    d = target_deg[i] - cmd_deg[i]
                    if d > max_step:
                        cmd_deg[i] += max_step
                    elif d < -max_step:
                        cmd_deg[i] -= max_step
                    else:
                        cmd_deg[i] = target_deg[i]
            else:
                cmd_deg = target_deg

            self.send_positions_deg_gated(cmd_deg)
            prev_tick = now

            next_tick += period
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                time.sleep(0.0)

        # finalize: approach end_deg in small capped steps (never snap)
        finalize_hz = max(10.0, self.hz)
        max_step_per_send = 3.0  # deg per send per joint
        deadline = time.monotonic() + 1.0

        def step_toward(curr, tgt, max_step):
            out = curr[:]
            for i in range(12):
                d = tgt[i] - curr[i]
                if d > max_step:
                    out[i] = curr[i] + max_step
                elif d < -max_step:
                    out[i] = curr[i] - max_step
                else:
                    out[i] = tgt[i]
            return out

        while self._running and time.monotonic() < deadline:
            cmd_deg = step_toward(cmd_deg, end_deg, max_step_per_send)
            self.send_positions_deg_gated(cmd_deg)
            if max(abs(cmd_deg[i] - end_deg[i]) for i in range(12)) < 0.05:
                break
            time.sleep(1.0 / finalize_hz)

    def cmd_open(self):
        curr = self.read_positions_deg()
        if curr is None:
            curr = build_close_deg()
        self.move_smooth_timebased(curr, build_open_deg(), self.duration_s)

    def cmd_open_default(self):
        """One-shot command to zero pose; firmware runs its own default trajectory."""
        open_deg = build_open_deg()
        self._send_positions_deg_raw(open_deg)   # no gating, just send
        self.gate.note_sent(open_deg)


    def cmd_close(self):
        self.move_smooth_timebased(build_open_deg(), build_close_deg(), self.duration_s)

    def cmd_close_default(self):
        close_deg = build_close_deg()
        self._send_positions_deg_raw(close_deg)   # no gating, just send
        self.gate.note_sent(close_deg)

    # ----------------- Reactive torque watch -----------------

    def set_watch(self, on: bool):
        self._watching = bool(on)
        self._tau_hist.clear()
        if self._watching:
            print(f"[watch] ON  window={self.window_s*1000:.1f}ms  thr={self.delta_tau_threshold:.4f}Nm  poll={self.poll_hz:.1f}Hz")
        else:
            print("[watch] OFF")

    def _watch_loop(self):
        period = 1.0 / self.poll_hz
        while self._running:
            if not self._watching:
                time.sleep(0.02)
                continue

            t = time.monotonic()
            currents = self.read_currents_a()
            if currents is None:
                time.sleep(period)
                continue

            # M4 indices: F1M4=3, F2M4=7, F3M4=11
            i1, i2, i3 = currents[3], currents[7], currents[11]
            tau1, tau2, tau3 = self.kt * i1, self.kt * i2, self.kt * i3

            if self.debug_currents:
                print(f"[I_M4] {i1:+.3f}A {i2:+.3f}A {i3:+.3f}A   [tau] {tau1:+.3f} {tau2:+.3f} {tau3:+.3f}")

            self._tau_hist.append((t, tau1, tau2, tau3))

            # drop old samples outside window
            cutoff = t - self.window_s
            while self._tau_hist and self._tau_hist[0][0] < cutoff:
                self._tau_hist.popleft()

            # compute delta across window: compare newest vs oldest in window
            if len(self._tau_hist) >= 2:
                t0, a1, a2, a3 = self._tau_hist[0]
                _, b1, b2, b3 = self._tau_hist[-1]
                delta = abs(b1 - a1) + abs(b2 - a2) + abs(b3 - a3)

                if delta >= self.delta_tau_threshold:
                    print(f"[watch] TRIGGER delta_tau={delta:.4f}Nm >= {self.delta_tau_threshold:.4f}Nm  -> OPEN")
                    # immediately open, and turn off watching so it doesn't re-trigger
                    self._watching = False
                    # open NOW (blocking)
                    time.sleep(0.01)
                    self.cmd_open_default()
                    # clear history after action
                    self._tau_hist.clear()

            time.sleep(period)

    # ----------------- run loop -----------------

    def run(self):
        try:
            while self._running:
                cmd = self.pop_command()
                if cmd is None:
                    time.sleep(0.02)
                    continue

                if cmd in ("quit", "exit"):
                    print("Quitting...")
                    self.stop()
                    break

                if cmd == "c":
                    self.cmd_close_default()
                elif cmd == "o":
                    self.cmd_open()
                elif cmd == "q":
                    # torque-watch mode (as you requested)
                    self.set_watch(True)
                elif cmd == "x":
                    self.set_watch(False)
                else:
                    print("Unknown command. Use: c / o / q / x / quit")

        finally:
            self.stop()
            try:
                self.client.disconnect()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", type=str, default="169.254.186.72")
    ap.add_argument("--port", type=int, default=10000)
    ap.add_argument("--slave-id", type=int, default=1)

    # motion
    ap.add_argument("--hz", type=float, default=25.0)
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--max-speed-deg-s", type=float, default=180.0, help="<=0 disables")

    # gating
    ap.add_argument("--gate-hz", type=float, default=30.0)
    ap.add_argument("--deadband-deg", type=float, default=0.25)

    # optional device profile
    ap.add_argument("--motion-step", type=int, default=1000, help="<=0 skips")

    # reactive watch (M4 torque)
    ap.add_argument("--kt", type=float, default=0.98, help="Nm/A current->torque proxy")
    ap.add_argument("--window-ms", type=float, default=20.0, help="try 20-50ms for Modbus")
    ap.add_argument("--tau-delta-threshold", type=float, default=0.08, help="Nm; try 0.03-0.10")
    ap.add_argument("--poll-hz", type=float, default=80.0, help="Modbus read rate target; realistic 30-120")
    ap.add_argument("--debug-currents", action="store_true")

    args = ap.parse_args()

    motion_step = int(args.motion_step) if args.motion_step and args.motion_step > 0 else None
    max_speed = args.max_speed_deg_s if args.max_speed_deg_s and args.max_speed_deg_s > 0 else None

    ctrl = DeltoModbusReactive(
        ip=args.ip,
        port=args.port,
        slave_id=args.slave_id,
        motion_step=motion_step,
        hz=float(args.hz),
        duration_s=float(args.duration),
        max_speed_deg_s=max_speed,
        gate_hz=float(args.gate_hz),
        deadband_deg=float(args.deadband_deg),
        kt_nm_per_a=float(args.kt),
        window_ms=float(args.window_ms),
        delta_tau_threshold_nm=float(args.tau_delta_threshold),
        poll_hz=float(args.poll_hz),
        debug_currents=bool(args.debug_currents),
    )
    ctrl.run()


if __name__ == "__main__":
    main()
