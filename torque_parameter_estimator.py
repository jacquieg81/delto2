#!/usr/bin/env python3
"""
DELTO 3F Torque Debugger (Measured Torque Model)
------------------------------------------------
Uses your learned hysteresis model from f1m3_sweep_model.npz to predict *measured* torque
as a function of measured position (pos_deg), with separate polynomials for up vs down.

Prints, for one selected joint:
  - tau_meas : measured motor torque from current  (tau_meas = Kt * I)
  - tau_pred : predicted *measured* torque from learned model (poly(pos_deg), up/down)
  - residual : tau_meas - tau_pred
  - dir      : which model was used (up/down)

Keyboard inputs (press Enter):
  <number>          -> set F1M3 target angle (deg)
  z / zero          -> set F1M4 target to 0 deg
  help              -> print help

Notes:
- This script is focused ONLY on explaining measured torque history-dependence.
- It does NOT use Pinocchio RNEA, and does NOT add friction separately.
  (Because your fitted model already captures the actuator/controller + stiction + limit effects.)
- Direction selection:
    * If |vel| > vel_dir_deadband => use sign(vel)
    * Else keep last direction
  You can also optionally use command direction (target - pos) as a fallback.
"""

import sys, os, argparse, time, threading, queue
import numpy as np

# Add path for Modbus utility
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from delto_utility import delto_modbus_TCP as delto_TCP
except ImportError:
    print("ERROR: delto_modbus_TCP not available")
    sys.exit(1)


JOINT_NAMES = [
    "F1M1", "F1M2", "F1M3", "F1M4",
    "F2M1", "F2M2", "F2M3", "F2M4",
    "F3M1", "F3M2", "F3M3", "F3M4",
]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def deg2rad(deg: float) -> float:
    return float(deg) * np.pi / 180.0


def rad2deg(rad: float) -> float:
    return float(rad) * 180.0 / np.pi


def try_send_position_command(modbus_client, target_deg_list):
    candidates = [
        "set_position",
        "set_positions",
        "set_target_position",
        "set_target_positions",
        "write_position",
        "write_positions",
        "command_position",
        "command_positions",
        "move_position",
        "move_positions",
    ]
    for name in candidates:
        fn = getattr(modbus_client, name, None)
        if callable(fn):
            try:
                fn(list(target_deg_list))
                return True
            except TypeError:
                continue
            except Exception as e:
                print(f"[cmd] call {name} failed: {e}")
                return False
    print("[cmd] ERROR: couldn't find a callable method to command positions on modbus_client.")
    print(f"[cmd] Tried: {candidates}")
    return False


def stdin_reader(cmd_q: "queue.Queue"):
    """
    Accepted inputs:
      - float number  -> F1M3 angle in degrees
      - 'z'/'zero'    -> zero F1M4
      - 'help'        -> print help
    """
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                time.sleep(0.05)
                continue
            line = line.strip().lower()
            if not line:
                continue

            if line in ("z", "zero"):
                cmd_q.put(("zero_f1m4", None))
                continue
            if line in ("help", "h", "?"):
                cmd_q.put(("help", None))
                continue

            try:
                angle_deg = float(line)
                cmd_q.put(("f1m3_angle", angle_deg))
            except ValueError:
                print(f"[cmd] ignored input: {line!r}")

        except Exception as e:
            print(f"[cmd] stdin reader error: {e}")
            time.sleep(0.2)


def load_measured_torque_model(npz_path: str):
    m = np.load(npz_path)
    coeff_up = m["coeff_up"]
    coeff_dn = m["coeff_dn"]
    poly_deg = int(m.get("poly_deg", len(coeff_up) - 1))
    return coeff_up, coeff_dn, poly_deg


def predict_tau(coeff_up, coeff_dn, pos_deg: float, direction: str) -> float:
    c = coeff_up if direction == "up" else coeff_dn
    return float(np.polyval(c, float(pos_deg)))


def choose_direction(
    vel_deg_s: float,
    last_dir: str,
    vel_dir_deadband: float,
    pos_deg: float,
    target_deg: float,
    cmd_fallback_deadband_deg: float,
) -> str:
    """
    Pick 'up' or 'down' model.
    Priority:
      1) velocity sign if |vel| > vel_dir_deadband
      2) command direction (target - pos) if |err| > cmd_fallback_deadband_deg
      3) keep last_dir
    """
    v = float(vel_deg_s)
    if abs(v) > float(vel_dir_deadband):
        return "up" if v > 0 else "down"

    e = float(target_deg - pos_deg)
    if abs(e) > float(cmd_fallback_deadband_deg):
        return "up" if e > 0 else "down"

    return last_dir


def main():
    p = argparse.ArgumentParser()

    # device/model
    p.add_argument("--joint", type=int, default=2, help="0..11 (index in JOINT_NAMES) [default: 2=F1M3]")
    p.add_argument("--ip", type=str, default="169.254.186.72")
    p.add_argument("--port", type=int, default=10000)  # use what works for your setup
    p.add_argument("--slave-id", type=int, default=1)

    # measurement conversion
    p.add_argument("--torque-constant", type=float, default=0.98, help="Nm/A (only correct if current units are A)")
    p.add_argument("--current-scale", type=float, default=1.0, help="Multiply reported current by this (if units are off)")
    p.add_argument("--current-bias", type=float, default=0.0, help="Subtract this bias from current (A)")

    # learned model
    p.add_argument("--model-npz", type=str, default="f1m3_sweep_model.npz", help="NPZ with coeff_up/coeff_dn")

    # velocity estimation
    p.add_argument("--vel-lpf-alpha", type=float, default=0.20, help="0..1 LPF alpha for finite-diff velocity")
    p.add_argument("--vel-dir-deadband", type=float, default=0.20, help="deg/s; below this, direction from vel is unreliable")

    # fallback direction from command
    p.add_argument("--cmd-fallback-deadband-deg", type=float, default=0.5, help="deg; if |target-pos| > this use command sign")

    # keyboard clamp for F1M3
    p.add_argument("--f1m3-min-deg", type=float, default=-5.0)
    p.add_argument("--f1m3-max-deg", type=float, default=140.0)

    # printing
    p.add_argument("--print-every", type=float, default=0.2, help="seconds")
    p.add_argument("--debug", action="store_true")

    args = p.parse_args()

    if args.joint < 0 or args.joint > 11:
        raise SystemExit("joint must be 0..11")

    if not os.path.exists(args.model_npz):
        raise SystemExit(f"Model NPZ not found: {args.model_npz}")

    coeff_up, coeff_dn, poly_deg = load_measured_torque_model(args.model_npz)

    print(f"[model] CWD: {os.getcwd()}")
    print(f"[model] loading: {os.path.abspath(args.model_npz)}")
    print(f"[model] keys OK. deg={poly_deg}, coeff_up[0]={coeff_up[0]}, coeff_dn[0]={coeff_dn[0]}")

    print("=== DELTO 3F Torque Debugger (measured torque predictor) ===")
    print(f"selected joint: {args.joint} ({JOINT_NAMES[args.joint]})")
    print(f"Kt: {args.torque_constant} Nm/A   current_scale={args.current_scale}  current_bias={args.current_bias} A")
    print(f"model: {args.model_npz} (poly deg {poly_deg})")
    print("")
    print("Type a command and press Enter:")
    print(f"  <number>  → set F1M3 target angle in degrees ({args.f1m3_min_deg}–{args.f1m3_max_deg})")
    print("  z/zero    → set F1M4 target to 0 deg")
    print("  help      → print this help\n")

    # Modbus
    modbus_client = delto_TCP.Communication()
    if not modbus_client.connect(args.ip, args.port, args.slave_id):
        raise SystemExit("failed to connect")

    # Command targets (degrees): init after first read
    target_deg = None

    # Keyboard thread
    cmd_q: "queue.Queue[tuple]" = queue.Queue()
    threading.Thread(target=stdin_reader, args=(cmd_q,), daemon=True).start()

    # velocity filter state (deg)
    prev_pos_deg = None
    prev_time = None
    vel_f = np.zeros(12, dtype=float)

    # indices
    IDX_F1M3 = 2
    IDX_F1M4 = 3

    last_print = 0.0
    last_dir = "up"  # initial guess

    try:
        while True:
            now = time.time()

            # Read positions & currents
            pos_deg = modbus_client.get_position()
            pos_deg = list(pos_deg) if pos_deg is not None else [0.0] * 12

            cur = modbus_client.get_electric_current()
            cur = np.array(cur, dtype=float) if cur else np.zeros(12, dtype=float)

            # Init targets to "hold current position" on first loop
            if target_deg is None:
                target_deg = pos_deg[:]

            # Handle commands
            while not cmd_q.empty():
                cmd, value = cmd_q.get_nowait()

                if cmd == "help":
                    print(f"  <number>  → set F1M3 target angle in degrees ({args.f1m3_min_deg}–{args.f1m3_max_deg})")
                    print("  z/zero    → set F1M4 target to 0 deg")
                    continue

                # Copy targets
                target_deg = target_deg[:]

                if cmd == "f1m3_angle":
                    ang = clamp(float(value), float(args.f1m3_min_deg), float(args.f1m3_max_deg))
                    target_deg[IDX_F1M3] = ang
                    ok = try_send_position_command(modbus_client, target_deg)
                    print(f"[cmd] F1M3 -> {ang:.2f} deg ({'sent' if ok else 'failed'})")

                elif cmd == "zero_f1m4":
                    target_deg[IDX_F1M4] = 0.0
                    ok = try_send_position_command(modbus_client, target_deg)
                    print(f"[cmd] F1M4 -> 0.00 deg ({'sent' if ok else 'failed'})")

            # Estimate velocities in deg/s via finite difference + LPF
            vel = np.zeros(12, dtype=float)
            if prev_pos_deg is not None and prev_time is not None:
                dt = now - prev_time
                if 1e-4 < dt < 1.0:
                    vel = (np.asarray(pos_deg, dtype=float) - prev_pos_deg) / dt

            a = float(clamp(args.vel_lpf_alpha, 0.0, 1.0))
            vel_f = (1 - a) * vel_f + a * vel

            # Selected joint values
            q_deg = float(pos_deg[args.joint])
            qd_deg_s = float(vel_f[args.joint])
            q_target_deg = float(target_deg[args.joint])

            # Choose direction (up/down model)
            last_dir = choose_direction(
                vel_deg_s=qd_deg_s,
                last_dir=last_dir,
                vel_dir_deadband=float(args.vel_dir_deadband),
                pos_deg=q_deg,
                target_deg=q_target_deg,
                cmd_fallback_deadband_deg=float(args.cmd_fallback_deadband_deg),
            )

            # Measured torque from current
            Ij_raw = float(cur[args.joint])
            Ij = (Ij_raw * float(args.current_scale)) - float(args.current_bias)
            tau_meas = float(args.torque_constant) * Ij

            # Predicted measured torque from learned model
            tau_pred = predict_tau(coeff_up, coeff_dn, q_deg, last_dir)

            # Residual
            residual = tau_meas - tau_pred

            if now - last_print >= float(args.print_every):
                print(
                    f"q={q_deg:+7.2f} deg  "
                    f"qd={qd_deg_s:+6.3f} deg/s  "
                    f"dir={last_dir:>4s}  "
                    f"tau_meas={tau_meas:+.4f}  "
                    f"tau_pred={tau_pred:+.4f}  "
                    f"res={residual:+.4f}"
                )
                if args.debug:
                    print(
                        f"  debug: I_raw={Ij_raw:+.3f}  I_used={Ij:+.3f} A  "
                        f"target={q_target_deg:+.2f} deg"
                    )
                last_print = now

            prev_pos_deg = np.asarray(pos_deg, dtype=float)
            prev_time = now
            time.sleep(0.01)

    except KeyboardInterrupt:
        pass
    finally:
        try:
            modbus_client.disconnect()
        except Exception:
            pass
        print("\nDisconnected.")


if __name__ == "__main__":
    main()
