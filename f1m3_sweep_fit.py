#!/usr/bin/env python3
"""
Fit tau_meas vs measured position (pos_deg) using only low-velocity samples.

Reads your CSV from the sweep script (f1m3_sweep.csv), filters to quasi-static points
(|vel_deg_s| <= vel_thresh), then fits TWO models (up and down) using measured position:

  tau_meas_Nm = poly(pos_deg)

"up" vs "down" can be taken from:
  1) the CSV column sweep ("up"/"down") if present, OR
  2) the sign of vel_deg_s (recommended if your sweep labels are unreliable)

Outputs:
- coefficients printed
- saves npz: <csv_basename>_posfit.npz with coeff_up/coeff_dn and metadata

Usage:
  python3 fit_tau_vs_pos.py --csv f1m3_sweep.csv --vel-thresh 0.5 --poly-deg 5
"""

import os
import argparse
import numpy as np


def load_csv(path: str):
    # no pandas dependency; numpy can parse this simple CSV
    # columns are:
    # t,sweep,target_deg,pos_deg,vel_deg_s,I_A,tau_meas_Nm,settled
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return data


def polyfit(q_deg, tau_nm, degree: int):
    q = np.asarray(q_deg, dtype=float)
    t = np.asarray(tau_nm, dtype=float)
    if len(q) < degree + 1:
        raise ValueError(f"Need at least {degree+1} points for degree {degree}, got {len(q)}")
    return np.polyfit(q, t, degree)


def rmse(q_deg, tau_nm, coeff):
    q = np.asarray(q_deg, dtype=float)
    t = np.asarray(tau_nm, dtype=float)
    pred = np.polyval(coeff, q)
    return float(np.sqrt(np.mean((pred - t) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="f1m3_sweep.csv")
    ap.add_argument("--poly-deg", type=int, default=5)
    ap.add_argument("--vel-thresh", type=float, default=0.5, help="deg/s, keep samples with |vel| <= this")
    ap.add_argument("--min-pos", type=float, default=None, help="optional clamp: drop samples with pos_deg < min")
    ap.add_argument("--max-pos", type=float, default=None, help="optional clamp: drop samples with pos_deg > max")
    ap.add_argument(
        "--split",
        type=str,
        default="vel",
        choices=["vel", "sweep"],
        help="How to split up vs down: 'vel' uses sign of vel_deg_s, 'sweep' uses CSV sweep column",
    )
    ap.add_argument(
        "--vel-sign-deadband",
        type=float,
        default=0.05,
        help="deg/s; when splitting by vel sign, ignore samples with |vel| < deadband (ambiguous direction)",
    )
    ap.add_argument("--out", type=str, default=None, help="output .npz (default: <csv_basename>_posfit.npz)")
    args = ap.parse_args()

    data = load_csv(args.csv)

    # pull columns robustly
    pos = np.asarray(data["pos_deg"], dtype=float)
    vel = np.asarray(data["vel_deg_s"], dtype=float)
    tau = np.asarray(data["tau_meas_Nm"], dtype=float)

    # 1) filter to quasi-static points
    vth = float(args.vel_thresh)
    keep = np.abs(vel) <= vth

    # optional position range filter
    if args.min_pos is not None:
        keep &= (pos >= float(args.min_pos))
    if args.max_pos is not None:
        keep &= (pos <= float(args.max_pos))

    pos_k = pos[keep]
    vel_k = vel[keep]
    tau_k = tau[keep]

    if len(pos_k) == 0:
        raise SystemExit("No samples left after velocity/position filtering. Increase --vel-thresh or check CSV.")

    # 2) split up vs down
    if args.split == "sweep":
        if "sweep" not in data.dtype.names:
            raise SystemExit("CSV has no 'sweep' column; use --split vel")
        sweep = np.asarray(data["sweep"], dtype=str)[keep]
        is_up = np.char.startswith(np.char.lower(sweep), "up")
        is_dn = np.char.startswith(np.char.lower(sweep), "down")

    else:
        # split by velocity sign (recommended)
        dead = float(args.vel_sign_deadband)
        is_up = vel_k > dead
        is_dn = vel_k < -dead

    pos_up = pos_k[is_up]
    tau_up = tau_k[is_up]
    pos_dn = pos_k[is_dn]
    tau_dn = tau_k[is_dn]

    print(f"Loaded: {len(pos)} samples from {args.csv}")
    print(f"Quasi-static (|vel|<={vth}): {len(pos_k)} samples")
    print(f"Up-set:   {len(pos_up)} samples")
    print(f"Down-set: {len(pos_dn)} samples")

    deg = int(args.poly_deg)
    if len(pos_up) < deg + 1 or len(pos_dn) < deg + 1:
        raise SystemExit(
            f"Not enough points for degree {deg}: need >= {deg+1} per direction.\n"
            f"Try --poly-deg 3, increase --vel-thresh, or ensure you have both sweeps."
        )

    # 3) fit
    coeff_up = polyfit(pos_up, tau_up, deg)
    coeff_dn = polyfit(pos_dn, tau_dn, deg)

    # 4) report
    np.set_printoptions(precision=6, suppress=True)
    print("\n=== Fit results: tau_meas_Nm = poly(pos_deg) ===")
    print(f"poly degree: {deg}")
    print("coeff_up (highest power first):")
    print(coeff_up)
    print("coeff_dn (highest power first):")
    print(coeff_dn)
    print(f"RMSE up:   {rmse(pos_up, tau_up, coeff_up):.4f} Nm")
    print(f"RMSE down: {rmse(pos_dn, tau_dn, coeff_dn):.4f} Nm")

    # 5) save
    if args.out is None:
        base, _ = os.path.splitext(args.csv)
        out = base + "_posfit.npz"
    else:
        out = args.out

    np.savez(
        out,
        coeff_up=coeff_up,
        coeff_dn=coeff_dn,
        poly_deg=deg,
        vel_thresh=vth,
        split=args.split,
        vel_sign_deadband=float(args.vel_sign_deadband),
        min_pos=args.min_pos if args.min_pos is not None else np.nan,
        max_pos=args.max_pos if args.max_pos is not None else np.nan,
    )
    print(f"\nSaved: {out}")

    # 6) tiny usage snippet
    print("\nPredict snippet:")
    print("  import numpy as np")
    print(f"  m=np.load('{out}')")
    print("  cu, cd = m['coeff_up'], m['coeff_dn']")
    print("  def predict_tau(pos_deg, direction):")
    print("      c = cu if direction=='up' else cd")
    print("      return float(np.polyval(c, pos_deg))")


if __name__ == "__main__":
    main()
