"""
Offline analysis of a head-pose validation run (see test_head_pose.py).

    python ai/analyze_head_pose.py                 # newest run in data/head_pose/
    python ai/analyze_head_pose.py path/to/run.csv

It answers, with numbers, WHICH of these is the real cause of the inconsistent
small-movement results:
  (1) neutral drift          -> section 2: return-to-neutral residuals (geodesic angle)
  (2) inconsistent movement  -> section 3: spread between repetitions / unsteady holds
  (3) Euler / coordinate     -> section 4: purity of the dominant axis under two conventions
      convention / cross-axis    (geodesic angle is convention-free, so it is the reference)

Conventions compared (both computed from the SAME saved rotation matrices):
  A "current": R_rel = R_cur @ R_neu.T   (change expressed in the CAMERA frame), Euler 'xyz' extrinsic
               -> exactly what ai/head_pose.py does today
  B "head-frame": R_rel = R_neu.T @ R_cur (change expressed in the HEAD's own frame), Euler 'YXZ' intrinsic
               -> yaw about the head's vertical axis, then pitch, then roll
Nothing in head_pose.py is changed by running this.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "data" / "head_pose"
HOLD_SKIP_S = 1.0          # ignore the first second of each hold (still settling)
ON_AXIS = {"TURN": "yaw", "LOOK": "pitch", "TILT": "roll"}


def load(csv_path):
    neutral_path = csv_path.with_name(csv_path.stem + "_neutral.json")
    meta = json.loads(neutral_path.read_text())
    neutral = np.array(meta["neutral"])
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r["face"] != "1":
                continue
            R = np.array([float(r[f"r{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
            rows.append({"t": float(r["t"]), "phase": r["phase"], "label": r["label"],
                         "size": r["size"], "rep": int(r["rep"]), "cycle": int(r["cycle"]), "R": R})
    return rows, neutral, meta


def angles_A(R, N):
    a = Rotation.from_matrix(R @ N.T).as_euler("xyz", degrees=True)
    return {"pitch": a[0], "yaw": a[1], "roll": a[2]}


def angles_B(R, N):
    a = Rotation.from_matrix(N.T @ R).as_euler("YXZ", degrees=True)
    return {"yaw": a[0], "pitch": a[1], "roll": a[2]}


def geodesic(R, N):
    return float(np.degrees(Rotation.from_matrix(R @ N.T).magnitude()))


def segments(rows):
    """Group rows into (cycle, phase) hold segments; drop the first HOLD_SKIP_S of each."""
    groups = {}
    for r in rows:
        if r["phase"] in ("HOLD", "RETURN_HOLD", "NEUTRAL_START"):
            groups.setdefault((r["cycle"], r["phase"], r["label"], r["size"], r["rep"]), []).append(r)
    out = []
    for key, g in groups.items():
        t0 = g[0]["t"]
        g = [r for r in g if r["t"] - t0 >= HOLD_SKIP_S]
        if len(g) >= 10:
            out.append((key, g))
    return sorted(out, key=lambda x: x[1][0]["t"])


def seg_stats(g, N):
    geo = [geodesic(r["R"], N) for r in g]
    A = {k: np.median([angles_A(r["R"], N)[k] for r in g]) for k in ("yaw", "pitch", "roll")}
    B = {k: np.median([angles_B(r["R"], N)[k] for r in g]) for k in ("yaw", "pitch", "roll")}
    # jitter: how much the pose wobbles inside the hold (deg), convention-free
    mean_R = Rotation.from_matrix(np.array([r["R"] for r in g])).mean().as_matrix()
    jitter = float(np.median([geodesic(r["R"], mean_R) for r in g]))
    return {"geo": float(np.median(geo)), "A": A, "B": B, "jitter": jitter}


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        runs = sorted(OUT_DIR.glob("run_*.csv"))
        if not runs:
            sys.exit(f"No runs found in {OUT_DIR}. Run ai/test_head_pose.py first.")
        path = runs[-1]
    rows, N, meta = load(path)
    segs = segments(rows)
    print(f"\nRun: {path.name}   usable face frames: {len(rows)}   hold segments: {len(segs)}")
    print(f"Calibration spread: median {meta['calib_spread_median_deg']:.2f} deg, "
          f"max {meta['calib_spread_max_deg']:.2f} deg")

    stats = [(k, seg_stats(g, N)) for k, g in segs]

    # ---------- 1. neutral at start ----------
    print("\n== 1. Neutral reference check ==")
    for k, s in stats:
        if k[1] == "NEUTRAL_START":
            print(f"  straight-hold at start vs calibrated neutral: {s['geo']:.2f} deg "
                  f"(hold jitter {s['jitter']:.2f} deg)")

    # ---------- 2. return-to-neutral ----------
    print("\n== 2. Return-to-neutral residual (convention-free, deg from calibrated neutral) ==")
    print(f"  {'cycle':>5} {'after':<12} {'size':<6} {'rep':>3} {'residual':>9} {'jitter':>7}")
    resid = []
    for k, s in stats:
        cyc, phase, label, size, rep = k
        if phase == "RETURN_HOLD":
            resid.append((cyc, s["geo"]))
            print(f"  {cyc:>5} {label.replace('RETURN_AFTER_', ''):<12} {size:<6} {rep:>3} "
                  f"{s['geo']:>9.2f} {s['jitter']:>7.2f}")
    if resid:
        vals = [v for _, v in resid]
        half = len(vals) // 2
        print(f"  median residual {np.median(vals):.2f} deg | max {max(vals):.2f} | "
              f"first half {np.median(vals[:half]):.2f} -> second half {np.median(vals[half:]):.2f} "
              f"(a rise = drift)")

    # ---------- 3 + 4. per movement ----------
    print("\n== 3/4. Per movement: magnitude, repeatability, axis purity ==")
    print("  purity = |dominant-axis angle| / geodesic angle  (1.00 = pure single-axis rotation)")
    print("  leak   = largest off-axis angle / dominant-axis angle")
    groups = {}
    for k, s in stats:
        cyc, phase, label, size, rep = k
        if phase == "HOLD":
            groups.setdefault((label, size), []).append(s)
    print(f"\n  {'movement':<11} {'size':<6} {'geo(per rep)':<16} | "
          f"{'A cur: on-axis':>14} {'purity':>7} {'leak':>6} | {'B head: on-axis':>15} {'purity':>7} {'leak':>6}")
    score = {"A": [], "B": []}
    for (label, size), ss in sorted(groups.items()):
        dom = ON_AXIS[label.split("_")[0]]
        geos = [s["geo"] for s in ss]
        line = f"  {label:<11} {size:<6} {', '.join(f'{g:5.1f}' for g in geos):<16} |"
        for name in ("A", "B"):
            on = np.array([s[name][dom] for s in ss])
            off = np.array([max(abs(v) for ax, v in s[name].items() if ax != dom) for s in ss])
            purity = np.median(np.abs(on) / np.maximum(geos, 1e-6))
            leak = np.median(off / np.maximum(np.abs(on), 1e-6))
            score[name].append((purity, leak))
            line += f" {np.median(on):>14.1f} {purity:>7.2f} {leak:>6.2f} |"
        print(line)
    for name, lab in (("A", "A current"), ("B", "B head-frame")):
        if score[name]:
            p = np.mean([x[0] for x in score[name]])
            l = np.mean([x[1] for x in score[name]])
            print(f"  mean purity {lab:<13}: {p:.2f}   mean leak: {l:.2f}")

    # ---------- reading guide ----------
    print("""
== How to read this ==
 * Section 2 residual small (< ~3 deg) and not rising  -> neutral reference is NOT the problem.
   Residual > ~5 deg or rising -> drift/neutral problem; recalibrate more often or re-anchor.
 * Section 3: geodesic values differ a lot between reps of the same movement -> movement capture
   inconsistency (you did not reach/hold the same angle). Not a maths problem.
 * Section 4: if purity A is clearly lower (and leak higher) than B on the SAME data, the camera-frame
   decomposition is mixing axes. Only then is changing the convention justified.
   If A and B are both ~1.0 / low leak, keep the current convention.
 * Jitter > ~1.5 deg inside a hold -> the pose is not steady, or tracking is noisy (lighting/distance).
""")


if __name__ == "__main__":
    main()