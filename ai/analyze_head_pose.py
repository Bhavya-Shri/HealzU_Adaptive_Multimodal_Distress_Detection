"""
Controlled head-pose validation (return-to-neutral protocol).

WHAT THIS DOES
  1. You calibrate a neutral reference (press 0, look straight, 60 frames).
  2. You press SPACE and the script walks you through a fixed protocol:
         HOLD straight -> [MOVE -> HOLD pose -> RETURN -> HOLD straight] x many
     Every frame is logged with its phase label, so "turning", "holding the pose"
     and "back at neutral" can never be mixed up (this was the flaw in the old test:
     the label stayed on while you returned to straight, polluting the median).
  3. It saves the RAW rotation matrix of every frame, not just Euler angles.
     That lets analyze_head_pose.py compare several Euler conventions offline
     on the SAME recording, without re-recording.

RUN (from the repo root, venv active):
    python ai/test_head_pose.py
    python ai/analyze_head_pose.py            # analyses the newest run

KEYS (click the video window first so it has keyboard focus)
    0 or R : (re)calibrate neutral - look straight at the camera, stay still
    SPACE  : start the guided protocol (after calibration)
    Q      : quit (data is already on disk, it is flushed every frame)

OUTPUT (data/head_pose/)
    run_<timestamp>.csv           one row per frame
    run_<timestamp>_neutral.json  the calibrated neutral rotation + calibration spread
"""
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from head_pose import estimate_head_pose, get_rotation_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
OUT_DIR = BASE_DIR / "data" / "head_pose"

# ---------------- protocol settings (edit freely) ----------------
CALIB_FRAMES = 60
SETTLE_S = 2.0      # time allowed to reach the pose / return to straight (not analysed)
HOLD_S = 3.0        # steady hold that IS analysed
REPS = 2
SIZES = [("SMALL", "about 15 deg"), ("LARGE", "about 35 deg")]
MOVES = [
    ("TURN_LEFT", "Turn head LEFT"),
    ("TURN_RIGHT", "Turn head RIGHT"),
    ("LOOK_UP", "Look UP"),
    ("LOOK_DOWN", "Look DOWN"),
    ("TILT_LEFT", "Tilt head to LEFT shoulder"),
    ("TILT_RIGHT", "Tilt head to RIGHT shoulder"),
]

ROT_COLS = [f"r{i}{j}" for i in range(3) for j in range(3)]
LOG_COLUMNS = (["t", "frame", "phase", "label", "size", "rep", "cycle", "face"]
               + ROT_COLS + ["yaw_cur", "pitch_cur", "roll_cur"])


# ---------------- protocol scheduler (pure logic, unit-testable) ----------------
@dataclass
class Segment:
    phase: str        # NEUTRAL_START | MOVE | HOLD | RETURN | RETURN_HOLD
    label: str        # e.g. TURN_LEFT, RETURN_AFTER_TURN_LEFT, NEUTRAL_START
    size: str
    rep: int
    cycle: int
    duration: float
    text: str


def build_schedule():
    segs = [Segment("NEUTRAL_START", "NEUTRAL_START", "-", 0, 0, HOLD_S + SETTLE_S,
                    "Look STRAIGHT and hold still")]
    cycle = 0
    for rep in range(1, REPS + 1):
        for size, size_text in SIZES:
            for move, move_text in MOVES:
                cycle += 1
                kw = dict(size=size, rep=rep, cycle=cycle)
                segs += [
                    Segment("MOVE", move, duration=SETTLE_S,
                            text=f"{move_text} ({size_text})", **kw),
                    Segment("HOLD", move, duration=HOLD_S,
                            text=f"HOLD still: {move_text}", **kw),
                    Segment("RETURN", f"RETURN_AFTER_{move}", duration=SETTLE_S,
                            text="Return to STRAIGHT", **kw),
                    Segment("RETURN_HOLD", f"RETURN_AFTER_{move}", duration=HOLD_S,
                            text="HOLD still: STRAIGHT", **kw),
                ]
    return segs


class ProtocolRunner:
    def __init__(self, schedule):
        self.schedule = schedule
        self.starts = np.concatenate([[0.0], np.cumsum([s.duration for s in schedule])])
        self.t0 = None

    def start(self, now):
        self.t0 = now

    @property
    def total_s(self):
        return float(self.starts[-1])

    def at(self, now):
        """Returns (segment, seconds_remaining_in_segment) or None when finished."""
        e = now - self.t0
        if e >= self.total_s:
            return None
        i = int(np.searchsorted(self.starts, e, side="right") - 1)
        return self.schedule[i], float(self.starts[i + 1] - e)


# ---------------- calibration helper ----------------
def average_rotation(rotations):
    """Chordal mean of rotation matrices (mean, then project back onto SO(3))."""
    mean = np.mean(rotations, axis=0)
    u, _, vt = np.linalg.svd(mean)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def geodesic_deg(r_a, r_b):
    """Smallest rotation angle (degrees) between two rotations. Convention-free."""
    return float(np.degrees(Rotation.from_matrix(r_a @ r_b.T).magnitude()))


# ---------------- main (webcam) ----------------
def main():
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUT_DIR / f"run_{stamp}.csv"
    neutral_path = OUT_DIR / f"run_{stamp}_neutral.json"

    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,       # not needed here, saves CPU
            output_facial_transformation_matrixes=True,
        )
    )
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        detector.close()
        raise RuntimeError("Could not open webcam")

    schedule = build_schedule()
    runner = ProtocolRunner(schedule)
    print(f"\nProtocol length: {runner.total_s / 60:.1f} min, {len(schedule)} segments")
    print("0 = calibrate neutral | SPACE = start protocol | Q = quit\n")

    neutral = None
    calibrating = False
    calib = []
    running = False
    frame_idx = 0
    last_ts = -1
    t_start = time.perf_counter()

    f = open(csv_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(LOG_COLUMNS)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read webcam frame")
                break

            now = time.perf_counter()
            ts = int((now - t_start) * 1000)
            ts = max(ts, last_ts + 1)            # MediaPipe needs strictly increasing timestamps
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            face = bool(res.facial_transformation_matrixes)
            rot = get_rotation_matrix(np.array(res.facial_transformation_matrixes[0])) if face else None

            # ---- calibration ----
            if calibrating and face:
                calib.append(rot)
                if len(calib) >= CALIB_FRAMES:
                    neutral = average_rotation(calib)
                    spread = [geodesic_deg(r, neutral) for r in calib]
                    med, mx = float(np.median(spread)), float(np.max(spread))
                    neutral_path.write_text(json.dumps({
                        "neutral": neutral.tolist(),
                        "calib_spread_median_deg": med,
                        "calib_spread_max_deg": mx,
                        "calib_frames": len(calib),
                    }, indent=2))
                    calibrating = False
                    print(f"\nNeutral calibrated. Spread during calibration: "
                          f"median {med:.2f} deg, max {mx:.2f} deg")
                    if mx > 3.0:
                        print("  WARNING: you moved during calibration (max > 3 deg). Press R and redo it.")

            # ---- protocol state ----
            seg, remaining = None, 0.0
            if running:
                state = runner.at(now)
                if state is None:
                    print("\nProtocol finished.")
                    break
                seg, remaining = state

            # ---- live angles (current convention, for on-screen feedback only) ----
            ang = None
            if face and neutral is not None and not calibrating:
                ang = estimate_head_pose(rot, neutral)

            # ---- log every frame during the protocol ----
            if running and seg is not None:
                row = [round(now - runner.t0, 4), frame_idx, seg.phase, seg.label,
                       seg.size, seg.rep, seg.cycle, int(face)]
                row += [f"{v:.8f}" for v in rot.flatten()] if face else [""] * 9
                row += [ang["yaw"], ang["pitch"], ang["roll"]] if ang else ["", "", ""]
                writer.writerow(row)
                f.flush()

            # ---- overlay ----
            if res.face_landmarks:
                h, w = frame.shape[:2]
                for lm in res.face_landmarks[0][::4]:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 0), -1)

            def put(text, y, color=(255, 255, 255), scale=0.7):
                cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)

            if calibrating:
                put(f"CALIBRATING {len(calib)}/{CALIB_FRAMES}: look straight, stay still", 40, (0, 255, 255))
            elif neutral is None:
                put("Press 0 and look straight to calibrate", 40, (0, 165, 255))
            elif not running:
                put("Neutral OK. Press SPACE to start protocol", 40, (0, 255, 0))
            elif seg is not None:
                recorded = seg.phase in ("HOLD", "RETURN_HOLD", "NEUTRAL_START")
                color = (0, 255, 0) if recorded else (0, 200, 255)
                put(f"[{seg.size} rep{seg.rep} #{seg.cycle}] {seg.text}", 40, color, 0.8)
                put(f"{remaining:0.1f}s   total left {max(0.0, runner.total_s - (now - runner.t0)):.0f}s", 75)
            if not face:
                put("NO FACE", 110, (0, 0, 255), 0.9)
            if ang:
                put(f"yaw {ang['yaw']:6.1f}  pitch {ang['pitch']:6.1f}  roll {ang['roll']:6.1f}",
                    frame.shape[0] - 20, (255, 255, 255), 0.7)

            cv2.imshow("HealzU head pose validation", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("0"), ord("r")):
                neutral, calibrating, calib, running = None, True, [], False
                print("\nLook straight and stay still. Calibrating...")
            elif key == ord(" "):
                if neutral is None:
                    print("Calibrate neutral first (press 0).")
                else:
                    running = True
                    runner.start(time.perf_counter())
                    print("Protocol started. Follow the on-screen instructions.")
            elif key == ord("q"):
                break
            frame_idx += 1
    finally:
        f.close()
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
        print(f"\nSaved: {csv_path}")
        if neutral_path.exists():
            print(f"Saved: {neutral_path}")
        print("Next: python ai/analyze_head_pose.py")


if __name__ == "__main__":
    main()
