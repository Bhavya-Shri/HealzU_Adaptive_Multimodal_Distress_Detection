
import cv2
import mediapipe as mp
import time
import numpy as np

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from head_pose import (
    estimate_head_pose,
    get_rotation_matrix
)


# --------------------------------------------------
# 1. Model setup
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True
)

detector = vision.FaceLandmarker.create_from_options(options)


# --------------------------------------------------
# 2. Webcam setup
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    detector.close()
    raise RuntimeError("Could not open webcam")

start_time = time.time()
frame_count = 0

neutral_matrix = None
calibration_frames = []
calibrating = False

current_label = "NOT CALIBRATED"
samples = []

labels = {
    ord("1"): "TURN LEFT",
    ord("2"): "TURN RIGHT",
    ord("3"): "LOOK UP",
    ord("4"): "LOOK DOWN",
    ord("5"): "TILT LEFT",
    ord("6"): "TILT RIGHT"
}


# --------------------------------------------------
# 3. Instructions
# --------------------------------------------------

print("\nHEAD POSE CALIBRATION")
print("0 = Calibrate neutral (look straight)")
print("1 = Turn left")
print("2 = Turn right")
print("3 = Look up")
print("4 = Look down")
print("5 = Tilt left")
print("6 = Tilt right")
print("R = Recalibrate")
print("Q = Quit\n")


# --------------------------------------------------
# 4. Real-time testing
# --------------------------------------------------

try:
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            print("Could not read webcam frame")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = int(
            (time.time() - start_time) * 1000
        )

        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        pose = None
        current_matrix = None

        if results.facial_transformation_matrixes:

            current_matrix = np.array(
                results.facial_transformation_matrixes[0]
            )

            if calibrating:
                calibration_frames.append(
                    get_rotation_matrix(current_matrix)
                )

                if len(calibration_frames) >= 60:

                    # Average the rotation matrices and project
                    # the result back onto a valid rotation matrix.
                    average_matrix = np.mean(
                        calibration_frames,
                        axis=0
                    )

                    u, _, vt = np.linalg.svd(average_matrix)
                    neutral_matrix = u @ vt

                    if np.linalg.det(neutral_matrix) < 0:
                        u[:, -1] *= -1
                        neutral_matrix = u @ vt

                    calibrating = False
                    current_label = "NEUTRAL CALIBRATED"

                    print("\nNeutral calibration completed!")

            elif neutral_matrix is not None:

                pose = estimate_head_pose(
                    current_matrix,
                    neutral_matrix
                )

                if frame_count % 5 == 0:
                    samples.append({
                        "label": current_label,
                        **pose
                    })

        # Draw face landmarks
        if results.face_landmarks:

            for landmark in results.face_landmarks[0]:

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )

        # Display current label
        cv2.putText(
            frame,
            current_label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Calibration progress
        if calibrating:

            cv2.putText(
                frame,
                f"Calibrating: {len(calibration_frames)}/60",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        # Display relative angles
        if pose is not None:

            for index, axis in enumerate(
                ["yaw", "pitch", "roll"]
            ):

                cv2.putText(
                    frame,
                    f"{axis.capitalize()}: {pose[axis]:.1f}",
                    (20, 85 + index * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

        cv2.imshow(
            "HealzU Head Pose Calibration",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        # ------------------------------------------
        # 5. Keyboard controls
        # ------------------------------------------

        if key == ord("0") or key == ord("r"):

            neutral_matrix = None
            calibration_frames = []
            samples = []

            calibrating = True
            current_label = "CALIBRATING NEUTRAL"

            print("\nKeep your head straight. Calibrating...")

        elif key in labels:
            if neutral_matrix is None:
                print("Calibrate neutral first using 0.")
            else:
                current_label = labels[key]
            # Clear previous samples for this movement
            samples = [
                s for s in samples
                if s["label"] != current_label
            ]
            print(f"\nRecording: {current_label}")
            print("Hold this position steadily for 4 seconds.")

        elif key == ord("q"):
            break

        frame_count += 1


# --------------------------------------------------
# 6. Cleanup and save results
# --------------------------------------------------

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("\n--- HEAD POSE TEST RESULTS ---")

    output_path = BASE_DIR / "head_pose_test_results.txt"

    with open(output_path, "w") as file:

        for label in labels.values():

            matching = [
                s for s in samples
                if s["label"] == label
            ]

            if matching:

                print(f"\n{label}")
                file.write(f"\n{label}\n")

                for axis in ("yaw", "pitch", "roll"):

                    values = [
                        s[axis] for s in matching
                    ]

                    median_value = np.median(values)

                    result = (
                        f"{axis}: {median_value:.2f} degrees"
                    )

                    print(result)
                    file.write(result + "\n")

    print(f"\nResults saved to: {output_path}")
    print("\nTest completed.")
