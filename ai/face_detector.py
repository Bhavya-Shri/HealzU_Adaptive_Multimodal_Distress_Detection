
import cv2
import mediapipe as mp
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from face_features import extract_face_features
from head_pose import estimate_head_pose


# --------------------------------------------------
# 1. Locate the model
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"


# --------------------------------------------------
# 2. Configure Face Landmarker
# --------------------------------------------------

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
# 3. Start webcam
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    detector.close()
    raise RuntimeError("Could not open webcam")


start_time = time.time()
frame_count = 0

print("Face detection started. Press Q to quit.")


# --------------------------------------------------
# 4. Real-time face detection
# --------------------------------------------------

try:
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            print("Failed to read webcam frame")
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp in milliseconds
        timestamp_ms = int((time.time() - start_time) * 1000)

        # Run inference
        results = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # ------------------------------------------
        # 5. Draw face landmarks
        # ------------------------------------------

        if results.face_landmarks:

            face_landmarks = results.face_landmarks[0]

            for landmark in face_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )

            cv2.putText(
                frame,
                "FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # --------------------------------------
            # 6. Extract facial blendshapes
            # --------------------------------------

            if results.face_blendshapes:

                blendshapes = results.face_blendshapes[0]

                # Convert blendshapes into features
                features = extract_face_features(blendshapes)

                # ----------------------------------
                # 7. Estimate head pose
                # ----------------------------------

                head_pose = None

                if results.facial_transformation_matrixes:

                    transformation_matrix = (
                        results.facial_transformation_matrixes[0]
                    )

                    head_pose = estimate_head_pose(
                        transformation_matrix
                    )

                # ----------------------------------
                # 8. Print live results
                # ----------------------------------

                if frame_count % 30 == 0:

                    print("\n--- LIVE FACE FEATURES ---")

                    for name, value in features.items():
                        print(f"{name}: {value:.4f}")

                    if head_pose is not None:

                        print("\n--- HEAD POSE ---")

                        for name, value in head_pose.items():
                            print(f"{name}: {value:.2f} degrees")

                    print("--------------------------")

        else:

            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        frame_count += 1

        # ------------------------------------------
        # 9. Display webcam
        # ------------------------------------------

        cv2.imshow(
            "HealzU - Face Landmarker",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("\nFace detection stopped.")
