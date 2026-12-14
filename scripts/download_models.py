"""Downloads MediaPipe model files into models/. Run once per machine."""
import pathlib, urllib.request

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "face_landmarker.task": f"{BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}
out = pathlib.Path(__file__).resolve().parent.parent / "models"
out.mkdir(exist_ok=True)
for name, url in MODELS.items():
    dst = out / name
    if dst.exists() and dst.stat().st_size > 100_000:
        print("have", name); continue
    print("downloading", name)
    urllib.request.urlretrieve(url, dst)
    print("  ->", dst, f"{dst.stat().st_size/1e6:.1f} MB")
