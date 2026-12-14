"""python scripts/cam_test.py [index|url]  -> shows feed + FPS. q to quit."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import cv2
from source import FrameSource

src = sys.argv[1] if len(sys.argv) > 1 else 0
fs = FrameSource(src).start()
last = 0
while True:
    f, ts, fid = fs.read()
    if fid == last:
        time.sleep(0.003); continue
    last = fid
    age_ms = (time.time() - ts) * 1000
    cv2.putText(f, f"fps {fs.fps:.0f}  frame age {age_ms:.0f} ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("cam", f)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
fs.stop(); cv2.destroyAllWindows()
