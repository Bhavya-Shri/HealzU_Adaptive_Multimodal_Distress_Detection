"""
Threaded latest-frame reader.
- Always returns the NEWEST frame (no buffered lag, important for MJPEG from ESP32-CAM).
- Accepts a webcam index (0, 1) or a URL ("http://192.168.x.x:81/stream") or a video file.
- Reconnects automatically if a stream drops.
- Each frame carries its capture epoch time so latency can be measured end to end.
"""
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class FrameSource:
    def __init__(self, src: Union[int, str] = 0, width: int = 640, height: int = 480):
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self.src, self.width, self.height = src, width, height
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ts = 0.0
        self._id = 0
        self._stop = threading.Event()
        self._is_file = isinstance(src, str) and not src.startswith(("http://", "https://", "rtsp://"))
        self._fps = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ---- public ----
    def start(self) -> "FrameSource":
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < 10:
            time.sleep(0.05)
        if self._frame is None:
            raise RuntimeError(f"No frames from source {self.src!r}. Check index/URL/power.")
        return self

    def read(self) -> Tuple[Optional[np.ndarray], float, int]:
        """Returns (frame_copy, capture_epoch_s, frame_id). frame is None until first frame."""
        with self._lock:
            if self._frame is None:
                return None, 0.0, self._id
            return self._frame.copy(), self._ts, self._id

    @property
    def fps(self) -> float:
        return self._fps

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    # ---- internals ----
    def _open(self):
        cap = cv2.VideoCapture(self.src)
        if not self._is_file and isinstance(self.src, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        cap = self._open()
        n, t_fps = 0, time.time()
        while not self._stop.is_set():
            ok, f = cap.read()
            if not ok:
                if self._is_file:                 # loop video files (handy for offline testing)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                cap.release()
                time.sleep(1.0)                   # stream dropped: reconnect
                cap = self._open()
                continue
            if f.shape[1] != self.width:          # normalise size so models see consistent input
                f = cv2.resize(f, (self.width, self.height))
            with self._lock:
                self._frame, self._ts, self._id = f, time.time(), self._id + 1
            if self._is_file:
                time.sleep(1 / 30)
            n += 1
            if time.time() - t_fps >= 1.0:
                self._fps = n / (time.time() - t_fps)
                n, t_fps = 0, time.time()
        cap.release()
