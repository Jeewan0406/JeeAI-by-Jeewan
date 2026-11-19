"""Frame sources: Raspberry Pi camera (Picamera2), USB / RTSP (OpenCV), video files, image folders.

Live sources run a grabber thread and always hand out the NEWEST frame, so a
slow detector never builds up latency.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".h264", ".m4v"}


class FrameSource:
    live = True
    finished = False

    def start(self) -> "FrameSource":
        return self

    def read(self, timeout: float = 2.0) -> tuple[np.ndarray | None, float]:
        raise NotImplementedError

    def set_night(self, night: bool) -> None:  # optional camera tuning
        pass

    def stop(self) -> None:
        pass


class _Grabber(FrameSource):
    """Runs `self._grab()` in a thread; read() returns the latest frame."""

    def __init__(self):
        self._lock = threading.Condition()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self._read_seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        self._open()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        fails = 0
        while not self._stop.is_set():
            try:
                frame = self._grab()
            except Exception as e:  # noqa: BLE001 - camera hiccups must not kill the loop
                log.warning("camera read error: %s", e)
                frame = None
            if frame is None:
                fails += 1
                if fails in (10, 100) or fails % 1000 == 0:
                    log.warning("camera returned no frame %d times; reopening", fails)
                    self._reopen()
                time.sleep(0.05)
                continue
            fails = 0
            with self._lock:
                self._frame, self._ts, self._seq = frame, time.time(), self._seq + 1
                self._lock.notify_all()

    def read(self, timeout: float = 2.0):
        with self._lock:
            if not self._lock.wait_for(lambda: self._seq != self._read_seq, timeout):
                return None, 0.0
            self._read_seq = self._seq
            return self._frame, self._ts

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._close()

    def _reopen(self):
        try:
            self._close()
            time.sleep(1)
            self._open()
        except Exception as e:  # noqa: BLE001
            log.error("camera reopen failed: %s", e)

    def _open(self): ...
    def _grab(self): ...
    def _close(self): ...


class PiCamera2Source(_Grabber):
    def __init__(self, width: int, height: int, fps: float, hflip=False, vflip=False, night_max_exposure_ms=120,
                 focus_distance_m: float | None = 10.0):
        super().__init__()
        self.size, self.fps = (int(width), int(height)), float(fps)
        self.hflip, self.vflip = hflip, vflip
        self.night_max_us = int(night_max_exposure_ms * 1000)
        self.focus_m = focus_distance_m
        self.cam = None

    def _open(self):
        from picamera2 import Picamera2  # apt install python3-picamera2
        from libcamera import Transform

        self.cam = Picamera2()
        frame_us = int(1e6 / self.fps)
        cfg = self.cam.create_video_configuration(
            main={"size": self.size, "format": "RGB888"},  # RGB888 = BGR byte order, what OpenCV wants
            transform=Transform(hflip=int(self.hflip), vflip=int(self.vflip)),
            controls={"FrameDurationLimits": (frame_us, frame_us)},
            buffer_count=3,
        )
        self.cam.configure(cfg)
        self.cam.start()
        self._set_focus()
        log.info("Picamera2 started %sx%s @ %.0f fps", *self.size, self.fps)

    def _set_focus(self):
        """Camera Module 3 has autofocus. Continuous AF hunts on dark, low-contrast IR scenes, so by
        default the lens is fixed at `focus_distance_m`. At the detector's 416 px resolution, focusing at 10 m
        keeps everything from about 1 m to infinity sharp enough."""
        if "AfMode" not in self.cam.camera_controls:
            return  # fixed-focus camera
        from libcamera import controls

        if self.focus_m:
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": 1.0 / float(self.focus_m)})
        else:
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})

    def _grab(self):
        return self.cam.capture_array("main")

    def _close(self):
        if self.cam is not None:
            try:
                self.cam.stop()
                self.cam.close()
            finally:
                self.cam = None

    def set_night(self, night: bool) -> None:
        if self.cam is None:
            return
        frame_us = int(1e6 / self.fps)
        limits = (frame_us, max(frame_us, self.night_max_us)) if night else (frame_us, frame_us)
        try:
            self.cam.set_controls({"FrameDurationLimits": limits})
            log.info("camera exposure limits -> %s us (%s)", limits, "night" if night else "day")
        except Exception as e:  # noqa: BLE001
            log.warning("could not set camera controls: %s", e)


class OpenCVSource(_Grabber):
    """USB webcam index, RTSP/HTTP stream."""

    def __init__(self, src, width: int, height: int, fps: float):
        super().__init__()
        self.src = int(src) if str(src).isdigit() else src
        self.width, self.height, self.fps = width, height, fps
        self.cap = None

    def _open(self):
        self.cap = cv2.VideoCapture(self.src)
        if isinstance(self.src, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {self.src!r}")
        log.info("OpenCV source %r opened", self.src)

    def _grab(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def _close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FileSource(FrameSource):
    """Video file or folder of images, processed frame by frame (for testing)."""

    live = False

    def __init__(self, path: str | Path, fps: float = 0):
        self.path = Path(path)
        self.fps = fps
        self.images: list[Path] = []
        self.cap = None
        self.i = 0
        self.t0 = time.time()

    def start(self):
        if self.path.is_dir():
            self.images = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMG_EXTS)
            if not self.images:
                raise RuntimeError(f"no images in {self.path}")
        else:
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open {self.path}")
            self.fps = self.fps or self.cap.get(cv2.CAP_PROP_FPS) or 15
        return self

    def read(self, timeout: float = 2.0):
        if self.images:
            if self.i >= len(self.images):
                self.finished = True
                return None, 0.0
            frame = cv2.imread(str(self.images[self.i]))
            self.current_name = self.images[self.i].name
            self.i += 1
            # pretend frames are 1/fps apart so time-based logic behaves like a live camera
            return frame, self.t0 + self.i / (self.fps or 5)
        ok, frame = self.cap.read()
        if not ok:
            self.finished = True
            return None, 0.0
        self.i += 1
        return frame, self.t0 + self.i / self.fps

    def stop(self):
        if self.cap is not None:
            self.cap.release()


def open_source(cam_cfg: dict, override: str | None = None) -> FrameSource:
    src = override if override is not None else cam_cfg["source"]
    s = str(src)
    if s == "picamera2":
        return PiCamera2Source(cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"], cam_cfg["hflip"],
                               cam_cfg["vflip"], cam_cfg["night_max_exposure_ms"],
                               cam_cfg.get("focus_distance_m")).start()
    p = Path(s)
    if p.is_dir() or (p.suffix.lower() in VIDEO_EXTS and p.exists()):
        return FileSource(p).start()
    return OpenCVSource(src, cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"]).start()
