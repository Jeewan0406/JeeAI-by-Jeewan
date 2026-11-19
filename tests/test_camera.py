import sys
import time
import types

import cv2
import numpy as np

from animal_guard.camera import FileSource, PiCamera2Source, open_source


class FakePicamera2:
    instances = []

    def __init__(self):
        self.camera_controls = {"AfMode": (0, 2, 0), "LensPosition": (0.0, 15.0, 1.0)}
        self.controls_set = []
        self.started = False
        FakePicamera2.instances.append(self)

    def create_video_configuration(self, main, transform, controls, buffer_count):
        assert main["format"] == "RGB888"
        return {"main": main, "controls": controls}

    def configure(self, cfg):
        self.cfg = cfg

    def start(self):
        self.started = True

    def set_controls(self, c):
        self.controls_set.append(c)

    def capture_array(self, stream):
        time.sleep(0.01)
        w, h = self.cfg["main"]["size"]
        return np.zeros((h, w, 3), np.uint8)

    def stop(self):
        self.started = False

    def close(self):
        pass


def install_fakes(monkeypatch):
    pic = types.ModuleType("picamera2")
    pic.Picamera2 = FakePicamera2
    lib = types.ModuleType("libcamera")
    lib.Transform = lambda hflip=0, vflip=0: ("T", hflip, vflip)
    lib.controls = types.SimpleNamespace(AfModeEnum=types.SimpleNamespace(Manual=0, Continuous=2))
    monkeypatch.setitem(sys.modules, "picamera2", pic)
    monkeypatch.setitem(sys.modules, "libcamera", lib)


def test_picamera2_source(monkeypatch):
    install_fakes(monkeypatch)
    cam = PiCamera2Source(640, 480, 10, focus_distance_m=10).start()
    try:
        frame, ts = cam.read(timeout=2)
        assert frame.shape == (480, 640, 3) and ts > 0
        fake = FakePicamera2.instances[-1]
        assert {"AfMode": 0, "LensPosition": 0.1} in fake.controls_set
        cam.set_night(True)
        assert fake.controls_set[-1] == {"FrameDurationLimits": (100000, 120000)}
        cam.set_night(False)
        assert fake.controls_set[-1] == {"FrameDurationLimits": (100000, 100000)}
    finally:
        cam.stop()


def test_open_source_picks_file_and_folder(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.zeros((20, 30, 3), np.uint8))
    src = open_source({"source": "picamera2"}, str(tmp_path))
    assert isinstance(src, FileSource)
    frames = []
    while True:
        f, ts = src.read()
        if f is None:
            break
        frames.append(ts)
    assert len(frames) == 3 and src.finished and frames == sorted(frames)
