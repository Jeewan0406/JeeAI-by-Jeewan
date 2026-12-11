import copy

import numpy as np
import pytest

import animal_guard.app as app_mod
from animal_guard.config import DEFAULTS, deep_merge, load_config
from animal_guard.detector import Detection


class ScriptedDetector:
    """Stands in for the real model: returns whatever the test queued."""

    script: list = []

    def __init__(self, *a, **kw):
        self.names = ["person", "dog", "bear", "deer"]
        self.input_hw = (416, 416)
        self.last_ms = 1.0
        self.calls = 0

    def detect(self, frame, conf=None):
        self.calls += 1
        return ScriptedDetector.script.pop(0) if ScriptedDetector.script else []


@pytest.fixture
def guard(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "Detector", ScriptedDetector)
    cfg = deep_merge(DEFAULTS, {
        "model": {"path": "unused"},
        "deterrent": {"classes": ["bear", "deer"], "outputs": [{"type": "gpio", "pin": 17}]},
        "events": {"dir": str(tmp_path / "events")},
        "night": {"mode": "day"},
    })
    cfg["_base_dir"] = str(tmp_path)

    def make(**over):
        c = deep_merge(cfg, over)
        c["_base_dir"] = str(tmp_path)
        return app_mod.AnimalGuard(c, dry_run=True)

    return make


def bear(conf=0.8):
    return Detection(100, 100, 400, 400, conf, 2, "bear")


def person():
    return Detection(500, 100, 600, 400, 0.9, 0, "person")


FRAME = np.full((480, 640, 3), 120, np.uint8)


def test_alarm_needs_confirmation(guard):
    g = guard(motion={"enabled": False})
    ScriptedDetector.script = [[bear()], [bear()]]
    _, confirmed, action = g.process(FRAME, 0.0)
    assert action == "" and not g.deterrent.active
    _, confirmed, action = g.process(FRAME, 0.2)
    assert confirmed == {"bear"} and action == "started" and g.deterrent.active
    assert g.stats["alarms"] == 1
    snaps = list((g.events.dir / "snapshots").glob("*_bear.jpg"))
    assert len(snaps) == 1
    g.close()
    assert not g.deterrent.active


def test_non_deterrent_animal_only_logged(guard):
    g = guard(motion={"enabled": False})
    dog = Detection(100, 100, 400, 400, 0.9, 1, "dog")
    ScriptedDetector.script = [[dog], [dog], [dog]]
    for t in range(3):
        _, confirmed, action = g.process(FRAME, t * 0.2)
    assert confirmed == {"dog"} and action == "" and g.stats["alarms"] == 0
    g.close()
    assert "dog" in (g.events.dir / "events.csv").read_text()


def test_person_suppression(guard):
    g = guard(motion={"enabled": False}, deterrent={"suppress_if_person": True})
    ScriptedDetector.script = [[bear(), person()], [bear(), person()]]
    g.process(FRAME, 0)
    _, _, action = g.process(FRAME, 0.2)
    assert action == "suppressed" and not g.deterrent.active
    g.close()


def test_motion_gate_skips_detector_when_static(guard):
    g = guard(motion={"enabled": True, "idle_interval_s": 2.0, "active_hold_s": 0.0})
    ScriptedDetector.script = []
    for i in range(20):  # 2 s of static frames at 10 fps
        g.process(FRAME, i * 0.1)
    assert g.detector.calls <= 2  # first frame + one idle check
    g.close()


def test_load_config_resolves_project_root(tmp_path):
    (tmp_path / "configs").mkdir()
    p = tmp_path / "configs" / "guard.yaml"
    p.write_text("model: {threads: 2}\n")
    cfg = load_config(p)
    assert cfg["model"]["threads"] == 2 and cfg["model"]["conf"] == DEFAULTS["model"]["conf"]
    assert cfg["_base_dir"] == str(tmp_path)


def test_repo_guard_yaml_is_valid():
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "guard.yaml")
    assert set(cfg["deterrent"]["classes"]) == {"bear", "deer", "porcupine", "elephant", "tiger", "leopard",
                                                "fox", "monkey"}
    assert copy.deepcopy(cfg)


def test_max_fps_caps_detector_runs(guard):
    g = guard(model={"max_fps": 5}, motion={"enabled": False})
    for i in range(30):  # 2 s of frames at 15 fps
        g.process(FRAME, i / 15)
    assert 9 <= g.detector.calls <= 11  # about 5 runs per second instead of 15
    g.close()


def test_max_fps_zero_runs_every_frame(guard):
    g = guard(motion={"enabled": False})
    for i in range(30):
        g.process(FRAME, i / 15)
    assert g.detector.calls == 30
    g.close()


def test_fit_report():
    from animal_guard.detector import fit_report

    waste, width = fit_report((360, 640), (320, 320))  # 16:9 camera, square model
    assert waste == pytest.approx(0.4375) and width == pytest.approx(1.0)
    waste, width = fit_report((360, 640), (192, 320))  # 16:9 camera, 16:9 model
    assert waste < 0.07 and width == pytest.approx(1.0)
    waste, width = fit_report((480, 640), (192, 320))  # 4:3 camera on the 16:9 model: animals 20% smaller
    assert width == pytest.approx(0.8)
    waste, width = fit_report((480, 640), (256, 320))  # 4:3 camera, 4:3 model
    assert waste < 0.07 and width == pytest.approx(1.0)


def test_warns_once_when_model_shape_does_not_fit(guard, caplog):
    g = guard()
    with caplog.at_level("WARNING"):
        g._check_fit(FRAME)           # 4:3 frame on the 416x416 test model: wasted padding
        g._check_fit(FRAME)
    assert sum("grey padding" in r.message for r in caplog.records) == 1
    g.close()


def test_pi_check_decodes_throttle_flags():
    from tools.pi_check import decode_throttled

    assert decode_throttled(0x0) == []
    flags = decode_throttled(0x50005)
    assert any("under-voltage NOW" in f for f in flags) and any("throttled NOW" in f for f in flags)
    assert any("since boot" in f for f in flags)
