import copy

import numpy as np

from animal_guard.app import filter_detections
from animal_guard.config import DEFAULTS
from animal_guard.detector import Detection
from animal_guard.lowlight import NightController, frame_stats
from animal_guard.motion import MotionGate


def colourful(brightness=150):
    img = np.zeros((240, 320, 3), np.uint8)
    img[:, :160] = (0, brightness, brightness // 3)
    img[:, 160:] = (brightness, brightness // 4, 0)
    return img


def ir_gray(level=120):
    return np.full((240, 320, 3), level, np.uint8)


def night_cfg(**kw):
    c = copy.deepcopy(DEFAULTS["night"])
    c.update(kw)
    return c


def test_frame_stats():
    b, s = frame_stats(ir_gray(100))
    assert abs(b - 100) < 1 and s < 1
    b, s = frame_stats(colourful())
    assert s > 100


def test_auto_day_to_night_on_darkness():
    n = NightController(night_cfg(hold_s=5), dry_run=True)
    assert n.update(colourful(), 0)[0] == "day"
    assert n.update(colourful(20), 1)[0] == "day"  # hold time not passed yet
    assert n.update(colourful(20), 6) == ("night", True)


def test_ir_lit_scene_stays_night_even_when_bright():
    """Our own IR lamp makes the frame bright but colourless: must not flip back to day."""
    n = NightController(night_cfg(hold_s=0), dry_run=True)
    n.update(colourful(20), 0)
    assert n.mode == "night"
    for t in range(1, 10):
        assert n.update(ir_gray(200), t)[0] == "night"
    assert n.update(colourful(200), 20)[0] == "day"


def test_bright_grey_daylight_is_not_mistaken_for_ir():
    n = NightController(night_cfg(hold_s=0), dry_run=True)
    n.update(colourful(), 0)
    assert n.update(ir_gray(200), 1)[0] == "day"   # fog / overcast: grey but very bright
    assert n.update(ir_gray(110), 2)[0] == "night"  # typical IR-lit frame


def test_ir_led_follows_mode():
    n = NightController(night_cfg(hold_s=0, ir_led_pin=27), dry_run=True)
    assert not n.ir_led.is_active
    n.update(colourful(10), 1)
    assert n.ir_led.is_active
    n.update(colourful(200), 2)
    assert not n.ir_led.is_active


def test_forced_and_schedule_modes():
    assert NightController(night_cfg(mode="night"), dry_run=True).update(colourful(), 0)[0] == "night"
    import datetime as dt

    ts = dt.datetime(2026, 1, 1, 23, 0).timestamp()
    n = NightController(night_cfg(mode="schedule", schedule={"start": "18:30", "end": "06:00"}), dry_run=True)
    assert n.update(colourful(), ts)[0] == "night"
    ts = dt.datetime(2026, 1, 1, 12, 0).timestamp()
    n = NightController(night_cfg(mode="schedule", schedule={"start": "18:30", "end": "06:00"}), dry_run=True)
    assert n.update(colourful(), ts)[0] == "day"


def test_enhance_returns_grey_3ch_and_brightens_dark():
    n = NightController(night_cfg(enhance=True), dry_run=True)
    dark = (np.random.default_rng(0).random((240, 320, 3)) * 40).astype(np.uint8)
    out = n.enhance(dark)
    assert out.shape == dark.shape
    assert np.array_equal(out[..., 0], out[..., 1])
    assert out.mean() > dark.mean()


def test_motion_gate():
    m = MotionGate(copy.deepcopy(DEFAULTS["motion"]))
    bg = np.full((480, 640, 3), 90, np.uint8)
    assert m.update(bg)  # first frame
    for _ in range(5):
        assert not m.update(bg)
    moved = bg.copy()
    moved[200:300, 300:400] = 230
    assert m.update(moved)
    # global light change is accepted once, then background re-learned
    m.update(np.full((480, 640, 3), 250, np.uint8))
    assert not m.update(np.full((480, 640, 3), 250, np.uint8))


def det(label, conf, box):
    return Detection(*box, conf, 0, label)


def test_filters():
    f = copy.deepcopy(DEFAULTS["filter"])
    W, H = 1000, 1000
    dets = [det("deer", 0.5, (100, 600, 200, 800)), det("deer", 0.3, (100, 600, 200, 800)),
            det("bird", 0.9, (10, 10, 12, 12))]
    out = filter_detections(dets, (W, H), f, 0.35, {}, 0.0)
    assert [d.conf for d in out] == [0.5]  # low conf and tiny box dropped
    assert len(filter_detections(dets[:2], (W, H), f, 0.35, {}, -0.1)) == 2  # night offset
    assert filter_detections(dets[:1], (W, H), f, 0.35, {"deer": 0.6}, 0.0) == []
    f["zones"] = [[[0, 0], [1, 0], [1, 0.5], [0, 0.5]]]  # top half only; deer's feet are at y=0.8
    assert filter_detections(dets[:1], (W, H), f, 0.35, {}, 0.0) == []
    f["zones"], f["ignore_zones"] = [], [[[0, 0.5], [1, 0.5], [1, 1], [0, 1]]]
    assert filter_detections(dets[:1], (W, H), f, 0.35, {}, 0.0) == []
