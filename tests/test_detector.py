import numpy as np
import pytest

from animal_guard.detector import Detection, Detector, decode, letterbox


def test_letterbox_square_from_landscape():
    img = np.zeros((480, 640, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (416, 416))
    assert out.shape == (416, 416, 3)
    assert r == pytest.approx(416 / 640)
    assert px == 0 and py == (416 - 312) // 2


def test_letterbox_rect():
    img = np.zeros((960, 1280, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (320, 416))
    assert out.shape == (320, 416, 3)
    assert (px, py) == (0, 4)


def _raw_output(nc, boxes):
    """boxes: list of (cx, cy, w, h, cls, score) -> [4+nc, N] like Ultralytics raw export."""
    n = 50
    out = np.zeros((4 + nc, n), np.float32)
    out[:4] = 10
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[:4, i] = (cx, cy, w, h)
        out[4 + c, i] = s
    return out[None]


def test_decode_raw_with_nms():
    nc = 3
    out = _raw_output(nc, [(100, 100, 50, 50, 1, 0.9), (102, 101, 50, 50, 1, 0.8), (300, 300, 40, 40, 2, 0.7)])
    boxes, scores, classes = decode(out, nc, conf_thr=0.25, iou_thr=0.5)
    assert len(boxes) == 2
    assert classes.tolist() == [1, 2]
    np.testing.assert_allclose(boxes[0], [75, 75, 125, 125])


def test_decode_raw_classwise_vs_agnostic():
    nc = 3
    out = _raw_output(nc, [(100, 100, 50, 50, 0, 0.9), (100, 100, 50, 50, 1, 0.8)])
    assert len(decode(out, nc, 0.25, 0.5, agnostic=False)[0]) == 2
    assert len(decode(out, nc, 0.25, 0.5, agnostic=True)[0]) == 1


def test_decode_raw_transposed():
    nc = 3
    out = _raw_output(nc, [(100, 100, 50, 50, 1, 0.9)])[0].T  # [N, 4+nc]
    boxes, scores, classes = decode(out, nc, 0.25, 0.5)
    assert classes.tolist() == [1] and scores[0] == pytest.approx(0.9)
    # nc=2 transposed is shaped like an end2end output; the model metadata flag disambiguates
    out2 = _raw_output(2, [(100, 100, 50, 50, 1, 0.9)])[0].T
    assert decode(out2, 2, 0.25, 0.5, end2end=False)[2].tolist() == [1]


def test_decode_end2end():
    rows = np.zeros((300, 6), np.float32)
    rows[0] = (10, 20, 110, 220, 0.95, 4)
    rows[1] = (12, 21, 111, 221, 0.60, 4)  # near duplicate -> removed by the light NMS
    rows[2] = (300, 300, 350, 380, 0.50, 2)
    rows[3] = (0, 0, 5, 5, 0.10, 1)  # below threshold
    boxes, scores, classes = decode(rows[None], nc=19, conf_thr=0.25, iou_thr=0.5, end2end=True)
    assert classes.tolist() == [4, 2]
    np.testing.assert_allclose(boxes[0], [10, 20, 110, 220])


def test_decode_empty():
    boxes, scores, classes = decode(np.zeros((1, 7, 100), np.float32), 3, 0.25, 0.5)
    assert len(boxes) == 0


class FakeBackend:
    def __init__(self, out, input_hw=(416, 416), end2end=False):
        self.out, self.input_hw, self.end2end = out, input_hw, end2end
        self.names = ["a", "b", "c"]
        self.last_input = None

    def __call__(self, img):
        self.last_input = img
        return self.out


def make_detector(backend):
    d = Detector.__new__(Detector)
    d.backend, d.names, d.input_hw = backend, backend.names, backend.input_hw
    d.conf, d.iou, d.agnostic, d.max_det, d.last_ms = 0.25, 0.5, False, 100, 0.0
    return d


def test_detector_maps_back_to_frame_coordinates():
    # 640x480 frame -> 416x416: scale 0.65, pad_y 52. A box centred in model space.
    out = _raw_output(3, [(208, 208, 104, 78, 2, 0.9)])
    det = make_detector(FakeBackend(out))
    dets = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert len(dets) == 1 and isinstance(dets[0], Detection)
    d = dets[0]
    assert d.label == "c"
    assert d.x1 == pytest.approx((156 - 0) / 0.65, abs=1)
    assert d.y1 == pytest.approx((169 - 52) / 0.65, abs=1)
    assert d.x2 == pytest.approx(260 / 0.65, abs=1)
    assert d.y2 == pytest.approx((247 - 52) / 0.65, abs=1)


def test_detector_clips_to_frame():
    out = _raw_output(3, [(5, 60, 40, 40, 0, 0.9)])
    det = make_detector(FakeBackend(out))
    d = det.detect(np.zeros((480, 640, 3), np.uint8))[0]
    assert d.x1 == 0 and d.y1 >= 0


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Detector(tmp_path / "nope_ncnn_model")
