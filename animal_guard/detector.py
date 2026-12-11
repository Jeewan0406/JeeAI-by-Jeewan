"""Light-weight YOLO detector for the Raspberry Pi (no PyTorch / Ultralytics needed).

Backends:
  * ncnn         - fastest on Raspberry Pi 4 ARM CPUs (default). Model = folder with
                   model.ncnn.param / model.ncnn.bin / metadata.yaml (Ultralytics export).
  * onnxruntime  - portable fallback. Model = *.onnx (Ultralytics export).

Both raw YOLO heads ([4 + nc, anchors], needs NMS) and NMS-free end-to-end
heads ([max_det, 6] = x1 y1 x2 y2 score class) are understood.
"""

from __future__ import annotations

import ast
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int
    label: str

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, self.y2)


# --------------------------------------------------------------------------- pre / post
def letterbox(img: np.ndarray, new_hw: tuple[int, int], color: int = 114):
    """Resize keeping aspect ratio and pad to new_hw. Returns (img, scale, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    nh, nw = new_hw
    r = min(nh / h, nw / w)
    rw, rh = int(round(w * r)), int(round(h * r))
    if (rw, rh) != (w, h):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (nw - rw) / 2, (nh - rh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if top or bottom or left or right:
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color,) * 3)
    return img, r, (left, top)


def fit_report(frame_hw: tuple[int, int], input_hw: tuple[int, int]) -> tuple[float, float]:
    """How a camera frame sits in the model input after letterboxing.

    Returns (waste, width_fraction): the share of the model input that is grey padding, and how much of the
    model width the frame fills. A square model on a 16:9 camera wastes 0.44; a 16:9 frame on a 4:3 model
    wastes 0.30; a 4:3 frame on a 16:9 model fills only 0.8 of the width (animals look 20% smaller)."""
    (h, w), (nh, nw) = frame_hw, input_hw
    r = min(nh / h, nw / w)
    return 1 - (r * h * r * w) / (nh * nw), r * w / nw


def _nms(boxes_xyxy: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float,
         agnostic: bool) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return np.zeros(0, dtype=int)
    xywh = boxes_xyxy.copy()
    xywh[:, 2:] -= xywh[:, :2]
    if not agnostic:  # offset boxes per class so one NMS call does class-wise NMS
        off = classes.astype(np.float32)[:, None] * 8192.0
        xywh[:, :2] += off
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, iou)
    return np.array(idx, dtype=int).reshape(-1)


def decode(out: np.ndarray, nc: int, conf_thr: float, iou_thr: float, end2end: bool | None = None,
           agnostic: bool = False, max_det: int = 100):
    """Model output -> (boxes_xyxy [N,4] in model-input pixels, scores [N], classes [N])."""
    out = np.asarray(out, dtype=np.float32)
    while out.ndim > 2 and out.shape[0] == 1:
        out = out[0]
    if end2end is None:
        end2end = out.ndim == 2 and out.shape[-1] == 6 and out.shape[0] != 4 + nc
    if end2end:
        out = out.reshape(-1, 6)
        keep = out[:, 4] >= conf_thr
        out = out[keep]
        boxes, scores, classes = out[:, :4], out[:, 4], out[:, 5].astype(int)
        if len(out):  # NMS-free heads still emit the odd near-duplicate; a light NMS is ~free here
            k = _nms(boxes, scores, classes, max(iou_thr, 0.6), agnostic)
            boxes, scores, classes = boxes[k], scores[k], classes[k]
        order = np.argsort(-scores)[:max_det]
        return boxes[order], scores[order], classes[order]

    if out.shape[0] != 4 + nc and out.shape[1] == 4 + nc:
        out = out.T
    if out.shape[0] != 4 + nc:
        raise ValueError(f"unexpected output shape {out.shape} for {nc} classes")
    cls_scores = out[4:]
    classes = cls_scores.argmax(0)
    scores = cls_scores[classes, np.arange(cls_scores.shape[1])]
    keep = scores >= conf_thr
    if not keep.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    cx, cy, w, h = out[:4, keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    scores, classes = scores[keep], classes[keep]
    k = _nms(boxes, scores, classes, iou_thr, agnostic)[:max_det]
    return boxes[k], scores[k], classes[k]


# --------------------------------------------------------------------------- backends
def _parse_names(v) -> list[str]:
    if isinstance(v, str):
        v = ast.literal_eval(v)
    if isinstance(v, dict):
        return [str(v[k]) for k in sorted(v, key=int)]
    return [str(x) for x in v]


class NcnnBackend:
    def __init__(self, model_dir: Path, threads: int, openmp_blocktime: int = 0):
        import ncnn  # pip install ncnn
        import yaml

        model_dir = Path(model_dir)
        meta = yaml.safe_load((model_dir / "metadata.yaml").read_text())
        self.names = _parse_names(meta["names"])
        imgsz = meta.get("imgsz", [640, 640])
        self.input_hw = (int(imgsz[0]), int(imgsz[1])) if isinstance(imgsz, (list, tuple)) else (int(imgsz),) * 2
        self.end2end = bool(meta.get("end2end", False))
        self._ncnn = ncnn
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False  # no usable GPU on a Pi 4
        self.net.opt.num_threads = threads
        # 0 = worker threads sleep immediately instead of spinning; keeps the camera /
        # motion threads responsive on a 4-core Pi and avoids contention slow-downs.
        self.net.opt.openmp_blocktime = openmp_blocktime
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = False
        self.net.load_param(str(model_dir / "model.ncnn.param"))
        self.net.load_model(str(model_dir / "model.ncnn.bin"))
        self._norm = [1 / 255.0] * 3

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        ncnn = self._ncnn
        h, w = img_bgr.shape[:2]
        mat = ncnn.Mat.from_pixels(img_bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, w, h)
        mat.substract_mean_normalize([], self._norm)
        with self.net.create_extractor() as ex:
            ex.input("in0", mat)
            _, out = ex.extract("out0")
        return np.array(out)


class OnnxBackend:
    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names = _parse_names(meta["names"])
        self.input_hw = tuple(int(x) for x in ast.literal_eval(meta.get("imgsz", "[640, 640]")))
        self.end2end = str(meta.get("end2end", "False")) == "True"
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        x = cv2.dnn.blobFromImage(img_bgr, 1 / 255.0, swapRB=True)  # NCHW float32 RGB
        return self.sess.run(None, {self.inp: x})[0]


# --------------------------------------------------------------------------- detector
class Detector:
    def __init__(self, model: str | os.PathLike, conf: float = 0.25, iou: float = 0.5, threads: int = 4,
                 backend: str = "auto", agnostic_nms: bool = False, max_det: int = 100,
                 openmp_blocktime: int = 0):
        path = Path(model)
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        if backend == "auto":
            backend = "onnx" if path.suffix == ".onnx" else "ncnn"
        self.backend = (NcnnBackend(path, threads, openmp_blocktime) if backend == "ncnn"
                        else OnnxBackend(path, threads))
        self.names = self.backend.names
        self.input_hw = self.backend.input_hw
        self.conf, self.iou, self.agnostic, self.max_det = conf, iou, agnostic_nms, max_det
        self.last_ms = 0.0

    def detect(self, frame_bgr: np.ndarray, conf: float | None = None) -> list[Detection]:
        t0 = time.perf_counter()
        img, r, (px, py) = letterbox(frame_bgr, self.input_hw)
        out = self.backend(img)
        boxes, scores, classes = decode(out, len(self.names), self.conf if conf is None else conf, self.iou,
                                        self.backend.end2end, self.agnostic, self.max_det)
        H, W = frame_bgr.shape[:2]
        dets = []
        for (x1, y1, x2, y2), s, c in zip(boxes, scores, classes):
            x1, x2 = np.clip([(x1 - px) / r, (x2 - px) / r], 0, W)
            y1, y2 = np.clip([(y1 - py) / r, (y2 - py) / r], 0, H)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            c = int(c)
            dets.append(Detection(float(x1), float(y1), float(x2), float(y2), float(s), c,
                                  self.names[c] if c < len(self.names) else str(c)))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets
