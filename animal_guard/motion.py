"""Cheap motion gate: only wake the (expensive) detector when something moves.

Works on a 160 px wide grey thumbnail with a running-average background, so it
costs well under 1 ms per frame on a Pi 4.
"""

from __future__ import annotations

import cv2
import numpy as np


class MotionGate:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.bg: np.ndarray | None = None
        self.last_fraction = 0.0

    def reset(self):
        self.bg = None

    def update(self, frame: np.ndarray, night: bool = False) -> bool:
        w = int(self.cfg["width"])
        h = max(1, round(frame.shape[0] * w / frame.shape[1]))
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.bg is None or self.bg.shape != gray.shape:
            self.bg = gray.astype(np.float32)
            self.last_fraction = 0.0
            return True  # first frame: look at it
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.bg))
        thr = self.cfg["night_threshold"] if night else self.cfg["threshold"]
        mask = (diff > thr).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop sensor noise / rain
        frac = float(mask.mean())
        self.last_fraction = frac
        cv2.accumulateWeighted(gray, self.bg, 0.05)
        if frac > 0.6:  # whole scene changed (lights, IR switch, camera bump): re-learn background
            self.bg = gray.astype(np.float32)
        return frac >= self.cfg["min_area"]
