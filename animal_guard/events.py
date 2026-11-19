"""Event log (CSV), alarm snapshots, and frame capture for re-training."""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from animal_guard.detector import Detection

log = logging.getLogger(__name__)

RED, GREEN, YELLOW = (0, 0, 255), (0, 200, 0), (0, 220, 255)


def draw(frame: np.ndarray, dets: list[Detection], deter: set[str], status: str = "") -> np.ndarray:
    out = frame.copy()
    t = max(1, round(min(out.shape[:2]) / 400))
    for d in dets:
        color = RED if d.label in deter else GREEN
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, color, 2 * t)
        text = f"{d.label} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, t)
        y = max(p1[1], th + 4)
        cv2.rectangle(out, (p1[0], y - th - 4), (p1[0] + tw + 4, y), color, -1)
        cv2.putText(out, text, (p1[0] + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (255, 255, 255), t)
    if status:
        cv2.putText(out, status, (8, 22 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, YELLOW, t)
    return out


def _prune(folder: Path, keep: int, pattern: str = "*.jpg") -> None:
    files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
    for p in files[: max(0, len(files) - keep)]:
        p.unlink(missing_ok=True)
        p.with_suffix(".txt").unlink(missing_ok=True)


class EventLogger:
    FIELDS = ["time", "event", "label", "conf", "mode", "x1", "y1", "x2", "y2", "action", "snapshot"]

    def __init__(self, cfg: dict, base: Path):
        self.cfg = cfg
        self.dir = base / cfg["dir"] if not Path(cfg["dir"]).is_absolute() else Path(cfg["dir"])
        (self.dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "events.csv"
        new = not self.csv_path.exists()
        self._f = open(self.csv_path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        if new:
            self._w.writeheader()
        self._last: dict[str, float] = {}
        self._n_snap = 0

    def log(self, event: str, det: Detection | None, mode: str, now: float, action: str = "",
            snapshot: str = "", force: bool = False) -> None:
        key = f"{event}:{det.label if det else ''}"
        if not force and now - self._last.get(key, float("-inf")) < self.cfg["log_every_s"]:
            return
        self._last[key] = now
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), "event": event, "mode": mode,
               "action": action, "snapshot": snapshot}
        if det:
            row.update(label=det.label, conf=f"{det.conf:.3f}", x1=int(det.x1), y1=int(det.y1),
                       x2=int(det.x2), y2=int(det.y2))
        self._w.writerow(row)
        self._f.flush()

    def snapshot(self, frame: np.ndarray, dets: list[Detection], deter: set[str], label: str, now: float) -> str:
        if not self.cfg["save_snapshots"]:
            return ""
        name = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{label}.jpg"
        path = self.dir / "snapshots" / name
        cv2.imwrite(str(path), draw(frame, dets, deter, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        self._n_snap += 1
        if self._n_snap % 50 == 0:
            _prune(self.dir / "snapshots", self.cfg["max_snapshots"])
        return str(path)

    def close(self):
        self._f.close()


class FrameCollector:
    """Saves raw frames + model pre-labels (YOLO txt) from YOUR camera.

    Review/correct them in a labelling tool (CVAT, Label Studio, Roboflow) and add
    them to the training set: this is the single best way to improve accuracy at
    your site, especially at night.
    """

    def __init__(self, cfg: dict, base: Path, names: list[str]):
        self.cfg = cfg
        self.enabled = bool(cfg["enabled"])
        self.dir = base / cfg["dir"] if not Path(cfg["dir"]).is_absolute() else Path(cfg["dir"])
        self.names = names
        self._last = 0.0
        self._n = 0
        if self.enabled:
            (self.dir / "images").mkdir(parents=True, exist_ok=True)
            (self.dir / "labels").mkdir(parents=True, exist_ok=True)
            (self.dir / "classes.txt").write_text("\n".join(names) + "\n")

    def maybe_save(self, frame: np.ndarray, dets: list[Detection], motion: bool, mode: str, now: float) -> None:
        if not self.enabled or now - self._last < self.cfg["every_s"]:
            return
        interesting = [d for d in dets if d.conf >= self.cfg["min_conf"]]
        if not interesting and not motion:
            return
        self._last = now
        stem = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{mode}"
        cv2.imwrite(str(self.dir / "images" / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        H, W = frame.shape[:2]
        lines = [f"{d.cls} {(d.x1 + d.x2) / 2 / W:.6f} {(d.y1 + d.y2) / 2 / H:.6f} "
                 f"{(d.x2 - d.x1) / W:.6f} {(d.y2 - d.y1) / H:.6f}" for d in interesting]
        (self.dir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        self._n += 1
        if self._n % 100 == 0:
            _prune(self.dir / "images", self.cfg["max_files"])
