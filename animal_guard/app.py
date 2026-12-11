"""Main loop: camera -> day/night -> motion gate -> detector -> filters -> confirmation -> deterrent."""

from __future__ import annotations

import logging
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from animal_guard.camera import FrameSource, open_source
from animal_guard.config import resolve_path
from animal_guard.confirm import TemporalConfirmer
from animal_guard.detector import Detection, Detector, fit_report
from animal_guard.deterrent import Deterrent, build_outputs
from animal_guard.events import EventLogger, FrameCollector, draw
from animal_guard.lowlight import NightController
from animal_guard.motion import MotionGate

log = logging.getLogger("animal_guard")


def _inside(poly: list, x: float, y: float) -> bool:
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0


def filter_detections(dets: list[Detection], frame_wh: tuple[int, int], fcfg: dict, default_conf: float,
                      class_conf: dict, offset: float = 0.0) -> list[Detection]:
    W, H = frame_wh
    out = []
    for d in dets:
        if d.conf < class_conf.get(d.label, default_conf) + offset:
            continue
        if d.area / float(W * H) < fcfg["min_box_area"]:
            continue
        fx, fy = d.bottom_center[0] / W, d.bottom_center[1] / H
        if fcfg["zones"] and not any(_inside(z, fx, fy) for z in fcfg["zones"]):
            continue
        if any(_inside(z, fx, fy) for z in fcfg["ignore_zones"]):
            continue
        out.append(d)
    return out


def cpu_temp() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def rss_mb() -> float | None:
    """Memory this program holds in RAM (Linux). A Pi 4 with 4 GB should show well under 300 MB."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return None


class AnimalGuard:
    def __init__(self, cfg: dict, source: str | None = None, dry_run: bool = False, show: bool = False,
                 save_dir: str | None = None):
        self.cfg = cfg
        self.base = Path(cfg.get("_base_dir", "."))
        m = cfg["model"]
        self.detector = Detector(resolve_path(cfg, m["path"]), conf=0.05, iou=m["iou"], threads=m["threads"],
                                 backend=m["backend"], agnostic_nms=m["agnostic_nms"])
        unknown = set(cfg["deterrent"]["classes"]) - set(self.detector.names)
        if unknown:
            log.warning("deterrent classes not in the model: %s (model has %s)", unknown, self.detector.names)
        self.class_conf = dict(m["class_conf"])
        self.default_conf = float(m["conf"])
        self.min_conf = min([self.default_conf, *self.class_conf.values()]) + min(0.0, cfg["night"]["conf_offset"])
        max_fps = float(m.get("max_fps", 0) or 0)
        self.min_gap = 1.0 / max_fps if max_fps > 0 else 0.0  # shortest time between two detector runs
        self._fit_checked = False
        self.night = NightController(cfg["night"], dry_run)
        self.motion = MotionGate(cfg["motion"])
        c = cfg["confirm"]
        self.confirmer = TemporalConfirmer(c["min_hits"], c["window"], c["max_age_s"])
        self.deterrent = Deterrent(cfg["deterrent"], build_outputs(cfg["deterrent"]["outputs"], self.base, dry_run))
        self.events = EventLogger(cfg["events"], self.base)
        self.collector = FrameCollector(cfg["capture"], self.base, self.detector.names)
        self.stream = None
        if cfg["stream"]["enabled"]:
            from animal_guard.stream import MjpegServer
            self.stream = MjpegServer(cfg["stream"])
        self.source_override = source
        self._source: FrameSource | None = None
        self.show = show
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = threading.Event()
        self.last_detect = -1e9
        self.active_until = 0.0
        self.stats = {"frames": 0, "detector_runs": 0, "alarms": 0, "infer_ms": 0.0}
        self.alarm_log: list[tuple[float, str, str]] = []

    # ------------------------------------------------------------------ one frame
    def process(self, frame: np.ndarray, now: float) -> tuple[list[Detection], set[str], str]:
        """Run the pipeline on one frame. Returns (detections, confirmed labels, alarm action)."""
        mode, changed = self.night.update(frame, now)
        night = mode == "night"
        if changed:
            self.motion.reset()
            self.confirmer.reset()
            if self._source is not None:
                self._source.set_night(night)
        moved = self.motion.update(frame, night) if self.cfg["motion"]["enabled"] else True
        mcfg = self.cfg["motion"]
        if moved:
            self.active_until = now + mcfg["active_hold_s"]
        run = (not mcfg["enabled"]) or moved or now < self.active_until or \
            now - self.last_detect >= mcfg["idle_interval_s"]
        if run and now - self.last_detect < self.min_gap:
            run = False  # max_fps: a Pi 4 that runs the detector flat out all night gets hot and throttles

        dets: list[Detection] = []
        confirmed: set[str] = set()
        action = ""
        if run:
            if night:
                inp = self.night.enhance(frame)
            elif self.cfg["night"]["day_grayscale"]:
                inp = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            else:
                inp = frame
            raw = self.detector.detect(inp, conf=max(0.05, self.min_conf))
            self.last_detect = now
            self.stats["detector_runs"] += 1
            self.stats["infer_ms"] += self.detector.last_ms
            offset = self.cfg["night"]["conf_offset"] if night else 0.0
            dets = filter_detections(raw, (frame.shape[1], frame.shape[0]), self.cfg["filter"],
                                     self.default_conf, self.class_conf, offset)
            if dets:
                self.active_until = now + mcfg["active_hold_s"]
            confirmed = self.confirmer.update({d.label for d in dets}, now)
            action = self._handle(frame, dets, confirmed, mode, now)
            self.collector.maybe_save(frame, raw, moved, mode, now)
        self.deterrent.update(now)
        return dets, confirmed, action

    def _handle(self, frame, dets, confirmed, mode, now) -> str:
        for d in dets:
            if d.label in confirmed:
                self.events.log("detection", d, mode, now)
        threats = sorted((d for d in dets if d.label in confirmed and self.deterrent.is_deterrent(d.label)),
                         key=lambda d: -d.conf)
        if not threats:
            return ""
        best = threats[0]
        if self.cfg["deterrent"]["suppress_if_person"] and "person" in confirmed:
            self.events.log("suppressed_person_present", best, mode, now)
            return "suppressed"
        snap = ""
        if self.deterrent.can_start(now):
            snap = self.events.snapshot(frame, dets, self.deterrent.classes, best.label, now)
        action = self.deterrent.trigger(best.label, best.conf, now, snap)
        if action == "started":
            self.stats["alarms"] += 1
            self.alarm_log.append((now, best.label, mode))
            self.events.log("alarm", best, mode, now, action, snap, force=True)
        return action

    # ------------------------------------------------------------------ loop
    def run(self, max_frames: int | None = None) -> dict:
        self._source = open_source(self.cfg["camera"], self.source_override)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: self.stop_event.set())
            except ValueError:  # not in main thread (tests)
                pass
        log.info("model %s | input %s | %d classes | deterrent: %s", self.cfg["model"]["path"],
                 self.detector.input_hw, len(self.detector.names), sorted(self.deterrent.classes))
        last_report = time.time()
        try:
            while not self.stop_event.is_set():
                frame, ts = self._source.read()
                if frame is None:
                    if self._source.finished:
                        break
                    continue
                if not self._fit_checked:
                    self._check_fit(frame)
                now = ts if not self._source.live else time.time()
                dets, confirmed, action = self.process(frame, now)
                self.stats["frames"] += 1
                if self.show or self.save_dir or self.stream:
                    status = f"{self.night.mode} b={self.night.brightness:.0f} s={self.night.saturation:.0f}"
                    if self.deterrent.active:
                        status += f" ALARM:{self.deterrent.label}"
                    vis = draw(self.night.enhance(frame) if self.night.is_night else frame, dets,
                               self.deterrent.classes, status)
                    if self.stream:
                        self.stream.push(vis)
                    if self.save_dir:
                        name = getattr(self._source, "current_name", f"{self.stats['frames']:06d}.jpg")
                        cv2.imwrite(str(self.save_dir / name), vis)
                    if self.show:
                        cv2.imshow("animal-guard", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                if time.time() - last_report > 60:
                    last_report = time.time()
                    self._report()
                if max_frames and self.stats["frames"] >= max_frames:
                    break
        finally:
            self.close()
        self._report()
        return self.stats

    def _check_fit(self, frame: np.ndarray) -> None:
        """Warn once if the model input is shaped differently from the camera frame (wasted work or range)."""
        if self._fit_checked:
            return
        self._fit_checked = True
        waste, width = fit_report(frame.shape[:2], self.detector.input_hw)
        problems = []
        if waste > 0.2:
            problems.append(f"{waste * 100:.0f}% of the model's work is spent on grey padding")
        if width < 0.85:
            problems.append(f"animals appear {100 - width * 100:.0f}% smaller than they could")
        if problems:
            h, w = frame.shape[:2]
            ih, iw = self.detector.input_hw
            log.warning("camera frames are %dx%d but the model input is %dx%d: %s. Use a model shaped like the "
                        "camera (python -m training.export --pi): models/animals/animals_ncnn_model for 16:9 "
                        "cameras, animals_ncnn_model_4x3 for 4:3.", w, h, iw, ih, " and ".join(problems))

    def _report(self):
        runs = max(1, self.stats["detector_runs"])
        t, mem = cpu_temp(), rss_mb()
        log.info("frames=%d detector_runs=%d avg_infer=%.0fms alarms=%d mode=%s%s%s", self.stats["frames"],
                 self.stats["detector_runs"], self.stats["infer_ms"] / runs, self.stats["alarms"], self.night.mode,
                 f" cpu={t:.0f}C" if t else "", f" ram={mem:.0f}MB" if mem else "")
        if t and t > 80:
            log.warning("CPU is throttling hot (%.0f C): add a heatsink/fan or lower model.threads", t)

    def close(self):
        self.deterrent.close()  # always silence outputs, even on crash
        self.night.close()
        self.events.close()
        if self._source is not None:
            self._source.stop()
        if self.stream:
            self.stream.close()
        if self.show:
            cv2.destroyAllWindows()
