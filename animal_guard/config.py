"""Runtime configuration: built-in defaults, overridden by a YAML file (configs/guard.yaml)."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

DEFAULTS: dict = {
    "model": {
        "path": "models/animals/animals_ncnn_model",  # NCNN folder or .onnx file
        "backend": "auto",          # auto | ncnn | onnx
        "threads": 4,               # Pi 4 has 4 cores
        "conf": 0.35,               # default minimum confidence
        "class_conf": {},           # per-class overrides, e.g. {person: 0.45, bird: 0.4}
        "iou": 0.5,
        "max_fps": 0,               # 0 = as fast as possible; configs/guard.yaml uses 6 (saves heat and CPU)
        "agnostic_nms": False,      # False keeps e.g. 'leopard' even if 'cat' overlaps (safer for deterrence)
    },
    "camera": {
        "source": "picamera2",      # picamera2 | usb index (0) | rtsp/http url | video file | image folder
        "width": 640,               # 640x360 for 16:9 cameras (Camera Module 3), 640x480 for 4:3 (Module 2, HQ).
        "height": 360,              # The model sees 320 px width anyway; the camera ISP scales for free.
        "fps": 15,
        "hflip": False,
        "vflip": False,
        "night_max_exposure_ms": 120,  # allow long exposures at night (picamera2 only)
        "focus_distance_m": 10,     # Camera Module 3: fixed focus distance; null = continuous autofocus
    },
    "night": {
        "mode": "auto",             # auto | schedule | day | night
        "dark_level": 45,           # mean brightness (0-255) below which it is night
        "bright_level": 90,         # brightness above which (with colour present) it is day again
        "ir_saturation": 14,        # mean saturation below this = monochrome = IR-lit scene = night
        "ir_max_brightness": 150,   # ... but only if darker than this (bright + grey = fog / overcast day)
        "hold_s": 20,               # minimum time between day/night switches
        "schedule": {"start": "18:30", "end": "06:00"},
        "enhance": False,           # CLAHE + gamma on night frames. Off: measured slightly worse (see README §5)
        "clahe_clip": 2.0,
        "grayscale": True,          # feed grey frames at night (matches IR training images)
        "day_grayscale": False,     # also feed grey frames by day (NoIR camera without IR-cut = pink colours)
        "conf_offset": -0.05,       # night frames score lower; relax thresholds a little
        "ir_led_pin": None,         # BCM pin driving the IR illuminator (via MOSFET/relay), or null
        "ir_led_active_high": True,
        "ircut_pin": None,          # BCM pin of a switchable IR-cut filter, or null
        "ircut_day_high": True,     # pin level that puts the IR-cut filter in (day)
    },
    "motion": {
        "enabled": True,            # skip the detector while nothing moves (saves CPU, heat, power)
        "width": 160,
        "threshold": 25,
        "night_threshold": 35,      # IR frames are noisier
        "min_area": 0.002,          # fraction of the frame that must change
        "idle_interval_s": 2.0,     # still run the detector this often without motion
        "active_hold_s": 15.0,      # keep detecting every frame this long after motion/detections
    },
    "filter": {
        "min_box_area": 0.0004,     # ignore boxes smaller than this fraction of the frame
        "zones": [],                # polygons [[x,y],...] (0-1); if set, only boxes whose feet are inside count
        "ignore_zones": [],         # polygons to ignore (road, neighbour's yard ...)
    },
    "confirm": {
        "min_hits": 2,              # a class must be seen in >= min_hits ...
        "window": 4,                # ... of the last `window` detector runs
        "max_age_s": 4.0,           # ... within this many seconds
    },
    "deterrent": {
        "classes": ["bear", "deer", "porcupine", "elephant", "tiger", "leopard", "fox", "monkey"],
        "duration_s": 10,           # sound length per trigger (extended while the animal stays)
        "max_continuous_s": 60,     # hard stop, then cooldown
        "cooldown_s": 20,           # quiet time after an alarm
        "max_per_hour": 30,         # protects neighbours and hardware
        "suppress_if_person": False,  # don't sound while a person is also in view
        "outputs": [
            {"type": "gpio", "pin": 17, "active_high": True, "pattern": "steady"},
            {"type": "audio", "files": ["sounds/siren.wav", "sounds/alarm_pulse.wav"], "player": "aplay -q"},
        ],
    },
    "events": {
        "dir": "events",
        "save_snapshots": True,     # annotated JPEG on each alarm
        "max_snapshots": 2000,
        "log_every_s": 5,           # per-class rate limit for detection log lines
    },
    "capture": {                    # collect frames from YOUR camera to improve the model later
        "enabled": False,
        "dir": "capture",
        "every_s": 30,
        "min_conf": 0.15,
        "max_files": 5000,
    },
    "stream": {                     # MJPEG preview at http://<pi>:8080/ (for aiming the camera)
        "enabled": False,
        "host": "0.0.0.0",
        "port": 8080,
        "user": "",
        "password": "",
        "fps": 5,
        "width": 960,
    },
    "log_level": "INFO",
}


def deep_merge(base: dict, override: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if k not in base:
            log.warning("unknown config key: %s%s", path, k)
            out[k] = v
        elif isinstance(base[k], dict) and isinstance(v, dict) and k not in ("class_conf",):
            out[k] = deep_merge(base[k], v, f"{path}{k}.")
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None) -> dict:
    user = {}
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config not found: {p}")
        user = yaml.safe_load(p.read_text()) or {}
    cfg = deep_merge(DEFAULTS, user)
    base = Path(path).resolve().parent if path else Path.cwd()
    if base.name == "configs":  # configs/guard.yaml -> paths relative to the project root
        base = base.parent
    cfg["_base_dir"] = str(base)  # relative paths in the config are relative to the project root
    return cfg


def resolve_path(cfg: dict, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(cfg.get("_base_dir", ".")) / p
