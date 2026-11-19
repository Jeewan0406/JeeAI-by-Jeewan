"""Day / night detection, IR illuminator control and night-frame enhancement.

How night vision works in this project
--------------------------------------
* Hardware: a NoIR camera (no infrared-blocking filter) plus an 850 nm IR
  illuminator. Animals cannot see 850 nm light (a faint red glow at most), the
  camera can. Without IR light no camera sees anything in real darkness.
* Day/night decision: an IR-lit scene is monochrome (all colour channels equal).
  So "dark OR colourless" = night, "bright AND coloured" = day. This stays stable
  when our own IR lamp switches on (brightness rises, but colour does not).
* Input: grey frames at night, matching the IR-style images the model was trained with.
  Optional enhancement (night.enhance): CLAHE (local contrast) + gamma on the luminance.
  It is off by default: on synthetic IR test frames it lowered recall slightly (0.73 -> 0.70),
  because the model already learned dark, low-contrast IR images.
"""

from __future__ import annotations

import datetime as dt
import logging

import cv2
import numpy as np

from animal_guard.gpio import make_output

log = logging.getLogger(__name__)


def frame_stats(frame: np.ndarray) -> tuple[float, float]:
    """(mean brightness 0-255, mean saturation 0-255) on a small copy of the frame."""
    small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 2].mean()), float(hsv[..., 1].mean())


def _in_window(now: dt.time, start: dt.time, end: dt.time) -> bool:
    return start <= now < end if start <= end else (now >= start or now < end)


class NightController:
    def __init__(self, cfg: dict, dry_run: bool = False):
        self.cfg = cfg
        self.mode = "night" if cfg["mode"] == "night" else "day"
        self.last_switch = -1e9
        self.brightness = self.saturation = 0.0
        self.ir_led = (make_output(cfg["ir_led_pin"], cfg["ir_led_active_high"], "IR illuminator", dry_run)
                       if cfg.get("ir_led_pin") is not None else None)
        self.ircut = (make_output(cfg["ircut_pin"], True, "IR-cut filter", dry_run)
                      if cfg.get("ircut_pin") is not None else None)
        self._apply_hardware()
        self._clahe = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(8, 8))
        self._gamma_lut = {}

    # ------------------------------------------------------------------ decision
    def update(self, frame: np.ndarray, now: float) -> tuple[str, bool]:
        """Returns (mode, changed)."""
        self.brightness, self.saturation = frame_stats(frame)
        c = self.cfg
        if c["mode"] in ("day", "night"):
            want = c["mode"]
        elif c["mode"] == "schedule":
            s, e = (dt.time.fromisoformat(c["schedule"][k]) for k in ("start", "end"))
            want = "night" if _in_window(dt.datetime.fromtimestamp(now).time(), s, e) else "day"
        else:
            # colourless = IR-lit. Very bright colourless frames are fog/overcast daylight, not IR.
            colourless = self.saturation < c["ir_saturation"] and self.brightness < c["ir_max_brightness"]
            if self.mode == "day":
                want = "night" if (self.brightness < c["dark_level"] or colourless) else "day"
            else:
                bright_colour = self.brightness > c["bright_level"] and self.saturation > 1.5 * c["ir_saturation"]
                want = "day" if bright_colour else "night"
        if want != self.mode and (now - self.last_switch >= c["hold_s"] or self.last_switch < 0):
            log.info("switching to %s (brightness %.0f, saturation %.0f)", want, self.brightness, self.saturation)
            self.mode, self.last_switch = want, now
            self._apply_hardware()
            return self.mode, True
        if self.last_switch < 0:
            self.last_switch = now
        return self.mode, False

    @property
    def is_night(self) -> bool:
        return self.mode == "night"

    def _apply_hardware(self):
        night = self.mode == "night"
        if self.ir_led:
            self.ir_led.on() if night else self.ir_led.off()
        if self.ircut:  # filter IN by day (true colours), OUT at night (let IR through)
            day_high = bool(self.cfg["ircut_day_high"])
            pin_high = (not day_high) if night else day_high
            if pin_high:
                self.ircut.on()
            else:
                self.ircut.off()

    def close(self):
        for o in (self.ir_led, self.ircut):
            if o:
                o.close()

    # ------------------------------------------------------------------ enhancement
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """Night pre-processing. Cheap (~2-4 ms for 1280x960 on a Pi 4 after resize in detector)."""
        if not self.cfg["enhance"] and not self.cfg["grayscale"]:
            return frame
        if self.cfg["grayscale"]:
            y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            y = ycc[..., 0]
        if self.cfg["enhance"]:
            mean = float(y.mean())
            if mean < 70:  # lift very dark frames before local contrast
                g = 0.5 if mean < 35 else 0.7
                lut = self._gamma_lut.get(g)
                if lut is None:
                    lut = self._gamma_lut[g] = np.array([((i / 255.0) ** g) * 255 for i in range(256)], np.uint8)
                y = cv2.LUT(y, lut)
            y = self._clahe.apply(y)
        if self.cfg["grayscale"]:
            return cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
        ycc[..., 0] = y
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
