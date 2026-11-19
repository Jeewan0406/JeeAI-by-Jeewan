"""GPIO outputs via gpiozero (Raspberry Pi OS ships it with the lgpio backend).

Falls back to a logging stub when not on a Pi or in --dry-run mode, so the
whole system can be tested on a laptop.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


class FakeOutput:
    def __init__(self, pin: int, name: str = ""):
        self.pin, self.name, self.is_active = pin, name, False

    def on(self):
        if not self.is_active:
            log.info("[dry-run] GPIO%s (%s) ON", self.pin, self.name)
        self.is_active = True

    def off(self):
        if self.is_active:
            log.info("[dry-run] GPIO%s (%s) OFF", self.pin, self.name)
        self.is_active = False

    def blink(self, on_time: float = 0.5, off_time: float = 0.5):
        log.info("[dry-run] GPIO%s (%s) BLINK %.1f/%.1f s", self.pin, self.name, on_time, off_time)
        self.is_active = True

    def close(self):
        self.off()


def make_output(pin: int, active_high: bool = True, name: str = "", dry_run: bool = False):
    if dry_run:
        return FakeOutput(pin, name)
    try:
        from gpiozero import DigitalOutputDevice

        return DigitalOutputDevice(pin, active_high=active_high, initial_value=False)
    except Exception as e:  # noqa: BLE001 - not a Pi, no permission, pin busy ...
        log.warning("GPIO%s (%s) unavailable (%s); using a stub", pin, name, e)
        return FakeOutput(pin, name)
