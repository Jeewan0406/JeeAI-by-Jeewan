"""Deterrent outputs: loud sound via a relay/siren on a GPIO pin, audio files, notification commands.

Alarm logic
-----------
* `trigger()` is called on every detector run that has a confirmed deterrent animal.
* The first call starts all outputs for `duration_s`. Further calls while the animal
  stays in view extend the alarm, but never beyond `max_continuous_s`.
* After an alarm ends there is a `cooldown_s` quiet period, and at most
  `max_per_hour` alarms are started per hour (neighbours, habituation, hardware).
* Each output may list `classes:` to react only to some animals (e.g. a bee-buzz
  sound for elephants, a dog-bark sound for monkeys).
"""

from __future__ import annotations

import logging
import random
import shlex
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from animal_guard.gpio import make_output

log = logging.getLogger(__name__)


class Output:
    def __init__(self, cfg: dict):
        self.classes = set(cfg["classes"]) if cfg.get("classes") else None
        self.name = cfg.get("name") or cfg["type"]

    def wants(self, label: str) -> bool:
        return self.classes is None or label in self.classes

    def start(self, label: str, conf: float, snapshot: str | None) -> None: ...
    def tick(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None:
        self.stop()


class GpioOutput(Output):
    """Relay / MOSFET driving a 12 V siren, buzzer or strobe light."""

    def __init__(self, cfg: dict, dry_run: bool):
        super().__init__(cfg)
        self.dev = make_output(int(cfg["pin"]), bool(cfg.get("active_high", True)), self.name, dry_run)
        self.pattern = cfg.get("pattern", "steady")  # steady | pulse
        self.on_s, self.off_s = float(cfg.get("on_s", 0.6)), float(cfg.get("off_s", 0.4))

    def start(self, label, conf, snapshot):
        if self.pattern == "pulse" and hasattr(self.dev, "blink"):
            self.dev.blink(on_time=self.on_s, off_time=self.off_s)
        else:
            self.dev.on()

    def stop(self):
        self.dev.off()

    def close(self):
        self.dev.off()
        self.dev.close()


class AudioOutput(Output):
    """Plays a random sound file (looping until the alarm ends) through ALSA."""

    def __init__(self, cfg: dict, base_dir: Path, dry_run: bool):
        super().__init__(cfg)
        self.dry_run = dry_run
        self.player = shlex.split(cfg.get("player", "aplay -q"))
        self.files = [self._path(base_dir, f) for f in cfg.get("files", [])]
        self.files_by_class = {k: [self._path(base_dir, f) for f in v]
                               for k, v in (cfg.get("files_by_class") or {}).items()}
        self.proc: subprocess.Popen | None = None
        self.active = False
        self.label = ""
        missing = [str(f) for f in self.files + sum(self.files_by_class.values(), []) if not f.exists()]
        if missing:
            log.warning("sound files missing: %s (run: python -m tools.make_sounds)", missing)
        if not dry_run and shutil.which(self.player[0]) is None:
            log.warning("audio player %r not found (sudo apt install alsa-utils)", self.player[0])

    @staticmethod
    def _path(base: Path, f: str) -> Path:
        p = Path(f)
        return p if p.is_absolute() else base / p

    def _play(self):
        choices = [f for f in self.files_by_class.get(self.label, self.files) if f.exists()]
        if not choices:
            return
        f = random.choice(choices)  # variety slows down habituation
        if self.dry_run:
            log.info("[dry-run] play %s", f.name)
            return
        try:
            self.proc = subprocess.Popen([*self.player, str(f)], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
        except OSError as e:
            log.error("cannot start audio player: %s", e)

    def start(self, label, conf, snapshot):
        self.active, self.label = True, label
        self._play()

    def tick(self):
        if self.active and not self.dry_run and (self.proc is None or self.proc.poll() is not None):
            self._play()

    def stop(self):
        self.active = False
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class CommandOutput(Output):
    """Runs a command once per alarm, e.g. a phone notification:
    cmd: "curl -s -d '{label} ({conf:.0%}) at {time}' https://ntfy.sh/my-farm-topic"
    Placeholders: {label} {conf} {time} {snapshot}
    """

    def __init__(self, cfg: dict, dry_run: bool):
        super().__init__(cfg)
        self.cmd = cfg["cmd"]
        self.dry_run = dry_run

    def start(self, label, conf, snapshot):
        cmd = self.cmd.format(label=label, conf=conf, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                              snapshot=snapshot or "")
        if self.dry_run:
            log.info("[dry-run] command: %s", cmd)
            return

        def run():
            try:
                subprocess.run(shlex.split(cmd), timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:  # noqa: BLE001
                log.warning("command output failed: %s", e)

        threading.Thread(target=run, daemon=True).start()


def build_outputs(cfgs: list[dict], base_dir: Path, dry_run: bool) -> list[Output]:
    outs: list[Output] = []
    for c in cfgs:
        t = c.get("type")
        if t == "gpio":
            outs.append(GpioOutput(c, dry_run))
        elif t == "audio":
            outs.append(AudioOutput(c, base_dir, dry_run))
        elif t == "command":
            outs.append(CommandOutput(c, dry_run))
        else:
            raise ValueError(f"unknown deterrent output type {t!r}")
    return outs


class Deterrent:
    def __init__(self, cfg: dict, outputs: list[Output]):
        self.classes = set(cfg["classes"])
        self.duration = float(cfg["duration_s"])
        self.max_continuous = float(cfg["max_continuous_s"])
        self.cooldown = float(cfg["cooldown_s"])
        self.max_per_hour = int(cfg["max_per_hour"])
        self.outputs = outputs
        self.active = False
        self.label = ""
        self.start_t = self.end_t = 0.0
        self.cooldown_until = 0.0
        self.history: deque[float] = deque()
        self.started_outputs: list[Output] = []
        self.last_now = 0.0  # pipeline clock (camera timestamps), used when stop() gets no time

    def is_deterrent(self, label: str) -> bool:
        return label in self.classes

    def can_start(self, now: float) -> bool:
        while self.history and now - self.history[0] > 3600:
            self.history.popleft()
        return not self.active and now >= self.cooldown_until and len(self.history) < self.max_per_hour

    def trigger(self, label: str, conf: float, now: float, snapshot: str | None = None) -> str:
        self.last_now = now
        if self.active:
            cap = self.start_t + self.max_continuous
            new_end = min(max(self.end_t, now + self.duration), cap)
            if new_end > self.end_t:
                self.end_t = new_end
                return "extended"
            return "active"
        if now < self.cooldown_until:
            return "cooldown"
        if not self.can_start(now):
            return "rate_limited"
        self.active, self.label, self.start_t = True, label, now
        self.end_t = now + self.duration
        self.history.append(now)
        self.started_outputs = [o for o in self.outputs if o.wants(label)]
        log.warning("ALARM: %s (%.0f%%) -> %s", label, conf * 100, [o.name for o in self.started_outputs])
        for o in self.started_outputs:
            try:
                o.start(label, conf, snapshot)
            except Exception as e:  # noqa: BLE001 - one broken output must not block the others
                log.error("output %s failed to start: %s", o.name, e)
        return "started"

    def update(self, now: float) -> None:
        self.last_now = now
        if not self.active:
            return
        if now >= self.end_t:
            self.stop(now)
            return
        for o in self.started_outputs:
            o.tick()

    def stop(self, now: float | None = None) -> None:
        now = now if now is not None else (self.last_now or time.time())
        for o in self.started_outputs:
            try:
                o.stop()
            except Exception as e:  # noqa: BLE001
                log.error("output %s failed to stop: %s", o.name, e)
        if self.active:
            log.info("alarm off (%s, %.0f s)", self.label, now - self.start_t)
            self.cooldown_until = now + self.cooldown
        self.active = False
        self.started_outputs = []

    def close(self) -> None:
        self.stop()
        for o in self.outputs:
            try:
                o.close()
            except Exception:  # noqa: BLE001
                pass
