"""Read-only health check for a Raspberry Pi 4: is it set up for the best speed and stable running?

    .venv/bin/python -m tools.pi_check

It changes nothing. It prints OK / CHECK lines with what to do. Run it while the guard is running
(for example `journalctl -u animal-guard -f` in another window) so temperature and throttling are real.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

# bits of `vcgencmd get_throttled`
THROTTLE_BITS = {
    0: "under-voltage NOW (weak power supply or thin cable)",
    1: "CPU speed capped NOW",
    2: "throttled NOW (too hot)",
    3: "soft temperature limit NOW",
    16: "under-voltage happened since boot",
    17: "CPU speed was capped since boot",
    18: "throttling happened since boot (too hot)",
    19: "soft temperature limit happened since boot",
}


def decode_throttled(value: int) -> list[str]:
    return [text for bit, text in THROTTLE_BITS.items() if value & (1 << bit)]


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _run(*cmd: str) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def meminfo_mb(key: str) -> float | None:
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    return None


def main() -> None:
    results: list[tuple[bool, str]] = []

    def check(ok: bool, text: str) -> None:
        results.append((ok, text))
        print(("  OK     " if ok else "  CHECK  ") + text)

    model = _read("/proc/device-tree/model")
    is_pi = bool(model and "Raspberry Pi" in model)
    print(f"Computer: {model or platform.platform()}")
    if not is_pi:
        print("This does not look like a Raspberry Pi, so only the generic checks run.\n")
    elif "Pi 4" not in model:
        print("(Tuned for the Pi 4; other models work but the numbers differ.)\n")

    if is_pi:
        if platform.machine() == "aarch64":
            check(True, "64-bit OS (the model runs faster than on 32-bit)")
        else:
            check(False, f"OS is {platform.machine()}, not 64-bit: install Raspberry Pi OS Lite (64-bit)")

    total, avail = meminfo_mb("MemTotal"), meminfo_mb("MemAvailable")
    if total and avail:
        check(avail > 1500, f"RAM free: {avail:.0f} of {total:.0f} MB. The guard needs about 250 MB")
    swap = meminfo_mb("SwapTotal")
    if is_pi and swap == 0 and total and total < 2500:
        check(False, "no swap on a small-RAM Pi: a short memory peak would kill the program")

    if is_pi:
        desktop = _run("systemctl", "get-default")
        if desktop:
            if desktop == "graphical.target":
                check(False, "the desktop starts at boot: `sudo raspi-config` > System Options > Boot > Console. "
                      "It frees about 300 MB RAM and CPU for the detector")
            else:
                check(True, "boots to the command line (no desktop)")

        cur = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        mx = _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
        if cur and mx:
            check(True, f"CPU clock {int(cur) / 1000:.0f} MHz now, limit {int(mx) / 1000:.0f} MHz "
                  f"(governor: {_read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')})")

        temp = _read("/sys/class/thermal/thermal_zone0/temp")
        if temp:
            t = int(temp) / 1000
            check(t < 70, f"CPU temperature {t:.0f} C" + ("" if t < 70 else
                  ". Add a heatsink and fan: above 80 C the Pi slows itself down"))
        thr = _run("vcgencmd", "get_throttled")
        if thr and "=" in thr:
            flags = decode_throttled(int(thr.split("=")[1], 16))
            check(not flags, "power and heat: no throttling or under-voltage since boot" if not flags
                  else "power/heat problems: " + "; ".join(flags))

    try:
        import ncnn
        check(True, f"ncnn installed ({getattr(ncnn, '__version__', '?')})")
    except ImportError:
        check(False, "ncnn is not installed: .venv/bin/pip install -r requirements-pi.txt")

    if is_pi:
        try:
            from picamera2 import Picamera2
            cams = Picamera2.global_camera_info()
            if cams:
                check(True, f"camera found: {cams[0].get('Model', '?')}")
            else:
                check(False, "no camera found: check the ribbon cable and that `libcamera-hello --list-cameras` "
                      "shows it")
        except Exception as e:  # noqa: BLE001 - picamera2 missing or camera stack not running
            check(False, f"picamera2 not usable ({type(e).__name__}): sudo apt install python3-picamera2")

    import yaml

    root = Path(__file__).resolve().parents[1]
    for name in ("animals_ncnn_model", "animals_ncnn_model_4x3"):
        meta = root / "models" / "animals" / name / "metadata.yaml"
        if meta.exists():
            h, w = yaml.safe_load(meta.read_text())["imgsz"]
            kind = "16:9 cameras (Camera Module 3)" if w / h > 1.5 else "4:3 cameras (Camera Module 2, HQ)"
            print(f"         model models/animals/{name}: input {w}x{h}, for {kind}")
    bad = sum(not ok for ok, _ in results)
    print(f"\n{bad} item(s) to check." if bad else "\nAll good.")


if __name__ == "__main__":
    main()
