"""Command line entry point.

    python -m animal_guard                                  # run with configs/guard.yaml
    python -m animal_guard --source 0 --show                # USB webcam with a preview window
    python -m animal_guard --source clip.mp4 --dry-run      # test on a video, no real sound
    python -m animal_guard --source photos/ --save out/     # annotate a folder of images
    python -m animal_guard --test-deterrent                 # sound the alarm for a few seconds
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from animal_guard.config import load_config


def main(argv: list[str] | None = None) -> None:
    default_cfg = Path(__file__).resolve().parents[1] / "configs" / "guard.yaml"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=default_cfg if default_cfg.exists() else None)
    ap.add_argument("--source", help="override camera.source (picamera2 | 0 | rtsp://... | file.mp4 | folder/)")
    ap.add_argument("--model", help="override model.path")
    ap.add_argument("--dry-run", action="store_true", help="log instead of driving GPIO / playing sound")
    ap.add_argument("--show", action="store_true", help="preview window (needs a desktop)")
    ap.add_argument("--save", help="write annotated frames to this folder")
    ap.add_argument("--night", choices=["auto", "day", "night", "schedule"], help="override night.mode")
    ap.add_argument("--no-motion", action="store_true", help="run the detector on every frame")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--test-deterrent", action="store_true", help="fire all deterrent outputs and exit")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    logging.basicConfig(level=getattr(logging, str(cfg["log_level"]).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.model:
        cfg["model"]["path"] = a.model
    if a.night:
        cfg["night"]["mode"] = a.night
    if a.no_motion:
        cfg["motion"]["enabled"] = False

    if a.test_deterrent:
        from animal_guard.deterrent import Deterrent, build_outputs

        base = Path(cfg["_base_dir"])
        d = Deterrent(cfg["deterrent"], build_outputs(cfg["deterrent"]["outputs"], base, a.dry_run))
        label = sorted(d.classes)[0] if d.classes else "test"
        t0 = time.time()
        d.trigger(label, 1.0, t0)
        try:
            while d.active:
                d.update(time.time())
                time.sleep(0.1)
        finally:
            d.close()
        return

    from animal_guard.app import AnimalGuard

    guard = AnimalGuard(cfg, source=a.source, dry_run=a.dry_run, show=a.show, save_dir=a.save)
    guard.run(max_frames=a.max_frames)


if __name__ == "__main__":
    main()
