"""Measure detector speed on this device (run it on the Raspberry Pi).

    python -m tools.benchmark --model models/animals/animals_ncnn_model
    python -m tools.benchmark --model models/animals/animals.onnx --threads 4
    python -m tools.benchmark --model ... --image some_photo.jpg      # also prints detections
"""

from __future__ import annotations

import argparse
import statistics
import time

import cv2
import numpy as np

from animal_guard.detector import Detector


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--image", help="test image (default: random 1280x960 frame)")
    a = ap.parse_args(argv)

    frame = cv2.imread(a.image) if a.image else (np.random.rand(960, 1280, 3) * 255).astype(np.uint8)
    if frame is None:
        raise SystemExit(f"cannot read {a.image}")
    for th in a.threads:
        det = Detector(a.model, conf=0.25, threads=th)
        for _ in range(3):
            dets = det.detect(frame)
        times = []
        for _ in range(a.runs):
            t0 = time.perf_counter()
            det.detect(frame)
            times.append((time.perf_counter() - t0) * 1000)
        med = statistics.median(times)
        print(f"threads={th}: median {med:.1f} ms  p90 {sorted(times)[int(0.9 * len(times))]:.1f} ms"
              f"  -> {1000 / med:.1f} FPS  (input {det.input_hw[1]}x{det.input_hw[0]})")
    if a.image:
        for d in sorted(dets, key=lambda d: -d.conf):
            print(f"  {d.label:<10} {d.conf:.2f}  [{d.x1:.0f},{d.y1:.0f},{d.x2:.0f},{d.y2:.0f}]")


if __name__ == "__main__":
    main()
