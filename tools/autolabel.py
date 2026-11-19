"""Pre-label your own photos with the current model, so you only need to correct boxes.

    python -m tools.autolabel --model models/animals/animals_ncnn_model --images my_photos/ --out my_labels/

Output (YOLO format, ready for CVAT / Label Studio / Roboflow "import YOLO"):
    my_labels/images/*.jpg  my_labels/labels/*.txt  my_labels/classes.txt  my_labels/data.yaml

After correcting, add them to the dataset (oversampled, they are the most valuable images):
    python -m training.prepare_dataset yolo --src my_labels --prefix own --repeat 3
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import yaml

from animal_guard.detector import Detector

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args(argv)

    det = Detector(a.model, conf=a.conf)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    (a.out / "classes.txt").write_text("\n".join(det.names) + "\n")
    (a.out / "data.yaml").write_text(yaml.safe_dump({"names": dict(enumerate(det.names))}, sort_keys=False))
    n = 0
    for p in sorted(a.images.rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        stem = p.stem if not (a.out / "images" / p.name).exists() else f"{p.parent.name}_{p.stem}"
        shutil.copy2(p, a.out / "images" / f"{stem}{p.suffix.lower()}")
        lines = [f"{d.cls} {(d.x1 + d.x2) / 2 / W:.6f} {(d.y1 + d.y2) / 2 / H:.6f} "
                 f"{(d.x2 - d.x1) / W:.6f} {(d.y2 - d.y1) / H:.6f}" for d in det.detect(img)]
        (a.out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    print(f"pre-labelled {n} images -> {a.out}")


if __name__ == "__main__":
    main()
