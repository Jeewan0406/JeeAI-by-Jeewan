"""Split coarse public labels into the fine classes we want, with an ImageNet classifier.

Open Images only knows "Chicken" and "Cattle"/"Bull". ImageNet-1k has "hen",
"cock" and "water_buffalo", so a pretrained classifier run on each box crop can
relabel Chicken -> hen / rooster and Cattle -> buffalo. Rules live in
configs/classes.yaml (`refine:`). Only files whose name starts with one of the
configured prefixes (public data) are touched; your own labels never are.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from training.common import Box, ClassConfig, list_images, read_labels, save_labels_and_night_copies


def _crop(img: np.ndarray, b: Box, pad: float = 0.1) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = b.xyxy()
    pw, ph = b.w * pad, b.h * pad
    x1, x2 = int(max(0, (x1 - pw) * W)), int(min(W, (x2 + pw) * W))
    y1, y2 = int(max(0, (y1 - ph) * H)), int(min(H, (y2 + ph) * H))
    return img[y1:y2, x1:x2]


def refine_labels(cc: ClassConfig, root: Path, splits=("train", "val"), device: str | None = None,
                  batch: int = 64) -> Counter:
    cfg = cc.refine
    if not cfg or not cfg.get("rules"):
        print("No refine rules configured.")
        return Counter()
    from ultralytics import YOLO  # training-side dependency only

    model = YOLO(cfg.get("classifier", "yolo26m-cls.pt"))
    name_to_idx = {str(v).lower(): int(k) for k, v in model.names.items()}
    rules = []
    for r in cfg["rules"]:
        src = {cc.index(n) for n in r["classes"]}
        groups = {}
        for target, inet_names in r["choose"].items():
            idx = [name_to_idx[n.lower()] for n in inet_names]
            groups[cc.index(target)] = idx
        rules.append((src, groups, float(r.get("min_score", 0.0))))
    prefixes = tuple(cfg.get("sources", ["oi_"]))
    min_crop = int(cfg.get("min_crop", 24))

    jobs = []  # (label_path, box_index, crop, rule)
    pending_files: dict[Path, list[Box]] = {}
    changes: Counter = Counter()

    def flush():
        if not jobs:
            return
        res = model.predict([j[2] for j in jobs], imgsz=224, verbose=False, device=device)
        for (lp, bi, _, rule), r in zip(jobs, res):
            p = r.probs.data.cpu().numpy()
            _, groups, min_score = rule
            scores = {t: float(p[idx].sum()) for t, idx in groups.items()}
            best = max(scores, key=scores.get)
            box = pending_files[lp][bi]
            if scores[best] >= min_score and best != box.cls:
                changes[f"{cc.names[box.cls]}->{cc.names[best]}"] += 1
                box.cls = best
            else:
                changes[f"kept {cc.names[box.cls]}"] += 1
        for lp in {j[0] for j in jobs}:
            save_labels_and_night_copies(root, lp, pending_files.pop(lp))
        jobs.clear()

    for split in splits:
        for img_path in list_images(root / "images" / split):
            if not img_path.name.startswith(prefixes) or "_night" in img_path.stem:
                continue
            lp = root / "labels" / split / f"{img_path.stem}.txt"
            boxes = read_labels(lp)
            hits = [(i, b, rule) for i, b in enumerate(boxes) for rule in rules if b.cls in rule[0]]
            if not hits:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            pending_files[lp] = boxes
            queued = False
            for i, b, rule in hits:
                crop = _crop(img, b)
                if min(crop.shape[:2]) < min_crop:
                    changes["too small"] += 1
                    continue
                jobs.append((lp, i, crop, rule))
                queued = True
            if not queued:
                pending_files.pop(lp)
            if len(jobs) >= batch:
                flush()
    flush()
    print("Refinement:", dict(changes))
    return changes
