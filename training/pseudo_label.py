"""Add boxes that public datasets leave out (mostly people).

Open Images only boxes the classes that were checked for each photo. The farmer
next to the cow, the mahout on the elephant or the hand holding a hen usually
has no "person" box. The model then learns that such people are background, and
the validation set counts correct person detections as false alarms. A COCO
detector (which knows people very well) adds the missing boxes.

Rules: only for images that have no box of that class yet, only confident
detections, and never on top of an existing box (a monkey is not a person).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from training.common import Box, ClassConfig, iou, list_images, read_labels, save_labels_and_night_copies


def merge_missing(boxes: list[Box], candidates: list[Box], targets: set[int], max_overlap: float,
                  min_area: float) -> list[Box]:
    """Boxes to add: candidates of a target class the image has no box of, not overlapping existing boxes."""
    present = {b.cls for b in boxes}
    add = []
    for c in candidates:
        if c.cls not in targets or c.cls in present or c.w * c.h < min_area:
            continue
        if any(iou(c, b) > max_overlap for b in boxes + add):
            continue
        add.append(c)
    return add


def add_missing_labels(cc: ClassConfig, root: Path, splits=("train", "val"), device: str | None = None,
                       model: str | None = None) -> Counter:
    from ultralytics import YOLO

    cfg = cc.pseudo_labels
    if not cfg:
        print("classes.yaml has no 'pseudo_labels' section: nothing to do")
        return Counter()
    model = model or cfg.get("model", "yolo26m.pt")
    det = YOLO(model)
    targets = {cc.index(n) for n in cfg.get("classes", ["person"])}
    coco_to_cls = {i: cc.resolve(n) for i, n in det.names.items()}
    coco_ids = [i for i, c in coco_to_cls.items() if c in targets]
    conf = float(cfg.get("conf", 0.5))
    max_overlap = float(cfg.get("max_overlap", 0.3))
    min_area = float(cfg.get("min_area", 0.0005))
    imgsz = int(cfg.get("imgsz", 640))
    prefixes = tuple(cfg.get("sources", ["oi_", "aw_"]))

    added, images = Counter(), Counter()
    for split in splits:
        todo = []
        for img in list_images(root / "images" / split):
            if not img.name.startswith(prefixes) or img.stem.endswith("_night"):
                continue
            boxes = read_labels(root / "labels" / split / f"{img.stem}.txt")
            if targets - {b.cls for b in boxes}:  # at least one target class still missing
                todo.append(img)
        print(f"pseudo-labelling {len(todo)} {split} images with {model} ...")
        for n, img in enumerate(todo, 1):
            # one image per call: a list source makes Ultralytics hold far more memory (6 GB+ on CPU)
            r = det.predict(str(img), conf=conf, imgsz=imgsz, classes=coco_ids, device=device, verbose=False)[0]
            if n % 500 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
            cands = []
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist()):
                b = Box.from_xyxy(coco_to_cls[int(c)], x1, y1, x2, y2)
                if b:
                    cands.append(b)
            if not cands:
                continue
            lp = root / "labels" / split / f"{img.stem}.txt"
            boxes = read_labels(lp)
            add = merge_missing(boxes, cands, targets, max_overlap, min_area)
            if add:
                save_labels_and_night_copies(root, lp, boxes + add)
                images[split] += 1
                for b in add:
                    added[cc.names[b.cls]] += 1
    print(f"Added boxes: {dict(added)} in images: {dict(images)}")
    return added
