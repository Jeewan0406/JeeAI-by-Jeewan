"""Add boxes that public datasets leave out (mostly people).

Open Images only boxes the classes that were checked for each photo. The farmer
next to the cow, the mahout on the elephant or the hand holding a hen usually
has no "person" box. The model then learns that such people are background, and
the validation set counts correct person detections as false alarms. A COCO
detector (which knows people very well) adds the missing boxes.

Open Images also often boxes one person and skips the rest (the second rider on
an elephant, the crowd behind a cow), so with `fill_partial` images that already
have people get their missing people too.

Rules: only confident detections, never on top of an existing box (a monkey is
not a person), and never inside an existing box of the same class (Open Images
"group" boxes cover a whole crowd with one box).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from training.common import Box, ClassConfig, iou, list_images, read_labels, save_labels_and_night_copies


def inside(a: Box, b: Box) -> float:
    """Fraction of box a that lies inside box b."""
    ax1, ay1, ax2, ay2 = a.xyxy()
    bx1, by1, bx2, by2 = b.xyxy()
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return inter / max(a.w * a.h, 1e-9)


def merge_missing(boxes: list[Box], candidates: list[Box], targets: set[int], max_overlap: float,
                  min_area: float, fill_present: bool = False) -> list[Box]:
    """Boxes to add: target-class candidates that overlap no existing box.

    Without fill_present only classes the image has no box of are added; with it, missing
    instances are added next to labelled ones (but not inside a same-class group box)."""
    present = {b.cls for b in boxes}
    add = []
    for c in candidates:
        if c.cls not in targets or c.w * c.h < min_area or (c.cls in present and not fill_present):
            continue
        if any(iou(c, b) > max_overlap for b in boxes + add):
            continue
        if any(b.cls == c.cls and inside(c, b) > 0.5 for b in boxes):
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
    fill = bool(cfg.get("fill_partial", False))

    added, images = Counter(), Counter()
    for split in splits:
        todo = []
        for img in list_images(root / "images" / split):
            if not img.name.startswith(prefixes) or img.stem.endswith("_night"):
                continue
            boxes = read_labels(root / "labels" / split / f"{img.stem}.txt")
            if fill or targets - {b.cls for b in boxes}:  # else every target class is already labelled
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
            add = merge_missing(boxes, cands, targets, max_overlap, min_area, fill)
            if add:
                save_labels_and_night_copies(root, lp, boxes + add)
                images[split] += 1
                for b in add:
                    added[cc.names[b.cls]] += 1
    print(f"Added boxes: {dict(added)} in images: {dict(images)}")
    return added
