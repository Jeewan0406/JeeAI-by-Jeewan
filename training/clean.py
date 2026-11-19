"""Resolve animals that are boxed twice with two different labels.

Open Images annotators sometimes disagree about the same animal: a fox is boxed
as "Fox" and again as "Dog", a sheep as "Sheep" and "Goat". Training on both
labels teaches the model that the animal is both, which costs accuracy on both
classes (it also makes the validation scores look worse than they are).

For every pair of boxes with different classes that overlap by >= overlap_iou:
* if `prefer` has a rule for the pair (e.g. fox over dog) the loser box is dropped;
* otherwise the label cannot be decided (sheep vs goat), and the whole image is
  removed together with its night copies (configurable: `ambiguous: keep`).

Only files from public data (the `sources` prefixes) are touched.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from training.common import Box, ClassConfig, iou, list_images, read_labels, remove_sample, \
    save_labels_and_night_copies


def resolve_conflicts(boxes: list[Box], prefer: set[tuple[int, int]], overlap_iou: float
                      ) -> tuple[list[Box], list[tuple[int, int]], list[tuple[int, int]]]:
    """Returns (kept boxes, resolved pairs (winner, loser), unresolved pairs (a, b) with a < b)."""
    drop: set[int] = set()
    resolved = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a.cls == b.cls or iou(a, b) < overlap_iou:
                continue
            if (a.cls, b.cls) in prefer:
                drop.add(j)
                resolved.append((a.cls, b.cls))
            elif (b.cls, a.cls) in prefer:
                drop.add(i)
                resolved.append((b.cls, a.cls))
    kept = [b for k, b in enumerate(boxes) if k not in drop]
    unresolved = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            a, b = kept[i], kept[j]
            if a.cls != b.cls and iou(a, b) >= overlap_iou:
                unresolved.append(tuple(sorted((a.cls, b.cls))))
    return kept, resolved, unresolved


def clean_labels(cc: ClassConfig, root: Path, splits=("train", "val")) -> dict:
    cfg = cc.conflicts
    if not cfg:
        print("classes.yaml has no 'conflicts' section: nothing to clean")
        return {}
    prefer = {(cc.index(w), cc.index(l)) for w, l in cfg.get("prefer") or []}
    overlap = float(cfg.get("overlap_iou", 0.6))
    drop_ambiguous = cfg.get("ambiguous", "drop-image") == "drop-image"
    prefixes = tuple(cfg.get("sources", ["oi_"]))

    fixed, dropped = Counter(), Counter()
    for split in splits:
        for img in list_images(root / "images" / split):
            if not img.name.startswith(prefixes) or img.stem.endswith("_night"):
                continue
            lp = root / "labels" / split / f"{img.stem}.txt"
            boxes = read_labels(lp)
            if len(boxes) < 2:
                continue
            kept, resolved, unresolved = resolve_conflicts(boxes, prefer, overlap)
            for w, l in resolved:
                fixed[f"{cc.names[w]} over {cc.names[l]}"] += 1
            if unresolved and drop_ambiguous:
                for a, b in set(unresolved):
                    dropped[f"{cc.names[a]} / {cc.names[b]}"] += 1
                remove_sample(root, img)
            elif len(kept) != len(boxes):
                save_labels_and_night_copies(root, lp, kept)
    print("Conflicting labels fixed (boxes):", dict(fixed.most_common()))
    print("Images removed as ambiguous:", dict(dropped.most_common()))
    return {"fixed": dict(fixed), "dropped_images": dict(dropped)}
