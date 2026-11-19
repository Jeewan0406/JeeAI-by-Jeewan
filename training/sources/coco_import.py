"""Import COCO-format datasets: COCO 2017, LILA camera-trap sets, Roboflow COCO exports.

Camera-trap datasets (https://lila.science) are the best public source of real
night-time infrared images of wild animals. Two annotation styles are supported:

1. Species-level boxes in the COCO json (e.g. ENA24-detection, Caltech Camera
   Traps bboxes, Snapshot Serengeti bboxes, WCS camera traps bboxes).
2. Image-level species labels in the COCO json + boxes from a MegaDetector
   results file (`--md-results`). An image that has exactly one species of ours
   gets all MegaDetector "animal" boxes (conf >= md_conf) labelled with that
   species, and MegaDetector "person" boxes labelled person.

Camera traps shoot bursts of near-identical frames; `max_per_seq` keeps only a
few frames per burst, and the train/val split is done per camera location so
the validation score is honest.

`unmapped`: 'drop-image' (default; right for camera traps, where an unlabelled
species would be learnt as background) or 'drop-box' (right for COCO 2017, whose
images are full of cars, chairs ... that we simply do not label).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from training.common import (
    Box,
    ClassConfig,
    copy_image,
    dedup_boxes,
    download_image,
    parallel_map,
    seeded_rng,
    write_labels,
)

EMPTY_NAMES = {"empty", "blank", "nothing", "none", "no animal"}


def _is_val(key: str, val_fraction: float) -> bool:
    if val_fraction <= 0:
        return False
    h = int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16)
    return (h % 10_000) < val_fraction * 10_000


def load_md_results(path: Path, md_conf: float) -> dict[str, list[tuple[str, list[float]]]]:
    """MegaDetector batch output -> {file: [(category_name, [x, y, w, h] normalised)]}"""
    data = json.loads(Path(path).read_text())
    cats = data.get("detection_categories", {"1": "animal", "2": "person", "3": "vehicle"})
    out: dict[str, list] = {}
    for im in data["images"]:
        dets = [
            (cats.get(str(d["category"]), "?"), d["bbox"])
            for d in im.get("detections") or []
            if d.get("conf", 0) >= md_conf
        ]
        out[im["file"].replace("\\", "/")] = dets
    return out


def import_coco(
    cc: ClassConfig,
    json_path: Path,
    root: Path,
    prefix: str,
    images_dir: Path | None = None,
    url_template: str | None = None,
    mapping: dict[str, str] | None = None,
    unmapped: str = "drop-image",
    md_results: Path | None = None,
    md_conf: float = 0.6,
    dest: str | None = None,
    val_fraction: float = 0.1,
    max_per_class: int = 0,
    max_per_seq: int = 3,
    empty_images: int = 0,
    max_side: int = 640,
    workers: int = 32,
    seed: int = 0,
) -> dict:
    data = json.loads(Path(json_path).read_text())
    mapping = {k.lower(): v for k, v in (mapping or {}).items()}

    cat_map: dict[int, int | None] = {}
    empty_cats: set[int] = set()
    for c in data["categories"]:
        n = str(c["name"])
        if n.lower() in mapping:
            t = mapping[n.lower()]
            cat_map[c["id"]] = None if t in ("", "none", "ignore") else cc.index(t)
        else:
            cat_map[c["id"]] = cc.resolve(n)
        if n.lower() in EMPTY_NAMES:
            empty_cats.add(c["id"])
    mapped = {c["name"]: cc.names[cat_map[c["id"]]] for c in data["categories"] if cat_map[c["id"]] is not None}
    print(f"[{prefix}] mapped categories: {mapped}")

    images = {im["id"]: im for im in data["images"]}
    anns_by_img: dict = defaultdict(list)
    for a in data.get("annotations", []):
        anns_by_img[a["image_id"]].append(a)
    md = load_md_results(md_results, md_conf) if md_results else None

    # ---- build boxes per image
    records = []  # (image, boxes, is_empty)
    for img_id, im in images.items():
        anns = anns_by_img.get(img_id, [])
        cats = {a["category_id"] for a in anns}
        if cats and cats <= empty_cats:
            records.append((im, [], True))
            continue
        if unmapped == "drop-image" and any(cat_map.get(c) is None for c in cats - empty_cats):
            continue  # contains an animal we do not label -> skip whole image
        W, H = im.get("width"), im.get("height")
        boxes: list[Box] = []
        boxed = [a for a in anns if a.get("bbox") and cat_map.get(a["category_id"]) is not None]
        if boxed and W and H:
            for a in boxed:
                x, y, w, h = a["bbox"]
                b = Box.from_xyxy(cat_map[a["category_id"]], x / W, y / H, (x + w) / W, (y + h) / H)
                if b:
                    boxes.append(b)
        elif md is not None:
            species = {cat_map[c] for c in cats - empty_cats if cat_map.get(c) is not None}
            if len(species) > 1:
                continue  # ambiguous: which box is which species?
            dets = md.get(str(im["file_name"]).replace("\\", "/"))
            if dets is None:
                continue
            sp = next(iter(species)) if species else None
            person = cc.resolve("person")
            for cat, (x, y, w, h) in dets:
                c = sp if cat == "animal" else person if cat == "person" else None
                if c is None:
                    if cat == "animal":  # animal box but no species label -> unusable image
                        boxes = []
                        break
                    continue
                b = Box.from_xyxy(c, x, y, x + w, y + h)
                if b:
                    boxes.append(b)
        if boxes:
            records.append((im, dedup_boxes(boxes, cc.dedup_iou), False))

    # ---- thin out bursts, cap per class, keep some empty frames
    rng = seeded_rng(seed)
    rng.shuffle(records)
    per_seq: dict = defaultdict(int)
    per_cls: dict = defaultdict(int)
    chosen, empties = [], []
    for im, boxes, is_empty in records:
        seq = im.get("seq_id")
        if seq is not None and max_per_seq:
            if per_seq[seq] >= max_per_seq:
                continue
        if is_empty:
            if len(empties) < empty_images:
                empties.append((im, boxes))
                if seq is not None:
                    per_seq[seq] += 1
            continue
        classes = {b.cls for b in boxes}
        if max_per_class and all(per_cls[c] >= max_per_class for c in classes):
            continue
        for c in classes:
            per_cls[c] += 1
        if seq is not None:
            per_seq[seq] += 1
        chosen.append((im, boxes))
    chosen += empties
    print(f"[{prefix}] {len(chosen) - len(empties)} labelled + {len(empties)} empty images selected")

    def work(item) -> bool:
        im, boxes = item
        fname = str(im["file_name"]).replace("\\", "/")
        split = dest or ("val" if _is_val(im.get("location") or im.get("seq_id") or im["id"], val_fraction) else "train")
        stem = f"{prefix}_" + hashlib.md5(fname.encode()).hexdigest()[:16]
        dst = root / "images" / split / f"{stem}.jpg"
        if images_dir is not None:
            ok = copy_image(Path(images_dir) / fname, dst, max_side)
        else:
            url = url_template.format(file_name=fname) if url_template else im.get("coco_url")
            ok = bool(url) and download_image(url, dst, max_side)
        if ok:
            write_labels(root / "labels" / split / f"{stem}.txt", boxes)
        return ok

    if images_dir is None and not url_template and not all(im.get("coco_url") for im, _ in chosen[:50]):
        raise ValueError("give --images-dir or --url-template so the images can be found")
    ok = parallel_map(work, chosen, workers=workers, desc=prefix)
    stats = {"images": sum(bool(x) for x in ok), "failed": len(ok) - sum(bool(x) for x in ok),
             "per_class": {cc.names[c]: n for c, n in sorted(per_cls.items())}}
    print(f"[{prefix}] {stats}")
    return stats
