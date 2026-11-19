"""Download a balanced subset of Open Images V7 for our classes, in YOLO format.

Only the box annotations for our classes are read (streamed in chunks from the
official CSV), images are fetched from the public S3 bucket and downscaled.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

from training.common import (
    Box,
    ClassConfig,
    dedup_boxes,
    download_file,
    download_image,
    parallel_map,
    seeded_rng,
    write_labels,
)

CLASS_CSV = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
BOX_CSV = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",  # 2.2 GB
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
COLS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction"]


def class_mids(cache: Path) -> dict[str, str]:
    """Display name -> MID ("/m/0bt9lr")."""
    path = download_file(CLASS_CSV, cache / "oidv7-class-descriptions-boxable.csv")
    df = pd.read_csv(path)
    return {str(n).strip(): str(m).strip() for m, n in zip(df.LabelName, df.DisplayName)}


def filtered_boxes(split: str, mids: set[str], cache: Path) -> pd.DataFrame:
    """Rows of the box CSV whose LabelName is in `mids` (cached after the first run)."""
    key = hashlib.md5(",".join(sorted(mids)).encode()).hexdigest()[:10]
    cached = cache / f"filtered_{split}_{key}.csv"
    if cached.exists():
        return pd.read_csv(cached)
    src = download_file(BOX_CSV[split], cache / Path(BOX_CSV[split]).name)
    print(f"Filtering {src.name} for {len(mids)} classes (one-off, cached afterwards)...")
    parts = []
    for chunk in pd.read_csv(src, usecols=COLS, chunksize=2_000_000):
        parts.append(chunk[chunk.LabelName.isin(mids)])
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(cached, index=False)
    return df


def build_selection(
    df: pd.DataFrame,
    mid_to_cls: dict[str, int],
    negative_mids: set[str],
    max_per_class: int,
    negatives: int,
    seed: int,
    extra: dict[int, int] | None = None,
) -> tuple[list[str], list[str], dict[str, list[tuple]]]:
    """Pick images so that every class gets up to `max_per_class` images.

    Returns (positive image ids, negative image ids, boxes by image id).
    Images with group-of boxes or drawings/toys (IsDepiction) of our classes are skipped.

    `extra` {class: n} adds n more images of a class on top. People appear in so many
    animal photos (riders, farmers) that their count is full before a single photo that is
    mainly about people is picked; the model then forgets much of what COCO taught it
    about people. Extra person photos fix that.
    """
    target = df[df.LabelName.isin(mid_to_cls)]
    bad = set(target.ImageID[(target.IsGroupOf == 1) | (target.IsDepiction == 1)])
    target = target[~target.ImageID.isin(bad)]

    boxes: dict[str, list[tuple]] = defaultdict(list)
    images_of: dict[int, set[str]] = defaultdict(set)
    for row in target.itertuples(index=False):
        c = mid_to_cls[row.LabelName]
        boxes[row.ImageID].append((row.LabelName, row.XMin, row.YMin, row.XMax, row.YMax))
        images_of[c].add(row.ImageID)

    rng = seeded_rng(seed)
    selected: set[str] = set()
    count: dict[int, int] = defaultdict(int)
    # Rare classes first so that they are not crowded out by images chosen for common ones.
    for c in sorted(images_of, key=lambda k: len(images_of[k])):
        pool = sorted(images_of[c])
        rng.shuffle(pool)
        for img in pool:
            if count[c] >= max_per_class:
                break
            if img in selected:
                continue
            selected.add(img)
            for cc in {mid_to_cls[b[0]] for b in boxes[img]}:
                count[cc] += 1
    for c, n in sorted((extra or {}).items()):
        pool = sorted(images_of.get(c, set()) - selected)
        rng.shuffle(pool)
        selected.update(pool[:n])

    neg_pool: list[str] = []
    if negatives > 0 and negative_mids:
        has_target = set(df.ImageID[df.LabelName.isin(mid_to_cls)])
        neg_df = df[df.LabelName.isin(negative_mids) & (df.IsDepiction != 1)]
        neg_pool = sorted(set(neg_df.ImageID) - has_target)
        rng.shuffle(neg_pool)
        neg_pool = neg_pool[:negatives]
    return sorted(selected), neg_pool, boxes


def import_openimages(
    cc: ClassConfig,
    root: Path,
    cache: Path,
    split: str = "train",
    dest: str | None = None,
    max_per_class: int = 2500,
    negatives: int = 0,
    max_side: int = 640,
    workers: int = 32,
    seed: int = 0,
    extra: dict[int, int] | None = None,
) -> dict:
    dest = dest or ("train" if split == "train" else "val")
    name_to_mid = class_mids(cache)
    missing = [n for n in cc.openimages if n not in name_to_mid]
    if missing:
        raise ValueError(f"not Open Images boxable classes: {missing}")
    mid_to_cls = {name_to_mid[n]: c for n, c in cc.openimages.items()}
    generic_mids = {name_to_mid[n] for n in cc.openimages_generic if n in name_to_mid}
    negative_mids = {name_to_mid[n] for n in cc.openimages_negatives if n in name_to_mid}

    if extra is None:  # extra images (classes.yaml openimages_extra) go into the training split only
        extra = {cc.index(n): int(k) for n, k in cc.openimages_extra.items()} if dest == "train" else {}

    df = filtered_boxes(split, set(mid_to_cls) | negative_mids, cache)
    pos, neg, boxes = build_selection(df, mid_to_cls, negative_mids, max_per_class, negatives, seed, extra)
    print(f"Open Images {split}: {len(pos)} images with our classes, {len(neg)} background images")

    img_dir, lbl_dir = root / "images" / dest, root / "labels" / dest

    def work(item: tuple[str, bool]) -> bool:
        image_id, is_neg = item
        name = f"oi_{image_id}"
        ok = download_image(IMAGE_URL.format(split=split, image_id=image_id), img_dir / f"{name}.jpg", max_side)
        if not ok:
            return False
        out: list[Box] = []
        if not is_neg:
            for mid, x1, y1, x2, y2 in boxes[image_id]:
                b = Box.from_xyxy(mid_to_cls[mid], x1, y1, x2, y2, priority=0 if mid in generic_mids else 1)
                if b:
                    out.append(b)
            out = dedup_boxes(out, cc.dedup_iou)
        write_labels(lbl_dir / f"{name}.txt", out)
        return True

    items = [(i, False) for i in pos] + [(i, True) for i in neg]
    ok = parallel_map(work, items, workers=workers, desc=f"download {split}")
    failed = len(ok) - sum(bool(x) for x in ok)
    if failed:
        print(f"  {failed} images could not be downloaded (skipped)")
    return {"images": sum(bool(x) for x in ok), "failed": failed}
