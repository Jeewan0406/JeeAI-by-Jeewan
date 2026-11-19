"""Import any YOLO-format dataset (Roboflow / CVAT / Label Studio export, your own labels).

Accepted layouts:
    src/data.yaml + src/train/images, src/valid/images ...   (Roboflow)
    src/data.yaml + src/images/train, src/images/val ...     (Ultralytics)
    src/images/*.jpg + src/labels/*.txt                      (flat, all go to --dest)
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import yaml

from training.common import (
    Box,
    ClassConfig,
    copy_image,
    download_file,
    label_path_for,
    list_images,
    read_labels,
    seeded_rng,
    write_labels,
)

SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "val"}
AFRICAN_WILDLIFE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"
AFRICAN_WILDLIFE_NAMES = ["buffalo", "elephant", "rhino", "zebra"]


def _read_names(src: Path, names: list[str] | None) -> list[str]:
    if names:
        return names
    for cand in ("data.yaml", "dataset.yaml", "classes.txt", "obj.names"):
        p = src / cand
        if p.exists():
            if p.suffix == ".yaml":
                n = yaml.safe_load(p.read_text())["names"]
                return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
            return [line.strip() for line in p.read_text().splitlines() if line.strip()]
    raise FileNotFoundError(f"no data.yaml/classes.txt in {src}; pass --names")


def _find_splits(src: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for split in SPLIT_ALIASES:
        for d in (src / split / "images", src / "images" / split):
            if d.is_dir():
                found.setdefault(split, []).append(d)
    if not found and (src / "images").is_dir():
        found["flat"] = [src / "images"]
    return found


def _label_for(img: Path) -> Path:
    try:
        return label_path_for(img)
    except ValueError:
        return img.with_suffix(".txt")


def import_yolo(
    cc: ClassConfig,
    src: Path,
    root: Path,
    prefix: str,
    names: list[str] | None = None,
    mapping: dict[str, str] | None = None,
    unmapped: str = "drop-image",
    repeat: int = 1,
    dest: str | None = None,
    val_fraction: float = 0.0,
    max_side: int = 640,
    seed: int = 0,
) -> dict:
    """Copy images + remapped labels into the dataset.

    mapping:   {source class name: our class name}; names not given are matched by
               name / alias from classes.yaml (case-insensitive).
    unmapped:  'drop-image' (default, safest: an unlabelled animal would teach the model
               to ignore it) or 'drop-box'.
    repeat:    copy each training image N times (oversampling of rare / own data).
    """
    src_names = _read_names(src, names)
    mapping = {k.lower(): v for k, v in (mapping or {}).items()}
    remap: dict[int, int | None] = {}
    for i, n in enumerate(src_names):
        if n.lower() in mapping:
            target = mapping[n.lower()]
            remap[i] = None if target in ("", "none", "ignore") else cc.index(target)
        else:
            remap[i] = cc.resolve(n)
    print(f"[{prefix}] class mapping: " + ", ".join(
        f"{n}->{cc.names[remap[i]] if remap[i] is not None else 'UNMAPPED'}" for i, n in enumerate(src_names)))

    rng = seeded_rng(seed)
    stats = {"images": 0, "boxes": 0, "skipped_images": 0}
    for split, dirs in _find_splits(src).items():
        for d in dirs:
            for img in list_images(d):
                if dest:
                    out_split = dest
                elif split == "flat":
                    out_split = "val" if rng.random() < val_fraction else "train"
                else:
                    out_split = SPLIT_ALIASES[split]
                boxes, drop = [], False
                for b in read_labels(_label_for(img)):
                    t = remap.get(b.cls)
                    if t is None:
                        if unmapped == "drop-image":
                            drop = True
                            break
                        continue
                    boxes.append(Box(t, b.cx, b.cy, b.w, b.h))
                if drop:
                    stats["skipped_images"] += 1
                    continue
                copies = repeat if out_split == "train" else 1
                for r in range(copies):
                    stem = f"{prefix}_{img.stem}" + (f"_r{r}" if r else "")
                    dst = root / "images" / out_split / f"{stem}.jpg"
                    if r and (root / "images" / out_split / f"{prefix}_{img.stem}.jpg").exists() and not dst.exists():
                        _link_or_copy(root / "images" / out_split / f"{prefix}_{img.stem}.jpg", dst)
                    elif not copy_image(img, dst, max_side):
                        break
                    write_labels(root / "labels" / out_split / f"{stem}.txt", boxes)
                    stats["images"] += 1
                    stats["boxes"] += len(boxes)
    print(f"[{prefix}] {stats}")
    return stats


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        copy_image(src, dst)


def import_african_wildlife(cc: ClassConfig, root: Path, cache: Path, max_side: int = 640) -> dict:
    """Ultralytics 'african-wildlife' set (~1.5k images): adds real buffalo + elephant boxes.

    Rhino / zebra are not in our class list, so images containing them are dropped.
    """
    zpath = download_file(AFRICAN_WILDLIFE_URL, cache / "african-wildlife.zip")
    out = cache / "african-wildlife"
    if not out.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    src = out
    # The zip may contain a single top-level folder.
    subdirs = [p for p in out.iterdir() if p.is_dir()]
    if not (out / "images").exists() and len(subdirs) == 1:
        src = subdirs[0]
    return import_yolo(
        cc, src, root, prefix="aw", names=AFRICAN_WILDLIFE_NAMES,
        mapping={"buffalo": "buffalo", "elephant": "elephant", "rhino": "none", "zebra": "none"},
        unmapped="drop-image", max_side=max_side,
    )
