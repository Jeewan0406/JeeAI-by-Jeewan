"""Shared helpers for the dataset tools: class config, YOLO label IO, downloads."""

from __future__ import annotations

import concurrent.futures as cf
import glob
import os
import random
import shutil
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSES = REPO_ROOT / "configs" / "classes.yaml"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val")


# --------------------------------------------------------------------------- classes
@dataclass
class ClassConfig:
    names: list[str]
    openimages: dict[str, int]             # OI display name -> class id
    coco: dict[str, int]                   # lower-case coco/alias name -> class id
    openimages_generic: set[str]
    openimages_negatives: list[str]
    dedup_iou: float
    refine: dict = field(default_factory=dict)
    conflicts: dict = field(default_factory=dict)
    openimages_extra: dict = field(default_factory=dict)  # class name -> extra images
    pseudo_labels: dict = field(default_factory=dict)

    @property
    def nc(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def resolve(self, name: str) -> int | None:
        """Map any external category name (COCO, LILA, Roboflow ...) to a class id."""
        key = _norm(name)
        if key in self.coco:
            return self.coco[key]
        return None


def _norm(name: str) -> str:
    return " ".join(str(name).replace("_", " ").replace("-", " ").lower().split())


def load_class_config(path: str | os.PathLike = DEFAULT_CLASSES) -> ClassConfig:
    cfg = yaml.safe_load(Path(path).read_text())
    names, oi, coco = [], {}, {}
    for i, c in enumerate(cfg["classes"]):
        names.append(c["name"])
        for n in c.get("openimages") or []:
            if n in oi:
                raise ValueError(f"Open Images class {n!r} mapped twice")
            oi[n] = i
        for n in [c["name"], *(c.get("coco") or []), *(c.get("aliases") or [])]:
            key = _norm(n)
            if key in coco and coco[key] != i:
                raise ValueError(f"name {n!r} maps to two classes")
            coco[key] = i
    if len(set(names)) != len(names):
        raise ValueError("duplicate class names in classes.yaml")
    return ClassConfig(
        names=names,
        openimages=oi,
        coco=coco,
        openimages_generic=set(cfg.get("openimages_generic") or []),
        openimages_negatives=list(cfg.get("openimages_negatives") or []),
        dedup_iou=float(cfg.get("dedup_iou", 0.7)),
        refine=cfg.get("refine") or {},
        conflicts=cfg.get("conflicts") or {},
        openimages_extra=cfg.get("openimages_extra") or {},
        pseudo_labels=cfg.get("pseudo_labels") or {},
    )


# --------------------------------------------------------------------------- boxes
@dataclass
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float
    priority: int = 1  # higher wins when de-duplicating

    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)

    @classmethod
    def from_xyxy(cls, c: int, x1: float, y1: float, x2: float, y2: float, priority: int = 1) -> "Box | None":
        x1, x2 = sorted((min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)))
        y1, y2 = sorted((min(max(y1, 0.0), 1.0), min(max(y2, 0.0), 1.0)))
        w, h = x2 - x1, y2 - y1
        if w <= 1e-3 or h <= 1e-3:
            return None
        return cls(c, (x1 + x2) / 2, (y1 + y2) / 2, w, h, priority)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy()
    bx1, by1, bx2, by2 = b.xyxy()
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def dedup_boxes(boxes: list[Box], iou_thr: float = 0.7) -> list[Box]:
    """Remove duplicate boxes of the same object.

    * Same class + IoU >= thr  -> keep one.
    * A generic box (priority 0) overlapping a kept box of any class -> dropped.
    """
    order = sorted(boxes, key=lambda b: (-b.priority, -(b.w * b.h)))
    kept: list[Box] = []
    for b in order:
        dup = False
        for k in kept:
            if iou(b, k) >= iou_thr and (k.cls == b.cls or b.priority < k.priority):
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def write_labels(path: Path, boxes: Iterable[Box]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def read_labels(path: Path) -> list[Box]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            out.append(Box(int(float(parts[0])), *map(float, parts[1:5])))
    return out


def label_path_for(img_path: Path) -> Path:
    """datasets/x/images/train/a.jpg -> datasets/x/labels/train/a.txt"""
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    else:
        raise ValueError(f"not inside an 'images' directory: {img_path}")
    return Path(*parts).with_suffix(".txt")


def night_copies(root: Path, stem: str) -> list[tuple[Path, Path]]:
    """(image, label) paths of the synthetic night copies of image `stem`, in any split."""
    out = []
    for lbl in sorted((root / "labels").glob(f"*/{glob.escape(stem)}_night.txt")):
        imgs = sorted((root / "images" / lbl.parent.name).glob(f"{glob.escape(lbl.stem)}.*"))
        out.append((imgs[0] if imgs else None, lbl))
    return out


def save_labels_and_night_copies(root: Path, label_path: Path, boxes: list[Box]) -> None:
    """Write labels and keep the night copies of the same image in sync."""
    write_labels(label_path, boxes)
    for _, lbl in night_copies(root, label_path.stem):
        write_labels(lbl, boxes)


def remove_sample(root: Path, img_path: Path) -> None:
    """Delete an image, its label file and its night copies."""
    for night_img, night_lbl in night_copies(root, img_path.stem):
        for f in (night_img, night_lbl):
            if f is not None:
                f.unlink(missing_ok=True)
    label_path_for(img_path).unlink(missing_ok=True)
    img_path.unlink(missing_ok=True)


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


# --------------------------------------------------------------------------- images / io
def save_image(img: np.ndarray, dst: Path, max_side: int = 0, quality: int = 90) -> None:
    if max_side and max(img.shape[:2]) > max_side:
        r = max_side / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * r), round(img.shape[0] * r)), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    if not cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise IOError(f"failed to write {dst}")
    tmp.replace(dst)


def copy_image(src: Path, dst: Path, max_side: int = 0) -> bool:
    if dst.exists():
        return True
    if not max_side and src.suffix.lower() in {".jpg", ".jpeg"}:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    img = cv2.imread(str(src))
    if img is None:
        return False
    save_image(img, dst, max_side)
    return True


def fetch_bytes(url: str, retries: int = 3, timeout: float = 30.0) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "animal-guard-dataset-tool"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network errors of all kinds are retried
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise IOError(f"download failed: {url}: {last}")


def download_image(url: str, dst: Path, max_side: int = 0) -> bool:
    if dst.exists():
        return True
    try:
        data = fetch_bytes(url)
    except IOError:
        return False
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False
    save_image(img, dst, max_side)
    return True


def download_file(url: str, dst: Path) -> Path:
    """Download a (possibly large) file with a simple progress line. Resumes nothing, skips if present."""
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "animal-guard-dataset-tool"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 2:
                last = time.time()
                pct = f"{100 * done / total:5.1f}%" if total else ""
                print(f"  {done / 1e6:8.1f} MB {pct}", flush=True)
    tmp.replace(dst)
    return dst


def parallel_map(fn: Callable, items: list, workers: int = 32, desc: str = "") -> list:
    results = [None] * len(items)
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in cf.as_completed(futs):
            results[futs[fut]] = fut.result()
            done += 1
            if done % 200 == 0 or done == len(items):
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  {desc} {done}/{len(items)} ({rate:.1f}/s)", flush=True)
    return results


def seeded_rng(seed: int) -> random.Random:
    return random.Random(seed)
