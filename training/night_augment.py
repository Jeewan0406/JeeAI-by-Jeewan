"""Night-time image synthesis.

At night a Raspberry Pi NoIR camera + 850 nm IR illuminator produces grey,
noisy images with a bright centre (the IR spot) and dark corners. Without IR,
a normal camera produces dark, noisy, colour-shifted frames. Public datasets
are mostly daylight, so we add synthetic night copies of training images.

Real night images (LILA camera traps, your own captures) are still better:
use this as a supplement, not a replacement.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from training.common import list_images


def _noise(img: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    return img + rng.normal(0.0, sigma, img.shape).astype(np.float32)


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if ok else img


def _vignette(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """IR illuminator spot: bright centre, quadratic fall-off."""
    cx = w * (0.5 + rng.normal(0, 0.08))
    cy = h * (0.5 + rng.normal(0, 0.08))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2) / 0.75
    strength = rng.uniform(0.3, 0.85)
    return 1.0 - strength * np.clip(d, 0, 1) ** 2


def simulate_ir(img: np.ndarray, rng: np.random.Generator, clahe_prob: float = 0.4) -> np.ndarray:
    """Colour image -> plausible 850 nm IR night frame (3-channel grey, uint8).

    clahe_prob: share of frames that also get the CLAHE the runtime applies at night
    (0 gives raw camera-like frames, e.g. to test the runtime enhancement).
    """
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    # Near-IR reflectance correlates best with red (fur, vegetation look bright).
    wr = rng.uniform(0.45, 0.75)
    wg = rng.uniform(0.15, 1.0 - wr)
    wb = max(0.0, 1.0 - wr - wg)
    gray = wr * r + wg * g + wb * b
    gray *= _vignette(*gray.shape, rng)
    gamma = rng.uniform(0.8, 1.7)
    gray = 255.0 * np.clip(gray / 255.0, 0, 1) ** gamma
    gray = gray * rng.uniform(0.6, 1.2) + rng.uniform(-20, 15)
    if rng.random() < 0.5:  # IR over-exposure close to the lamp
        gray = gray * rng.uniform(1.1, 1.5)
    gray = _noise(gray, rng, rng.uniform(3, 14))
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    k = int(rng.choice([0, 0, 3, 5]))
    if k:
        g8 = cv2.GaussianBlur(g8, (k, k), 0)
    if rng.random() < 0.15:  # motion blur from long exposure
        n = int(rng.integers(5, 11))
        kern = np.zeros((n, n), np.float32)
        kern[n // 2, :] = 1.0 / n
        g8 = cv2.filter2D(g8, -1, kern)
    if rng.random() < clahe_prob:  # the runtime applies CLAHE at night; train on both looks
        g8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g8)
    g8 = _jpeg(g8, int(rng.integers(40, 90)))
    return cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)


def simulate_lowlight(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Colour image -> dark, noisy dusk / street-light frame (still colour)."""
    f = img.astype(np.float32) / 255.0
    f = f ** rng.uniform(1.8, 3.2) * rng.uniform(0.25, 0.6)
    tint = np.array([rng.uniform(0.8, 1.2), rng.uniform(0.9, 1.1), rng.uniform(0.7, 1.3)], np.float32)
    f = f * tint
    f = f * 255.0
    f = _noise(f, rng, rng.uniform(4, 12))  # chroma noise (independent per channel)
    out = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return _jpeg(out, int(rng.integers(40, 90)))


def add_night_copies(root: Path, fraction: float = 0.3, ir_share: float = 0.8, seed: int = 0,
                     splits: dict[str, str] | None = None) -> dict:
    """Write `<name>_night.jpg` copies (+ labels) for a random `fraction` of images.

    splits maps source split -> destination split. Default: train -> train, and
    val -> val_night (a separate, all-night validation set used by evaluate.py).
    """
    splits = splits or {"train": "train", "val": "val_night"}
    rng = np.random.default_rng(seed)
    pick = random.Random(seed)
    stats = {}
    for src, dst in splits.items():
        frac = 1.0 if dst.endswith("_night") else fraction
        imgs = [p for p in list_images(root / "images" / src) if "_night" not in p.stem]
        chosen = [p for p in imgs if pick.random() < frac]
        n = 0
        for p in chosen:
            out_img = root / "images" / dst / f"{p.stem}_night.jpg"
            out_lbl = root / "labels" / dst / f"{p.stem}_night.txt"
            if out_img.exists():
                n += 1
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            night = simulate_ir(img, rng) if rng.random() < ir_share else simulate_lowlight(img, rng)
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), night, [cv2.IMWRITE_JPEG_QUALITY, 90])
            src_lbl = root / "labels" / src / f"{p.stem}.txt"
            if src_lbl.exists():
                shutil.copyfile(src_lbl, out_lbl)
            else:
                out_lbl.write_text("")
            n += 1
        stats[dst] = n
        print(f"night copies {src} -> {dst}: {n}")
    return stats
