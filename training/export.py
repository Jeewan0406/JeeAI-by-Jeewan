"""Export trained weights for the Raspberry Pi.

    python -m training.export --weights runs/animals/weights/best.pt --pi --imgsz 416   # Raspberry Pi 4, CPU only
    python -m training.export --weights best.pt --pi --imgsz 320                         # faster, shorter range
    python -m training.export --weights best.pt --imgsz 416                              # one square model
    python -m training.export --weights best.pt --imgsz 192x320                          # one rectangular model (h x w)

--pi writes the two models a Pi camera needs (same accuracy as the square model, less work). --imgsz is the
model width (a multiple of 32); the height follows from the camera shape. For --imgsz 320:
    <name>_ncnn_model       192x320, for 16:9 cameras (Camera Module 3, most USB / IP cameras)   <- default
    <name>_ncnn_model_4x3   256x320, for 4:3 cameras (Camera Module 2, HQ Camera)
For --imgsz 416 they are 256x416 and 320x416.

A square 320x320 model spends 44% of its work on grey padding when the camera is 16:9, and 20% when it
is 4:3. A model shaped like the camera frame (same width, so animals keep the same size) skips that work.

Produces in models/<name>/:
    <name>_ncnn_model/   model.ncnn.param, model.ncnn.bin, metadata.yaml   <- for the Pi (fastest)
    <name>.onnx          ONNX for onnxruntime (fallback / other devices)
    <name>.pt            the PyTorch weights (for further training / auto-labelling)
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

from training.common import REPO_ROOT


def parse_imgsz(s: str | int) -> list[int]:
    s = str(s).lower().replace(" ", "")
    if "x" in s:
        h, w = s.split("x")
        return [int(h), int(w)]
    return [int(s), int(s)]


def _ceil32(x: float) -> int:
    return int(math.ceil(x / 32) * 32)


def pi_variants(width: int) -> tuple[tuple[str, str], ...]:
    """(folder suffix, input size h x w) for the 4:3 and 16:9 Pi cameras. Every export writes to the same
    folder, so the variant with a suffix goes first and is moved away; the plain one goes last."""
    return (("_4x3", f"{_ceil32(width * 3 / 4)}x{width}"), ("", f"{_ceil32(width * 9 / 16)}x{width}"))


def export(weights: Path, imgsz: str | int = 416, out: Path = REPO_ROOT / "models", name: str = "animals",
           formats: tuple[str, ...] = ("ncnn", "onnx"), fp16: bool = True, pi: bool = False) -> Path:
    """fp16: store the NCNN weights as 16-bit numbers. The file is half the size and the same accuracy
    (measured: mAP50 0.592 vs 0.591). A Pi 4 turns them back into 32-bit numbers when it loads the model."""
    from ultralytics import YOLO

    weights = Path(weights)
    dst = Path(out) / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights, dst / f"{name}.pt")
    model = YOLO(str(dst / f"{name}.pt"))
    variants = pi_variants(parse_imgsz(imgsz)[1]) if pi else (("", imgsz),)
    jobs = [(fmt, size, suffix) for fmt in formats for suffix, size in variants]
    for fmt, size, suffix in jobs:
        kw = {"format": fmt, "imgsz": parse_imgsz(size)}
        if fmt == "onnx":
            # Keep the head mode the model was validated with (as NCNN does). Forcing nms=False
            # switches a fine-tuned YOLO26 to its one-to-one head, which scores differently.
            kw.update(simplify=True)
        if fmt == "ncnn" and fp16:
            kw.update(quantize="fp16")
        produced = Path(model.export(**kw))
        if suffix:  # the next export would overwrite the folder: give each shape its own name
            target = produced.with_name(produced.name + suffix)
            shutil.rmtree(target, ignore_errors=True)
            produced = produced.rename(target)
        print(f"exported {fmt} {size}: {produced}")
    print(f"\nModel files are in {dst}. Copy the *_ncnn_model folder to the Pi and point "
          f"configs/guard.yaml -> model.path at it.")
    return dst


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", default="416", help="320 | 416 | 512 | 640 | HxW e.g. 320x416")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "models")
    ap.add_argument("--name", default="animals")
    ap.add_argument("--formats", nargs="+", default=["ncnn", "onnx"])
    ap.add_argument("--pi", action="store_true", help="Raspberry Pi models shaped like a 16:9 and a 4:3 camera (NCNN only); "
                                                  "--imgsz is the model width")
    ap.add_argument("--fp32", action="store_true", help="store NCNN weights as 32-bit (default: 16-bit, half the size)")
    a = ap.parse_args(argv)
    export(a.weights, a.imgsz, a.out, a.name, ("ncnn",) if a.pi else tuple(a.formats), fp16=not a.fp32, pi=a.pi)


if __name__ == "__main__":
    main()
