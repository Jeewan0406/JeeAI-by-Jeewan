"""Export trained weights for the Raspberry Pi.

    python -m training.export --weights runs/animals/weights/best.pt --imgsz 416
    python -m training.export --weights best.pt --imgsz 320x416     # rectangular (h x w), ~25% faster for 4:3

Produces in models/<name>/:
    <name>_ncnn_model/   model.ncnn.param, model.ncnn.bin, metadata.yaml   <- default for the Pi (fastest)
    <name>.onnx          NMS-free ONNX for onnxruntime (fallback / other devices)
    <name>.pt            the PyTorch weights (for further training / auto-labelling)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from training.common import REPO_ROOT


def parse_imgsz(s: str | int) -> list[int]:
    s = str(s).lower().replace(" ", "")
    if "x" in s:
        h, w = s.split("x")
        return [int(h), int(w)]
    return [int(s), int(s)]


def export(weights: Path, imgsz: str | int = 416, out: Path = REPO_ROOT / "models", name: str = "animals",
           formats: tuple[str, ...] = ("ncnn", "onnx")) -> Path:
    from ultralytics import YOLO

    weights = Path(weights)
    size = parse_imgsz(imgsz)
    dst = Path(out) / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights, dst / f"{name}.pt")
    model = YOLO(str(dst / f"{name}.pt"))
    for fmt in formats:
        kw = {"format": fmt, "imgsz": size}
        if fmt == "onnx":
            # Keep the head mode the model was validated with (as NCNN does). Forcing nms=False
            # switches a fine-tuned YOLO26 to its one-to-one head, which scores differently.
            kw.update(simplify=True)
        produced = Path(model.export(**kw))
        print(f"exported {fmt}: {produced}")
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
    a = ap.parse_args(argv)
    export(a.weights, a.imgsz, a.out, a.name, tuple(a.formats))


if __name__ == "__main__":
    main()
