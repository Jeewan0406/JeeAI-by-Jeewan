"""Train the animal detector (YOLO26n by default) and export it for the Raspberry Pi.

    python -m training.train --data datasets/animals/data.yaml            # GPU / Colab
    python -m training.train --data ... --epochs 5 --device cpu --batch 16  # quick CPU smoke test

Why YOLO26n: it is Ultralytics' edge/CPU-oriented model (no DFL, NMS-free head,
small-object-aware label assignment), ~2.4M params / 5-6 GFLOPs at 640 and the
fastest of the current YOLO "nano" models on ARM CPUs. Use --model yolo11n.pt
to compare.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.common import REPO_ROOT


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO_ROOT / "datasets" / "animals" / "data.yaml")
    ap.add_argument("--model", default="yolo26n.pt", help="pretrained start point (COCO weights)")
    ap.add_argument("--imgsz", type=int, default=416, help="train size; also the default export size")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--hours", type=float, default=None, help="train for a time budget instead of --epochs")
    ap.add_argument("--batch", type=int, default=-1, help="-1 = auto (GPU)")
    ap.add_argument("--device", default=None, help="0, cpu, mps ... (default: auto)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--cache", default="disk", help="ram | disk | none")
    ap.add_argument("--project", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--name", default="animals")
    ap.add_argument("--fraction", type=float, default=1.0, help="use only part of the train set")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--pi", action="store_true",
                    help="export the two Raspberry Pi models shaped like a 16:9 and a 4:3 camera (width = --imgsz)")
    ap.add_argument("--export-imgsz", default=None, help="e.g. 320, 416 or 320x416 (h x w)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "models")
    a = ap.parse_args(argv)

    from ultralytics import YOLO

    if a.resume:
        last = a.project / a.name / "weights" / "last.pt"
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(
            data=str(a.data),
            imgsz=a.imgsz,
            epochs=a.epochs,
            time=a.hours,
            batch=a.batch,
            device=a.device,
            workers=a.workers,
            patience=a.patience,
            cache=False if a.cache == "none" else a.cache,
            project=str(a.project),
            name=a.name,
            exist_ok=True,
            fraction=a.fraction,
            cos_lr=True,
            close_mosaic=10,
            hsv_v=0.5,       # stronger brightness jitter: dusk / dawn / overcast
            hsv_s=0.7,
            fliplr=0.5,
            degrees=0.0,     # cameras are mounted level
            scale=0.5,       # animals near and far
            mosaic=1.0,
            mixup=0.05,
            plots=True,
        )

    best = a.project / a.name / "weights" / "best.pt"
    report = evaluate(best, a.data, a.imgsz)
    (a.project / a.name / "day_night_metrics.json").write_text(json.dumps(report, indent=2))

    if not a.no_export:
        from training.export import export

        if a.pi:
            export(best, a.export_imgsz or str(a.imgsz), a.out, name=a.name, formats=("ncnn",), pi=True)
        else:
            export(best, a.export_imgsz or str(a.imgsz), a.out, name=a.name)


def evaluate(weights: Path, data: Path, imgsz: int) -> dict:
    """mAP on the normal val set and on the synthetic-night val set (if present)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = {}
    for tag, yml in (("day", data), ("night", data.with_name("data_night.yaml"))):
        if not yml.exists():
            continue
        m = model.val(data=str(yml), imgsz=imgsz, verbose=False, plots=False, split="val")
        per_class = {model.names[int(c)]: round(float(ap), 3) for c, ap in zip(m.box.ap_class_index, m.box.ap50)}
        out[tag] = {"mAP50": round(float(m.box.map50), 3), "mAP50-95": round(float(m.box.map), 3),
                    "precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3),
                    "AP50_per_class": per_class}
        print(f"[{tag}] mAP50={out[tag]['mAP50']}  mAP50-95={out[tag]['mAP50-95']}")
    return out


if __name__ == "__main__":
    main()
