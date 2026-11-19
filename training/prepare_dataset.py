"""Build the training dataset (YOLO format) for the animal detector.

Quick start (recommended recipe, ~30k images, needs ~8 GB disk):

    python -m training.prepare_dataset all --root datasets/animals

Step by step / extra sources:

    python -m training.prepare_dataset openimages --split train --max-per-class 2500 --negatives 1500
    python -m training.prepare_dataset openimages --split validation --max-per-class 250
    python -m training.prepare_dataset african-wildlife
    python -m training.prepare_dataset coco --json ena24.json --images-dir ena24/images --prefix ena24 \
        --map "American Black Bear=bear" --map "White_Tailed_Deer=deer" --map "Red Fox=fox"
    python -m training.prepare_dataset yolo --src my_farm_labels --prefix own --repeat 3
    python -m training.prepare_dataset refine        # hen / rooster, water buffalo
    python -m training.prepare_dataset clean         # same animal labelled twice (fox+dog, sheep+goat)
    python -m training.prepare_dataset pseudo        # add the people Open Images did not box
    python -m training.prepare_dataset night --fraction 0.3
    python -m training.prepare_dataset finalize
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from training.common import DEFAULT_CLASSES, REPO_ROOT, list_images, load_class_config, read_labels


def _parse_map(items: list[str] | None) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--map expects source=target, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def dataset_stats(root: Path, names: list[str]) -> dict:
    stats = {}
    for split_dir in sorted((root / "images").iterdir()) if (root / "images").exists() else []:
        split = split_dir.name
        inst, imgs_with, n_img, n_bg, n_night = Counter(), Counter(), 0, 0, 0
        for img in list_images(split_dir):
            n_img += 1
            n_night += "_night" in img.stem
            boxes = read_labels(root / "labels" / split / f"{img.stem}.txt")
            if not boxes:
                n_bg += 1
            for b in boxes:
                inst[b.cls] += 1
            for c in {b.cls for b in boxes}:
                imgs_with[c] += 1
        stats[split] = {
            "images": n_img, "background": n_bg, "night": n_night,
            "instances": {names[c] if c < len(names) else str(c): inst[c] for c in range(len(names))},
            "images_with": {names[c] if c < len(names) else str(c): imgs_with[c] for c in range(len(names))},
        }
    return stats


def finalize(root: Path, cc) -> Path:
    root = root.resolve()
    data = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(cc.names)},
    }
    out = root / "data.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    if (root / "images" / "val_night").exists():
        night = dict(data, val="images/val_night")
        (root / "data_night.yaml").write_text(yaml.safe_dump(night, sort_keys=False))

    stats = dataset_stats(root, cc.names)
    (root / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    tr, va = stats.get("train", {}), stats.get("val", {})
    print(f"\n{'class':<12}{'train boxes':>12}{'train imgs':>12}{'val boxes':>11}")
    weak = []
    for n in cc.names:
        tb = tr.get("instances", {}).get(n, 0)
        print(f"{n:<12}{tb:>12}{tr.get('images_with', {}).get(n, 0):>12}{va.get('instances', {}).get(n, 0):>11}")
        if tb < 150:
            weak.append(n)
    print(f"train images: {tr.get('images', 0)} (background {tr.get('background', 0)}, night {tr.get('night', 0)})"
          f" | val images: {va.get('images', 0)}")
    if weak:
        print(f"\nWARNING: few training boxes for {weak}. These classes will be weak until you add "
              "your own labelled images (see README, 'Improve accuracy').")
    print(f"\nWrote {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "datasets" / "animals", help="output dataset dir")
    ap.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    ap.add_argument("--cache", type=Path, default=REPO_ROOT / "datasets" / "_cache")
    ap.add_argument("--max-side", type=int, default=640, help="downscale images so the longer side is <= this")
    ap.add_argument("--workers", type=int, default=32, help="parallel downloads")
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("all", help="recommended recipe: Open Images + african-wildlife + refine + clean + "
                                   "pseudo-labels + night + finalize")
    p.add_argument("--max-per-class", type=int, default=2500)
    p.add_argument("--val-per-class", type=int, default=250)
    p.add_argument("--negatives", type=int, default=1500)
    p.add_argument("--night-fraction", type=float, default=0.3)
    p.add_argument("--no-refine", action="store_true")
    p.add_argument("--no-pseudo", action="store_true", help="skip adding missing person boxes")
    p.add_argument("--device", default=None, help="for the refine / pseudo-label models, e.g. 0 or cpu")

    p = sub.add_parser("openimages", help="download a balanced Open Images V7 subset")
    p.add_argument("--split", choices=["train", "validation", "test"], default="train")
    p.add_argument("--dest", choices=["train", "val"], help="default: train for train, val otherwise")
    p.add_argument("--max-per-class", type=int, default=2500)
    p.add_argument("--negatives", type=int, default=0, help="background images (horse, pig, ...)")

    sub.add_parser("african-wildlife", help="add the Ultralytics african-wildlife set (buffalo, elephant)")

    p = sub.add_parser("yolo", help="import a YOLO-format dataset (Roboflow/CVAT export, your own labels)")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--prefix", required=True, help="short unique tag, e.g. own, rf1")
    p.add_argument("--names", help="comma separated class names if the export has no data.yaml")
    p.add_argument("--map", action="append", help="source=target class (target 'none' drops it)")
    p.add_argument("--unmapped", choices=["drop-image", "drop-box"], default="drop-image")
    p.add_argument("--repeat", type=int, default=1, help="oversample training images N times")
    p.add_argument("--dest", choices=["train", "val"])
    p.add_argument("--val-fraction", type=float, default=0.1, help="for flat folders without splits")

    p = sub.add_parser("coco", help="import a COCO-format json (COCO 2017, LILA camera traps, Roboflow)")
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--images-dir", type=Path)
    p.add_argument("--url-template", help="e.g. https://host/path/{file_name}")
    p.add_argument("--map", action="append", help="source=target class (target 'none' drops it)")
    p.add_argument("--unmapped", choices=["drop-image", "drop-box"], default="drop-image")
    p.add_argument("--md-results", type=Path, help="MegaDetector results json for image-level-labelled sets")
    p.add_argument("--md-conf", type=float, default=0.6)
    p.add_argument("--dest", choices=["train", "val"])
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--max-per-class", type=int, default=0)
    p.add_argument("--max-per-seq", type=int, default=3)
    p.add_argument("--empty-images", type=int, default=0, help="keep N empty frames as background")

    p = sub.add_parser("refine", help="split hen/rooster and find buffalo with an ImageNet classifier")
    p.add_argument("--device", default=None)

    sub.add_parser("clean", help="fix animals boxed twice with different labels (fox+dog, sheep+goat)")

    p = sub.add_parser("pseudo", help="add missing person boxes with a COCO detector")
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None, help="COCO detector, default from classes.yaml (yolo26m.pt)")

    p = sub.add_parser("night", help="add synthetic IR / low-light copies")
    p.add_argument("--fraction", type=float, default=0.3)
    p.add_argument("--ir-share", type=float, default=0.8, help="share of IR-style vs dark-colour copies")

    sub.add_parser("finalize", help="write data.yaml + statistics")
    sub.add_parser("stats", help="print dataset statistics")

    a = ap.parse_args(argv)
    cc = load_class_config(a.classes)
    root, cache = a.root, a.cache
    root.mkdir(parents=True, exist_ok=True)

    from training.night_augment import add_night_copies
    from training.sources.coco_import import import_coco
    from training.sources.openimages import import_openimages
    from training.sources.yolo_import import import_african_wildlife, import_yolo

    if a.cmd == "all":
        import_openimages(cc, root, cache / "openimages", "train", None, a.max_per_class, a.negatives,
                          a.max_side, a.workers, a.seed)
        import_openimages(cc, root, cache / "openimages", "validation", None, a.val_per_class, 0,
                          a.max_side, a.workers, a.seed)
        import_african_wildlife(cc, root, cache, a.max_side)
        if not a.no_refine:
            from training.refine import refine_labels
            refine_labels(cc, root, device=a.device)
        from training.clean import clean_labels
        clean_labels(cc, root)
        if not a.no_pseudo:
            from training.pseudo_label import add_missing_labels
            add_missing_labels(cc, root, device=a.device)
        add_night_copies(root, a.night_fraction, seed=a.seed)
        finalize(root, cc)
    elif a.cmd == "openimages":
        import_openimages(cc, root, cache / "openimages", a.split, a.dest, a.max_per_class, a.negatives,
                          a.max_side, a.workers, a.seed)
    elif a.cmd == "african-wildlife":
        import_african_wildlife(cc, root, cache, a.max_side)
    elif a.cmd == "yolo":
        import_yolo(cc, a.src, root, a.prefix, a.names.split(",") if a.names else None, _parse_map(a.map),
                    a.unmapped, a.repeat, a.dest, a.val_fraction, a.max_side, a.seed)
    elif a.cmd == "coco":
        import_coco(cc, a.json, root, a.prefix, a.images_dir, a.url_template, _parse_map(a.map), a.unmapped,
                    a.md_results, a.md_conf, a.dest, a.val_fraction, a.max_per_class, a.max_per_seq,
                    a.empty_images, a.max_side, a.workers, a.seed)
    elif a.cmd == "refine":
        from training.refine import refine_labels
        refine_labels(cc, root, device=a.device)
    elif a.cmd == "clean":
        from training.clean import clean_labels
        clean_labels(cc, root)
    elif a.cmd == "pseudo":
        from training.pseudo_label import add_missing_labels
        add_missing_labels(cc, root, device=a.device, model=a.model)
    elif a.cmd == "night":
        add_night_copies(root, a.fraction, a.ir_share, a.seed)
    elif a.cmd == "finalize":
        finalize(root, cc)
    elif a.cmd == "stats":
        print(json.dumps(dataset_stats(root, cc.names), indent=2))


if __name__ == "__main__":
    main()
