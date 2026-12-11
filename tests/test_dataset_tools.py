import json

import cv2
import numpy as np
import pandas as pd
import pytest

from training.common import Box, dedup_boxes, load_class_config, read_labels, write_labels
from training.night_augment import add_night_copies, simulate_ir, simulate_lowlight
from training.sources.coco_import import import_coco
from training.sources.openimages import build_selection
from training.sources.yolo_import import import_yolo


@pytest.fixture(scope="module")
def cc():
    return load_class_config()


def test_class_config(cc):
    assert cc.nc == 19
    assert cc.names[:3] == ["person", "dog", "cat"]
    assert cc.resolve("Cock") == cc.index("rooster")
    assert cc.resolve("water_buffalo") == cc.index("buffalo")
    assert cc.resolve("American Black Bear") == cc.index("bear")
    assert cc.resolve("zebra") is None
    assert cc.openimages["Chicken"] == cc.index("hen")


def test_box_from_xyxy_clips_and_rejects_tiny():
    b = Box.from_xyxy(0, -0.1, 0.2, 0.5, 1.3)
    assert b.xyxy() == pytest.approx((0, 0.2, 0.5, 1.0))
    assert Box.from_xyxy(0, 0.5, 0.5, 0.5001, 0.9) is None


def test_dedup_generic_vs_specific():
    generic_bird = Box.from_xyxy(18, 0.1, 0.1, 0.5, 0.5, priority=0)
    chicken = Box.from_xyxy(16, 0.11, 0.1, 0.5, 0.52, priority=1)
    other = Box.from_xyxy(1, 0.6, 0.6, 0.9, 0.9, priority=1)
    out = dedup_boxes([generic_bird, chicken, other], 0.7)
    assert sorted(b.cls for b in out) == [1, 16]
    # two specific different classes on the same spot are both kept
    assert len(dedup_boxes([Box.from_xyxy(11, .1, .1, .5, .5), Box.from_xyxy(12, .1, .1, .5, .5)], .7)) == 2
    # same class duplicates merge
    assert len(dedup_boxes([Box.from_xyxy(0, .1, .1, .5, .5), Box.from_xyxy(0, .1, .1, .5, .51)], .7)) == 1


def test_label_roundtrip(tmp_path):
    p = tmp_path / "labels" / "a.txt"
    write_labels(p, [Box(3, 0.5, 0.5, 0.2, 0.1)])
    (b,) = read_labels(p)
    assert (b.cls, b.cx, b.w) == (3, 0.5, 0.2)


def test_openimages_selection_balancing():
    rows = []
    for i in range(30):
        rows.append((f"dog{i}", "/m/dog", 0.1, 0.5, 0.1, 0.5, 0, 0))
    for i in range(5):
        rows.append((f"tiger{i}", "/m/tiger", 0.1, 0.5, 0.1, 0.5, 0, 0))
    rows.append(("group", "/m/dog", 0, 1, 0, 1, 1, 0))       # group-of -> image skipped
    rows.append(("toy", "/m/tiger", 0, 1, 0, 1, 0, 1))       # depiction -> skipped
    rows.append(("horse1", "/m/horse", 0, 1, 0, 1, 0, 0))    # negative
    rows.append(("horse2", "/m/horse", 0, 1, 0, 1, 0, 0))
    rows.append(("horse2", "/m/dog", 0, 1, 0, 1, 0, 0))      # has a dog -> not a negative
    df = pd.DataFrame(rows, columns=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf",
                                     "IsDepiction"])
    pos, neg, boxes = build_selection(df, {"/m/dog": 1, "/m/tiger": 5}, {"/m/horse"}, max_per_class=10,
                                      negatives=5, seed=0)
    assert sum(p.startswith("tiger") for p in pos) == 5
    assert sum(p.startswith("dog") or p == "horse2" for p in pos) == 10
    assert "group" not in pos and "toy" not in pos
    assert neg == ["horse1"]

    pos2, _, _ = build_selection(df, {"/m/dog": 1, "/m/tiger": 5}, {"/m/horse"}, max_per_class=10,
                                 negatives=5, seed=0, extra={1: 4})
    assert set(pos) < set(pos2) and len(pos2) == len(pos) + 4


def _img(path, color=(40, 120, 200), size=(120, 160)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((*size, 3), np.uint8)
    img[:] = color
    cv2.imwrite(str(path), img)


def test_yolo_import_mapping_and_drop(tmp_path, cc):
    src = tmp_path / "src"
    (src / "data.yaml").parent.mkdir(parents=True)
    (src / "data.yaml").write_text("names: [Buffalo, rhino, Cock]\n")
    for split in ("train", "valid"):
        _img(src / split / "images" / "a.jpg")
        (src / split / "labels").mkdir(parents=True)
        (src / split / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n2 0.3 0.3 0.1 0.1\n")
        _img(src / split / "images" / "b.jpg")
        (src / split / "labels" / "b.txt").write_text("1 0.5 0.5 0.2 0.2\n")  # rhino -> image dropped
    root = tmp_path / "ds"
    stats = import_yolo(cc, src, root, "rf", repeat=2)
    assert stats["skipped_images"] == 2
    assert sorted(p.name for p in (root / "images" / "train").iterdir()) == ["rf_a.jpg", "rf_a_r1.jpg"]
    assert [p.name for p in (root / "images" / "val").iterdir()] == ["rf_a.jpg"]
    classes = sorted(b.cls for b in read_labels(root / "labels" / "train" / "rf_a.txt"))
    assert classes == sorted([cc.index("buffalo"), cc.index("rooster")])


def test_coco_import_boxes_and_megadetector(tmp_path, cc):
    imgs = tmp_path / "imgs"
    for n in ("a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"):
        _img(imgs / n, size=(100, 200))
    coco = {
        "categories": [{"id": 1, "name": "American Black Bear"}, {"id": 2, "name": "Red Fox"},
                       {"id": 3, "name": "empty"}, {"id": 4, "name": "Wild Boar"}],
        "images": [{"id": i, "file_name": n, "width": 200, "height": 100, "location": "L1", "seq_id": f"s{i}"}
                   for i, n in enumerate(["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"])],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 1, "bbox": [20, 10, 100, 50]},   # boxed bear
            {"id": 2, "image_id": 1, "category_id": 2},                              # fox, image-level only
            {"id": 3, "image_id": 2, "category_id": 3},                              # empty
            {"id": 4, "image_id": 3, "category_id": 4, "bbox": [0, 0, 10, 10]},       # unmapped species
            {"id": 5, "image_id": 4, "category_id": 2},                              # fox but no MD result
        ],
    }
    jp = tmp_path / "coco.json"
    jp.write_text(json.dumps(coco))
    md = tmp_path / "md.json"
    md.write_text(json.dumps({"images": [{"file": "b.jpg", "detections": [
        {"category": "1", "conf": 0.9, "bbox": [0.1, 0.2, 0.3, 0.4]},
        {"category": "2", "conf": 0.8, "bbox": [0.6, 0.1, 0.2, 0.5]},
        {"category": "1", "conf": 0.2, "bbox": [0.0, 0.0, 0.1, 0.1]}]}]}))
    root = tmp_path / "ds"
    stats = import_coco(cc, jp, root, "lila", images_dir=imgs, md_results=md, val_fraction=0, empty_images=5,
                        workers=2)
    assert stats["images"] == 3  # bear, fox(+person via MD), one empty
    labels = {p.stem: read_labels(p) for p in (root / "labels" / "train").iterdir()}
    flat = sorted(cc.names[b.cls] for bs in labels.values() for b in bs)
    assert flat == ["bear", "fox", "person"]
    assert sum(1 for bs in labels.values() if not bs) == 1
    bear_box = next(b for bs in labels.values() for b in bs if b.cls == cc.index("bear"))
    assert bear_box.cx == pytest.approx(0.35) and bear_box.h == pytest.approx(0.5)


def test_night_simulation(tmp_path):
    rng = np.random.default_rng(0)
    img = (np.random.default_rng(1).random((240, 320, 3)) * 255).astype(np.uint8)
    ir = simulate_ir(img, rng)
    assert ir.shape == img.shape and np.array_equal(ir[..., 0], ir[..., 2])
    ll = simulate_lowlight(img, rng)
    assert ll.shape == img.shape and ll.mean() < img.mean()

    root = tmp_path / "ds"
    for i in range(10):
        _img(root / "images" / "train" / f"x{i}.jpg")
        write_labels(root / "labels" / "train" / f"x{i}.txt", [Box(1, .5, .5, .2, .2)])
    _img(root / "images" / "val" / "v.jpg")
    write_labels(root / "labels" / "val" / "v.txt", [])
    stats = add_night_copies(root, fraction=0.5, seed=0)
    assert 1 <= stats["train"] <= 9 and stats["val_night"] == 1
    for p in (root / "images" / "train").glob("*_night.jpg"):
        assert (root / "labels" / "train" / f"{p.stem}.txt").read_text().startswith("1 ")


def _sample(root, split, stem, boxes):
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), np.full((40, 60, 3), 128, np.uint8))
    write_labels(root / "labels" / split / f"{stem}.txt", boxes)


def test_resolve_conflicts(cc):
    from training.clean import resolve_conflicts

    fox, dog, sheep, goat = (cc.index(n) for n in ("fox", "dog", "sheep", "goat"))
    prefer = {(fox, dog)}
    a = Box.from_xyxy(dog, 0.1, 0.1, 0.5, 0.5)
    b = Box.from_xyxy(fox, 0.1, 0.12, 0.5, 0.5)
    c = Box.from_xyxy(dog, 0.6, 0.6, 0.9, 0.9)  # a real dog elsewhere stays
    kept, resolved, unresolved = resolve_conflicts([a, b, c], prefer, 0.6)
    assert [k.cls for k in kept] == [fox, dog] and resolved == [(fox, dog)] and not unresolved
    s, g = Box.from_xyxy(sheep, 0.1, 0.1, 0.5, 0.5), Box.from_xyxy(goat, 0.1, 0.1, 0.5, 0.52)
    assert resolve_conflicts([s, g], prefer, 0.6)[2] == [tuple(sorted((sheep, goat)))]


def test_clean_labels_fixes_drops_and_syncs_night_copies(tmp_path, cc):
    from training.clean import clean_labels

    fox, dog, sheep, goat = (cc.index(n) for n in ("fox", "dog", "sheep", "goat"))
    foxdog = [Box.from_xyxy(dog, 0.1, 0.1, 0.5, 0.5), Box.from_xyxy(fox, 0.1, 0.1, 0.5, 0.5)]
    _sample(tmp_path, "train", "oi_a", foxdog)
    _sample(tmp_path, "train", "oi_b", [Box.from_xyxy(sheep, 0.1, 0.1, 0.5, 0.5),
                                         Box.from_xyxy(goat, 0.1, 0.1, 0.5, 0.5)])
    _sample(tmp_path, "train", "own_c", foxdog)  # own labels are never touched
    add_night_copies(tmp_path, fraction=1.0, seed=0, splits={"train": "train"})
    out = clean_labels(cc, tmp_path)
    assert out["fixed"] == {"fox over dog": 1} and out["dropped_images"] == {"sheep / goat": 1}
    assert [b.cls for b in read_labels(tmp_path / "labels/train/oi_a.txt")] == [fox]
    assert [b.cls for b in read_labels(tmp_path / "labels/train/oi_a_night.txt")] == [fox]
    left = sorted(p.name for p in (tmp_path / "images/train").iterdir())
    assert left == ["oi_a.jpg", "oi_a_night.jpg", "own_c.jpg", "own_c_night.jpg"]
    assert not (tmp_path / "labels/train/oi_b_night.txt").exists()
    assert len(read_labels(tmp_path / "labels/train/own_c.txt")) == 2


def test_merge_missing_person(cc):
    from training.pseudo_label import merge_missing

    person, monkey, elephant = (cc.index(n) for n in ("person", "monkey", "elephant"))
    existing = [Box.from_xyxy(monkey, 0.1, 0.1, 0.4, 0.6), Box.from_xyxy(elephant, 0.5, 0.2, 1.0, 1.0)]
    cands = [Box.from_xyxy(person, 0.11, 0.1, 0.4, 0.62),   # the monkey itself -> skipped
             Box.from_xyxy(person, 0.7, 0.2, 0.8, 0.45),    # mahout on the elephant -> added
             Box.from_xyxy(person, 0.0, 0.0, 0.01, 0.02),   # tiny -> skipped
             Box.from_xyxy(monkey, 0.4, 0.7, 0.5, 0.9)]     # not a target class -> skipped
    add = merge_missing(existing, cands, {person}, 0.3, 0.0005)
    assert len(add) == 1 and add[0].cls == person and add[0].cx == pytest.approx(0.75)
    assert merge_missing(existing + add, cands, {person}, 0.3, 0.0005) == []  # already has a person

    # fill_present: add people Open Images skipped next to a labelled one, but not twice and
    # not inside a same-class "group" box
    labelled = existing + add + [Box.from_xyxy(person, 0.0, 0.6, 0.3, 1.0)]  # group box of a crowd
    more = [Box.from_xyxy(person, 0.7, 0.2, 0.8, 0.46),    # same mahout -> skipped
            Box.from_xyxy(person, 0.45, 0.05, 0.5, 0.15),  # second rider -> added
            Box.from_xyxy(person, 0.05, 0.65, 0.12, 0.9)]  # one person of the crowd -> skipped
    add2 = merge_missing(labelled, more, {person}, 0.3, 0.0005, fill_present=True)
    assert len(add2) == 1 and add2[0].cx == pytest.approx(0.475)


def test_pi_variants_follow_the_camera_shape():
    from training.export import pi_variants

    assert pi_variants(320) == (("_4x3", "256x320"), ("", "192x320"))
    assert pi_variants(416) == (("_4x3", "320x416"), ("", "256x416"))
    assert pi_variants(640) == (("_4x3", "480x640"), ("", "384x640"))
