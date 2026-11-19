# Animal Guard: wildlife detection and deterrent for Raspberry Pi 4 (CPU only)

A camera on a Raspberry Pi 4 watches your field or yard day and night. It recognises
**19 kinds of animals and people** and tells them apart. When a dangerous or crop-raiding
animal shows up (**bear, deer, porcupine, elephant, tiger, leopard, fox, monkey**), it
**switches on a loud siren / sound** to chase it away. Night works with an infrared camera
and infrared light.

```
camera ──► day/night check ──► motion gate ──► YOLO26n (NCNN) ──► filters ──► 2-of-4 frame ──► siren / sound
(NoIR +     (IR lamp on?       (skip detector    19 classes,         (zones,      confirmation      GPIO relay,
 IR lamp)    grey at night)     when static)      ~0.1 s on Pi 4)      size, conf)                    speaker, phone alert
```

| Detected classes (model output) | Deterrent (loud sound) |
|---|---|
| person, dog, cat, cow, ox, buffalo, sheep, goat, hen, rooster, bird | no (logged only) |
| **monkey, elephant, tiger, leopard, deer, bear, fox, porcupine** | **yes** |

You can change which animals trigger the sound in `configs/guard.yaml` without retraining.

---

## Contents
1. [Why this model is the efficient choice](#1-why-this-model-is-the-efficient-choice)
2. [Hardware and wiring](#2-hardware-and-wiring)
3. [Train the model](#3-train-the-model)
4. [Install and run on the Raspberry Pi](#4-install-and-run-on-the-raspberry-pi)
5. [Night detection: how it works](#5-night-detection-how-it-works)
6. [Accuracy: what to expect and how to improve it](#6-accuracy-what-to-expect-and-how-to-improve-it)
7. [Speed tuning](#7-speed-tuning)
8. [Safety and responsible use](#8-safety-and-responsible-use)
9. [Project layout](#9-project-layout)

---

## 1. Why this model is the efficient choice

* **YOLO26n** (Ultralytics, 2026) is a "nano" detector built for edge CPUs. It has about 2.5 M
  parameters and 6 GFLOPs at 640 px, and needs no DFL decoding. Its head was trained to work
  without NMS, and its label assignment is tuned for small objects (useful for distant animals).
  The training starts from COCO weights, which already know people, dogs, cats, birds, sheep,
  cows, elephants and bears.
* **NCNN runtime** is the fastest way to run it on the Pi 4's ARM Cortex-A72 cores. The Pi
  runtime (`animal_guard/`) uses **only `ncnn`, OpenCV, numpy and PyYAML**. It needs no PyTorch, starts
  fast and uses little RAM.
* **The detector does not run when nothing moves.** A motion check takes under 1 ms per frame.
  Without motion the detector runs only once every 2 s. This saves CPU, heat and power.
* **416 px input** is the best balance for a Pi 4. 320 px is faster, 512/640 px reaches
  further (see [§7](#7-speed-tuning)).

Measured in this repository (4-core x86 cloud CPU, same code as on the Pi, 416×416):

| Model / runtime | ms per frame |
|---|---|
| YOLO26n, NCNN, 4 threads | **21.9** |
| YOLO26n, NCNN, 1 thread | 38.0 |
| Included preview model (320×320), NCNN, 4 threads | 16.0 |

A Raspberry Pi 4 is several times slower than this test machine. **Expect about 100–200 ms
per frame at 416 px (5–10 detections per second), and about half that at 320 px.** For a
deterrent, 2–5 detections per second is plenty. Measure on your own Pi with:

```bash
.venv/bin/python -m tools.benchmark --model models/animals/animals_ncnn_model
```

---

## 2. Hardware and wiring

| Part | Recommendation | Why |
|---|---|---|
| Computer | Raspberry Pi 4, 4 GB (2 GB works), 64-bit Raspberry Pi OS | |
| Cooling | Heatsink + small fan | Constant AI work heats the CPU past 80 °C, and it then slows itself down |
| Camera | **Camera with an automatic IR-cut filter** (true colours by day, IR at night), or **Raspberry Pi Camera Module 3 NoIR** (or *NoIR Wide*) | Must see infrared light at night. A NoIR camera looks pink by day: set `night.day_grayscale: true` |
| Night light | **850 nm IR illuminator** with built-in light sensor (12 V, 20–50 m range) | Invisible to most animals, bright for the camera |
| Loud sound, option A | 12 V piezo siren / horn (110–120 dB) + relay module | Simplest, very loud |
| Loud sound, option B | USB sound card / audio jack → 20–50 W amplifier (e.g. TPA3116) → horn speaker | Plays varied sounds (recommended against habituation) |
| Power | 12 V supply for siren + IR lamp, 12 V→5 V/3 A buck converter for the Pi | One cable to the pole |
| Housing | Weatherproof box; **IR lamp outside the box**, not behind the camera window | IR light reflects off the window and blinds the camera |

### Wiring (relay → siren)

```
Raspberry Pi                     Relay module (opto-isolated)           12 V side
pin 2  (5V)   ─────────────────► VCC
pin 6  (GND)  ─────────────────► GND
pin 11 (GPIO17) ───────────────► IN          COM ◄──── +12 V supply
                                             NO  ────► siren (+)     siren (−) ──► 12 V GND
```

* Many cheap relay boards switch ON when the input is LOW. If yours clicks on at boot, set
  `active_high: false` in `configs/guard.yaml`.
* Optional: switch an IR LED board from **GPIO27** through a logic-level MOSFET (`night.ir_led_pin: 27`).
  Not needed if your IR lamp has its own light sensor.
* Never power a siren or IR lamp from the Pi's 5 V pins.

### How far can it see?

An animal needs to be roughly **20 pixels** wide in the model input to be detected
reliably. With the 416 px model:

| Camera | Deer / leopard (~1.5 m long) | Porcupine / fox (~0.7 m) | Elephant (~3 m) |
|---|---|---|---|
| Camera Module 3 (66° view) | ~25 m | ~11 m | ~50 m |
| Camera Module 3 **Wide** (102°) | ~13 m | ~6 m | ~25 m |

At night the range is limited by your IR lamp (typically 15–40 m). Point the camera at the
path animals use to enter, not at the whole field. Use a 512/640 px model for more range.

---

## 3. Train the model

Training needs a GPU. The easiest way is the free **Google Colab** notebook
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb): open it in Colab, choose a T4 GPU and run all cells.
It takes about 20–30 min to download data and 2–4 h to train. You download a zip with the finished model.

On your own PC with an NVIDIA GPU:

```bash
pip install -r requirements-train.txt
python -m training.prepare_dataset all          # ~30k images into datasets/animals (~8 GB)
python -m training.train --epochs 120           # trains, evaluates day+night, exports to models/animals/
```

### Where the training data comes from

| Step | What it does |
|---|---|
| Open Images V7 | Balanced subset: up to 2,500 images per class, with boxes for 17 of the 19 classes |
| Extra people photos | 1,500 more photos that are mainly about people. Without them people appear only as riders and farmers in animal photos, and the model forgets much of what it knew about people (in the preview, person recall fell from 0.61 for the stock COCO model to 0.42) |
| Background images | 1,500 images of horses, pigs, mules, squirrels, rabbits and camels with no target animal. They teach the model "not a cow / not a bear", which cuts false alarms |
| african-wildlife | Real buffalo (and more elephant) boxes |
| Refinement | An ImageNet classifier (YOLO26m-cls) looks at every Open Images "Chicken" box and splits it into **hen / rooster**, and moves "Cattle" boxes it is very sure are **water buffalo** |
| Label clean-up | Some animals are boxed twice with two labels (a fox as "Fox" **and** "Dog", a sheep as "Sheep" **and** "Goat"). Clear cases keep the specific label (fox over dog, leopard over cat); undecidable ones (sheep vs goat) are removed. In the preview data this fixed 98 boxes and removed 109 of ~6,200 images |
| Missing people | Open Images often leaves the farmer next to the cow unlabelled, or boxes one rider on an elephant and skips the second. That teaches the model to ignore people. A COCO detector (YOLO26m) adds the missing person boxes, never on top of an animal box |
| Night copies | 30% of training images get an infrared-style copy: grey, IR-spot vignette, noise, blur, CLAHE. A few get a dark low-light colour copy instead |
| Your own data / camera traps | Strongly recommended, see [§6](#6-accuracy-what-to-expect-and-how-to-improve-it) |

`training.train` reports mAP on normal validation images **and** on a separate all-night
validation set (`day_night_metrics.json`), so you can see how well night works.

Export options (for example a rectangular input that matches a 4:3 camera, about 25% faster):

```bash
python -m training.export --weights runs/animals/weights/best.pt --imgsz 320x416
```

---

## 4. Install and run on the Raspberry Pi

```bash
git clone <this repository> animal-guard && cd animal-guard
bash deploy/install_pi.sh                     # apt packages, venv, ncnn, sound files
# a preview model is included in models/animals/ (see §6). After training your own,
# replace the folder models/animals/animals_ncnn_model/ with the new one
```

Test step by step:

```bash
# 1) does the siren / sound work? (sounds the alarm once for 10 s)
.venv/bin/python -m animal_guard --test-deterrent

# 2) camera + detection, but only log the alarm (no sound), with a live view in the browser:
#    set stream.enabled: true and a password in configs/guard.yaml, then open http://<pi-ip>:8080/
.venv/bin/python -m animal_guard --dry-run

# 3) try a video or a folder of photos (e.g. your own night clips)
.venv/bin/python -m animal_guard --source clip.mp4 --dry-run --save out/
```

Run it for real at every boot:

```bash
bash deploy/install_pi.sh --service
journalctl -u animal-guard -f                 # live log
```

Every alarm is written to `events/events.csv`, with a photo in `events/snapshots/`.
For a phone notification, enable the `command` output in `configs/guard.yaml`
(example uses ntfy.sh; choose your own secret topic name).

### Main settings (`configs/guard.yaml`)

| Setting | Meaning |
|---|---|
| `deterrent.classes` | Animals that trigger the sound |
| `model.class_conf` | Confidence needed per animal. Raise it for an animal that causes false alarms |
| `confirm.min_hits / window` | The animal must be seen in 2 of the last 4 detector runs (removes one-frame false alarms) |
| `deterrent.duration_s / cooldown_s / max_per_hour` | How long the sound plays, the quiet time after it, and an hourly limit |
| `filter.zones / ignore_zones` | Only react inside an area, or ignore an area such as a road |
| `night.mode` | `auto` (recommended), `schedule`, `day`, `night` |
| `capture.enabled` | Save frames from your camera to improve the model ([§6](#6-accuracy-what-to-expect-and-how-to-improve-it)) |

---

## 5. Night detection: how it works

1. **You need infrared light.** No camera sees in true darkness. A NoIR camera plus an
   850 nm IR lamp gives a clear grey picture up to the lamp's range. A normal camera with
   the IR filter only works where there is street light or moonlight.
2. **Automatic day/night switch.** A scene lit by IR has no colour. So "dark **or** colourless"
   means night, and "bright **and** coloured" means day. This stays stable when the IR lamp
   switches on, and needs no extra light sensor. The camera also allows longer exposure at night.
3. **Night input.** Night frames are fed in grey, like the IR training images, and confidence
   thresholds are relaxed slightly (`night.conf_offset`). An optional enhancement
   (`night.enhance: true`: gamma lift + CLAHE local contrast) exists, but it is **off by default**.
   In tests on simulated IR frames it lowered recall a little (0.73 → 0.70, and 0.70 → 0.68 on very
   dark frames), because the model has already learned dark, low-contrast IR pictures.
4. **Night-trained model.** About 1 in 4 training images is a night-style copy (mostly
   infrared-style), and a separate night validation set measures night accuracy.
5. **Best improvement: real night images.** Synthetic IR copies help, but real IR photos are
   better. Use camera-trap datasets and your own camera ([§6](#6-accuracy-what-to-expect-and-how-to-improve-it)).

If switching happens at the wrong time, open the preview stream: it shows `b=` (brightness)
and `s=` (colour saturation). Adjust `night.dark_level` / `night.ir_saturation`, or use
`night.mode: schedule` with fixed times.

Night tips: mount the IR lamp at least 30 cm from the camera (fewer insects in view, no glare).
Keep spider webs off the lens (they glow in IR). Avoid pointing the camera at reflective surfaces.

---

## 6. Accuracy: what to expect and how to improve it

The model is trained on public photos. It will work out of the box, but **the biggest jump
in accuracy comes from images taken by your own camera at your own site, especially at night.**

### Accuracy of the included preview model

`models/animals/` contains a **preview model** so the system works straight away. It was
trained in this repository **on a CPU only**: 320 px input, about 300 Open Images photos per
class plus 600 photos of people, about 5 hours of training in total (the final model
averages the weights of two fine-tuning runs). The full recipe in
[§3](#3-train-the-model) uses about 8× more data and a GPU, and should be clearly better.
Replace the preview with your own trained model when you can.

Measured on 702 held-out photos (1,152 boxes). "Night" is the same photos turned into
synthetic infrared images, not real IR footage.

| Class (**bold** = sound) | AP50 day | AP50 night | Found, day | Found, night | Boxes in test |
|---|---|---|---|---|---|
| person | 0.54 | 0.36 | 0.73 | 0.52 | 168 |
| dog | 0.71 | 0.62 | 0.62 | 0.55 | 34 |
| cat | 0.92 | 0.89 | 0.86 | 0.81 | 40 |
| **monkey** | 0.79 | 0.74 | 0.78 | 0.68 | 54 |
| **elephant** | 0.94 | 0.87 | 0.98 | 0.95 | 225 |
| **tiger** | 0.92 | 0.82 | 1.00 | 1.00 | 15 |
| **leopard** | 0.99 | 0.97 | 0.97 | 0.92 | 41 |
| **deer** | 0.80 | 0.69 | 0.89 | 0.76 | 65 |
| **bear** | 0.84 | 0.78 | 0.82 | 0.76 | 37 |
| **fox** | 0.92 | 0.90 | 0.85 | 0.85 | 43 |
| **porcupine** | 0.96 | 0.96 | 0.96 | 0.92 | 26 |
| cow | 0.21 | 0.14 | 0.50 | 0.12 | 15 |
| ox | 0.67 | 0.49 | 0.75 | 0.69 | 56 |
| buffalo | 0.93 | 0.88 | 0.92 | 0.87 | 157 |
| sheep | 0.62 | 0.38 | 0.78 | 0.67 | 53 |
| goat | 0.44 | 0.33 | 0.55 | 0.36 | 29 |
| hen | 0.54 | 0.45 | 0.75 | 0.56 | 24 |
| rooster | 0.85 | 0.68 | 0.82 | 0.46 | 32 |
| bird | 0.78 | 0.61 | 0.68 | 0.68 | 39 |
| **all** | **0.76** | **0.66** | **0.84** | **0.75** | 1,152 |

* AP50 is the standard detection score (1.0 = every animal found with the right label and no
  false boxes). "Found" is the share of test photos containing the class in which the Pi
  runtime finds it (confidence 0.35, night 0.30), the closest number to "does it trigger".
* All deterrent animals score 0.79 or higher by day and 0.69 or higher at night (AP50). The
  2-of-4 frame confirmation should lift the real trigger rate further, because an animal that stays in
  view gets several chances.
* Weak spots of the preview: **cow** (only 15 test boxes and few clean training photos), **goat**
  vs sheep, **people** that are small or partly hidden, and a few odd mistakes (a close-up of a
  shaggy white dog called "bird"; a wild bighorn sheep called "deer").
* Small classes (tiger, cow: 15 boxes each) have noisy scores; ±0.1 is normal.
* The Pi runtime (NCNN) was checked against PyTorch: identical detections on 60 of 60 test photos.

### Honest limits of the public data

| Class | Limitation | Fix |
|---|---|---|
| **ox vs cow** | No public dataset labels "ox". Open Images "Bull" is used for ox, which is close but not the same as your local working oxen | Label 100–300 photos of your oxen and cows |
| **hen vs rooster** | Split automatically by an ImageNet classifier. This works well (checked visually) but is not perfect | Add your own photos of your hens and roosters |
| **buffalo** | Mostly African buffalo photos, plus a few water buffalo found by the classifier | Add photos of water buffalo |
| **porcupine** | Many Open Images "porcupine" photos are really hedgehogs | Add camera-trap photos of crested porcupines (mostly seen at night) |
| **leopard** | A few cheetahs are labelled as leopards | Harmless for deterrence |
| **sheep vs goat** | Open Images sometimes labels the same animal as both; such photos are removed, but the two still get mixed up more than other pairs | Add your own photos of your sheep and goats |
| **people far away** | A person smaller than ~20 px in the model input is often missed (more often at 320 px than at 416 px) | Use 416 px or larger if `suppress_if_person` matters at your site |
| **all wild animals at night** | Few real IR images in Open Images | Camera-trap data (below) + your own captures |

### The improvement loop (recommended for the first weeks)

```bash
# on the Pi: set capture.enabled: true -> frames + model guesses are saved in capture/
# on your PC: correct the boxes in CVAT, Label Studio or Roboflow (import as YOLO format).
# You can also pre-label any folder of photos (phone photos of your oxen, hens, etc.):
python -m tools.autolabel --model models/animals/animals_ncnn_model --images my_photos/ --out my_labels/

# add them to the dataset (oversampled x3) and retrain
python -m training.prepare_dataset yolo --src my_labels --prefix own --repeat 3
python -m training.prepare_dataset night && python -m training.prepare_dataset finalize
python -m training.train --model runs/animals/weights/best.pt --epochs 60
```

Also save some frames of the **empty scene** (day and night, rain, wind in the trees). Empty
frames have no label file entries and teach the model what is *not* an animal.

### Real night images: camera-trap datasets

[LILA BC](https://lila.science) hosts free camera-trap datasets with millions of real
infrared night images. Datasets with species-level boxes import directly:

```bash
python -m training.prepare_dataset coco --json <dataset>.json --images-dir <images> --prefix <tag> \
    --empty-images 500
```

* Category names are mapped to our classes through the aliases in `configs/classes.yaml`.
  The command prints the mapping. Add `--map "Their Name=our_class"` for anything it misses.
* Datasets with only image-level species labels can use MegaDetector boxes:
  `--md-results <megadetector_output>.json`.
* Bursts of near-identical frames are thinned (`--max-per-seq 3`), and the train/val split is
  made per camera location, so validation scores are honest.

Useful LILA sets: Snapshot Serengeti (buffalo, elephant, leopard, porcupine, monkeys),
WCS Camera Traps (tiger, leopard, elephant, deer in Asia), SWG Camera Traps (Southeast Asian
species), ENA24-detection (black bear, deer, fox, chicken, dog, cat). Any YOLO-format export
(for example from Roboflow Universe) imports with `prepare_dataset yolo`.

### Adding a new animal (e.g. wild boar, rhino, nilgai)
Append it to the **end** of `configs/classes.yaml` (with `openimages: [Pig]` or your own data),
rebuild the dataset and retrain. Then add it to `deterrent.classes` if it should trigger the sound.

---

## 7. Speed tuning

| Change | Effect |
|---|---|
| `--imgsz 320` at export (and training) | ~1.7× faster than 416, shorter detection range |
| `--imgsz 320x416` (4:3 camera) / `256x416` (16:9) | Same range as 416, ~25–40% faster (no wasted padding) |
| `motion.enabled: true` (default) | Detector idles while nothing moves |
| `model.threads: 3` | Leaves a core free, if the camera stutters |
| Heatsink + fan | Prevents thermal throttling (watch the `cpu=` value in the log) |

---

## 8. Safety and responsible use

* **Elephants:** sound can work, but a cornered or habituated elephant may charge. Never rely on
  this system for human safety. Combine it with fences and community early warning, and follow
  your local wildlife department's advice.
* **Habituation:** animals get used to any single sound. Use several sounds (`files:`), add real
  recordings (dog barks, firecrackers, human shouting, bee buzzing for elephants), and keep the
  `cooldown_s` and `max_per_hour` limits.
* **Protected species:** tigers, leopards, bears and elephants are protected in most countries.
  This system only *scares* animals. Check your local rules on deterrent devices and noise.
* **Neighbours:** use `filter.zones` and `max_per_hour` to avoid needless alarms.
  `suppress_if_person: true` keeps it quiet while people are in view.
* The alarm always switches off when the program stops (Ctrl-C, service stop, crash).

---

## 9. Project layout

```
configs/classes.yaml      class list, data sources, label refinement rules
configs/guard.yaml        runtime settings for the Pi
animal_guard/             Pi runtime (no PyTorch): detector, camera, night, motion, deterrent, events, stream
training/                 dataset building (Open Images, YOLO, COCO/LILA importers), refinement,
                          label clean-up, missing-person labels, night synthesis, training, export
tools/                    benchmark, autolabel, make_sounds
deploy/                   install script + systemd service
notebooks/train_colab.ipynb   one-click training on a free GPU
tests/                    pytest suite (python -m pytest)
```

**License note:** training and export use Ultralytics YOLO, which is AGPL-3.0. Models derived
from its weights are covered by that license (or an Ultralytics Enterprise license) if you
distribute them. Personal / on-farm use is not affected.
