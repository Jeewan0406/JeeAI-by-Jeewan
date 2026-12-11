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
7. [Speed tuning and Pi 4 setup](#7-speed-tuning-and-pi-4-setup)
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
* **A model shaped like the camera frame.** A square 320×320 input spends 44% of its work on grey
  padding when the camera is 16:9 (and 20% when it is 4:3). The Pi models are exported as
  **192×320 (16:9)** and **256×320 (4:3)**: the same width, so animals keep the same size and the
  accuracy is the same (measured, see [§6](#6-accuracy-what-to-expect-and-how-to-improve-it)), but
  20–40% less work.
* **CPU only.** No AI HAT, Coral stick or GPU is used or needed: everything runs on the four CPU cores.
  (The Raspberry Pi AI Kit / AI HAT needs the PCIe connector of a Pi 5, so a Pi 4 cannot use one anyway.)
* **Width 320 px** is the included preview model. 416 px (the Colab recipe) reaches further but costs about
  1.7× (see [§7](#7-speed-tuning-and-pi-4-setup)).

Measured in this repository (4-core x86 cloud CPU, same runtime code as on the Pi; milliseconds per frame,
including resizing and decoding the result):

| YOLO26n, NCNN, 320 px wide | 1 thread | 4 threads |
|---|---|---|
| Square 320×320 (what it was before) | 22.6 | 15.4 |
| 4:3 camera, 256×320 (`animals_ncnn_model_4x3`) | 18.5 (−18%) | 14.1 |
| **16:9 camera, 192×320 (`animals_ncnn_model`, default)** | **15.1 (−33%)** | **11.5** |
| *(for reference) square 416×416* | *38.0* | *21.9* |

The single-thread column is the better guide for a Pi, because the work there is spread over fewer, slower
cores. A Raspberry Pi 4 is several times slower than this test machine, and **I could not measure on a real
Pi from here.** A rough guess is 50–100 ms per frame, so 10 detections per second or more. For a
deterrent, 2–5 detections per second is plenty (`model.max_fps: 6`). Measure on your own Pi with:

```bash
.venv/bin/python -m tools.benchmark --model models/animals/animals_ncnn_model
.venv/bin/python -m tools.pi_check          # read-only check: 64-bit OS, RAM, heat, power, camera, model
```

---

## 2. Hardware and wiring

| Part | Recommendation | Why |
|---|---|---|
| Computer | Raspberry Pi 4, 4 GB (2 GB works), 64-bit Raspberry Pi OS | |
| Cooling | Heatsink + small fan | Constant AI work heats the CPU past 80 °C, and it then slows itself down |
| Camera | **Raspberry Pi Camera Module 3 NoIR** (or *NoIR Wide*), or any camera with an automatic IR-cut filter (true colours by day, IR at night) | Must see infrared light at night. A NoIR camera looks pink by day: set `night.day_grayscale: true`. Module 3 is 16:9; Camera Module 2 and the HQ Camera are 4:3 (see [§4](#4-install-and-run-on-the-raspberry-pi)) |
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
reliably. With a 416 px wide model (the included preview is 320 px wide: take about a quarter off these distances):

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
python -m training.train --epochs 120 --pi      # trains, evaluates day+night, exports the two Pi models to models/animals/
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

Export options:

```bash
python -m training.export --weights runs/animals/weights/best.pt --pi --imgsz 416   # the two Pi camera models (16:9 and 4:3)
python -m training.export --weights runs/animals/weights/best.pt --imgsz 320x416    # one model, any height x width
```

---

## 4. Install and run on the Raspberry Pi

```bash
git clone <this repository> animal-guard && cd animal-guard
bash deploy/install_pi.sh                     # apt packages, venv, ncnn, sound files
# a preview model is included in models/animals/ (see §6). After training your own,
# replace the folders models/animals/animals_ncnn_model* with the new ones
```

**Pick the model and camera size that match your camera** (`configs/guard.yaml`):

| Camera | `model.path` | `camera.width` × `camera.height` |
|---|---|---|
| Camera Module 3 (16:9), most USB / IP cameras | `models/animals/animals_ncnn_model` (192×320) | 640 × 360 (default) |
| Camera Module 2, HQ Camera (4:3) | `models/animals/animals_ncnn_model_4x3` (256×320) | 640 × 480 |

A mismatch still works, but the program prints a warning: a 4:3 picture on the 16:9 model makes animals 20%
smaller, and a square model wastes up to 44% of its work. The camera's own hardware scaler produces the 640-px
picture for free, so a bigger picture would only cost CPU (copying, motion check, snapshots) and gain nothing:
the model sees 320 px anyway. If the picture at this size shows a clearly smaller field of view than at a
bigger size (the camera chose a cropped sensor mode), set 1280 × 720 (16:9) or 1280 × 960 (4:3); detection works
the same, it just costs more CPU.

Test step by step:

```bash
# 0) check the Pi itself (read-only): 64-bit OS, free RAM, heat, power supply, camera, model
.venv/bin/python -m tools.pi_check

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
trained in this repository **on a CPU only**: 320 px wide input (exported as 192×320 for 16:9 cameras and 256×320 for 4:3 cameras), about 300 Open Images photos per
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
* The two camera-shaped Pi models use the same weights as the square model. On identical crops of the test photos
  (day and synthetic night) the scores match: mAP50 0.591 (square) vs 0.593 (16:9) and 0.657 vs 0.659 (4:3),
  and the 16-bit weights give 0.592. The Pi runtime (NCNN) was checked against PyTorch: identical detections on
  80 of 80 test crops for both models (confidence within 0.015).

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

## 7. Speed tuning and Pi 4 setup

What is already tuned for a Pi 4 (4 GB), CPU only:

| Setting | Effect |
|---|---|
| Camera-shaped model (`--pi`) | 33% less time (16:9) or 18% (4:3) than a square model of the same width, same accuracy (measured in [§1](#1-why-this-model-is-the-efficient-choice)) |
| NCNN, fp16 weight file | Model file 4.8 MB instead of 9.6 MB, same accuracy. A Pi 4 expands it to 32-bit when it loads |
| `camera.width/height: 640×360` | The camera's hardware scaler does the resizing. Per frame the CPU work around the model falls from 8.8 ms to 2.2 ms here (more on a Pi), and a frame is 0.7 MB instead of 3.7 MB |
| `model.max_fps: 6` | At most 6 detector runs per second while something moves. A Pi 4 running flat out gets hot and throttles; this keeps it cool and leaves CPU for the camera. Confirming an animal (2 of 4 runs) still takes about 0.5 s. In the 33 s test the detector ran on 165 of 495 frames and still sounded both alarms |
| `motion.enabled: true` (default) | Detector idles while nothing moves |
| `model.threads: 4` | Use `3` if the camera stutters |
| Memory | The program peaks at about 105 MB (measured), far below the 4 GB. `MemoryMax=1G` in the service file stops a bug from filling the Pi |
| Wider model (`--pi --imgsz 416`) | About 1.7× slower, but reaches about 30% further |

What I would **not** do: **int8 quantisation** (the Pi 4's Cortex-A72 cores have no int8 dot-product
instructions, so the gain is small and the accuracy risk real) and **Vulkan / GPU** (the Pi 4 GPU is not
usable for this).

### Set up the Pi itself

1. **Raspberry Pi OS Lite, 64-bit** (no desktop). The desktop costs about 300 MB of RAM and some CPU. If you
   already have the desktop: `sudo raspi-config` → System Options → Boot → Console.
2. **Heatsink and fan.** Above 80 °C the Pi slows itself down. Check with `vcgencmd get_throttled`:
   `0x0` is good.
3. **Official 5 V / 3 A power supply** and a short, thick cable. Under-voltage also slows the CPU. (The siren
   and IR lamp use their own 12 V supply, [§2](#2-hardware-and-wiring).)
4. Run `.venv/bin/python -m tools.pi_check` (read-only). It lists what to fix.
5. *Optional, with a good fan:* overclock the Pi 4 from 1.5 GHz to 2.0 GHz. In `/boot/firmware/config.txt` add
   `over_voltage_delta=50000` and `arm_freq=2000`, then reboot (check the current Raspberry Pi documentation
   first). This should make detection about 30% faster. I could not test it; if `pi_check` or
   `vcgencmd get_throttled` shows problems, remove the lines.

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
tools/                    benchmark, pi_check (Pi health check), autolabel, make_sounds
deploy/                   install script + systemd service
notebooks/train_colab.ipynb   one-click training on a free GPU
tests/                    pytest suite (python -m pytest)
```

**License note:** training and export use Ultralytics YOLO, which is AGPL-3.0. Models derived
from its weights are covered by that license (or an Ultralytics Enterprise license) if you
distribute them. Personal / on-farm use is not affected.
