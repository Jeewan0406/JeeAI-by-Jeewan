#!/usr/bin/env bash
# Install Animal Guard on Raspberry Pi OS (64-bit, Bookworm or newer).
#   bash deploy/install_pi.sh            # install
#   bash deploy/install_pi.sh --service  # also install + start the systemd service
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [ "$(uname -m)" != "aarch64" ]; then
  echo "WARNING: not a 64-bit ARM OS. Use Raspberry Pi OS 64-bit for best speed." >&2
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-picamera2 python3-opencv python3-numpy python3-yaml \
                        python3-gpiozero python3-lgpio alsa-utils

# --system-site-packages: reuse apt's picamera2 / numpy / OpenCV (pip versions break picamera2)
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-pi.txt
.venv/bin/python -m tools.make_sounds

# allow the service user to use GPIO, audio and the camera
sudo usermod -aG gpio,audio,video "$USER" || true

if [ ! -d models/animals/animals_ncnn_model ]; then
  echo
  echo "NOTE: no trained model at models/animals/animals_ncnn_model yet."
  echo "      Train one (README: 'Train the model') and copy the *_ncnn_model folder there."
fi

if [ "${1:-}" = "--service" ]; then
  sed -e "s#__ROOT__#$ROOT#g" -e "s#__USER__#$USER#g" deploy/animal-guard.service \
    | sudo tee /etc/systemd/system/animal-guard.service > /dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable --now animal-guard
  echo "Service started. Logs: journalctl -u animal-guard -f"
fi
echo "Done. Test with:  .venv/bin/python -m animal_guard --dry-run"
