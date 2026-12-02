#!/usr/bin/env bash
# Zostavi spustitelny subor dist/ASL-prekladac (Linux) alebo dist/ASL-prekladac.app (macOS).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv-build ] || python3 -m venv .venv-build
source .venv-build/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-build.txt
python -m pip uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true
python -m pip install --force-reinstall --no-deps opencv-contrib-python
[ -f models/hand_landmarker.task ] || python -c "from asl_translator.landmarks import ensure_hand_model; ensure_hand_model()"
pyinstaller --noconfirm --clean packaging/asl_translator.spec
echo "Hotovo: dist/"
