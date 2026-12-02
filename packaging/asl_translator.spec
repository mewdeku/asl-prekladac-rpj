# -*- mode: python ; coding: utf-8 -*-
# Konfiguracia PyInstaller pre spustitelny subor prekladaca.
# Zostavenie: pyinstaller packaging/asl_translator.spec  (spustit z korena projektu)
# Vysledok:   dist/ASL-prekladac(.exe)   (na macOS aj dist/ASL-prekladac.app)

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent
APP_NAME = "ASL-prekladac"

# Subory, ktore sa pribalia do spustitelneho suboru (zdroj, cielovy priecinok).
datas = [(str(ROOT / "models" / "hand_landmarker.task"), "models")]
for name in ("static_model.npz", "dynamic_model.npz"):
    if (ROOT / "models" / name).exists():
        datas.append((str(ROOT / "models" / name), "models"))
if (ROOT / "assets" / "logo.png").exists():
    datas.append((str(ROOT / "assets" / "logo.png"), "assets"))
datas += collect_data_files("mediapipe", excludes=["**/*.py", "**/examples/**"])

binaries = collect_dynamic_libs("mediapipe")

# Kniznice, ktore aplikacia pri preklade nepotrebuje (zmensenie suboru).
# matplotlib sa vylucit neda - nacitava ho samotny MediaPipe.
excludes = ["torch", "torchvision", "pytest", "IPython", "pandas", "scipy",
            "asl_translator.training", "asl_translator.models"]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["asl_translator.app", "asl_translator.collect", "asl_translator.extract"],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=APP_NAME,
    console=sys.platform.startswith("linux"),  # Windows/macOS: bez ciernej konzoly
    upx=False,
    icon=str(ROOT / "assets" / "icon.ico") if (ROOT / "assets" / "icon.ico").exists() else None,
)

if sys.platform == "darwin":
    app = BUNDLE(
        exe,
        name=f"{APP_NAME}.app",
        bundle_identifier="sk.rpj.aslprekladac",
        info_plist={"NSCameraUsageDescription": "Aplikácia potrebuje kameru na rozpoznávanie posunkov."},
    )
