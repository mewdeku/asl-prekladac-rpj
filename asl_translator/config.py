"""Spolocne nastavenia aplikacie: cesty k suborom a prahy rozpoznavania."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Spustitelny subor (PyInstaller): zabalene subory su v docasnom priecinku sys._MEIPASS,
# zapisovatelne data (nahravky, historia) sa ukladaju vedla spustitelneho suboru.
FROZEN = bool(getattr(sys, "frozen", False))
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT)) if FROZEN else PROJECT_ROOT
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else PROJECT_ROOT


def resource(relative: str) -> Path:
    """Cesta k suboru aplikacie; subor vedla spustitelneho suboru ma prednost pred zabalenym.

    Takto sa da do hotoveho .exe doplnit logo (assets/logo.png) alebo vlastny model
    (models/static_model.npz) bez noveho zostavenia - staci ich polozit vedla .exe.
    """
    user_file = APP_DIR / relative
    if user_file.exists() or not FROZEN:
        return user_file
    return BUNDLE_DIR / relative


MODELS_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
ASSETS_DIR = APP_DIR / "assets"
LOGO_PATH = resource("assets/logo.png")  # logo v hornej liste (PNG, idealne stvorcove s priehladnostou)

HAND_LANDMARKER_PATH = resource("models/hand_landmarker.task")
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

STATIC_MODEL_PATH = resource("models/static_model.npz")
DYNAMIC_MODEL_PATH = resource("models/dynamic_model.npz")

STATIC_DATA_PATH = DATA_DIR / "static_landmarks.csv"
DYNAMIC_DATA_DIR = DATA_DIR / "dynamic"
HISTORY_PATH = DATA_DIR / "history.txt"

# Pocet snimok, na ktory sa prevzorkuje kazdy pohybovy znak (J, Z, slova).
SEQUENCE_LENGTH = 24


@dataclass
class RecognizerConfig:
    """Prahy, ktore urcuju, kedy sa rozpoznany znak "potvrdi" a zapise do textu."""

    # Staticke znaky (prstova abeceda)
    min_confidence: float = 0.70  # minimalna istota modelu
    hold_seconds: float = 2.5  # ako dlho musi byt znak stabilny, kym sa zapise (v aplikacii klavesy +/-)
    repeat_extra_seconds: float = 1.0  # zdvojene pismeno: drzat znak este hold_seconds + toto
    hold_grace_seconds: float = 0.4  # kratsi vypadok znaku (zachvenie ruky) odpocet nevynuluje
    min_hold_seconds: float = 0.5  # rozsah, v ktorom sa da cas podrzania menit klavesmi +/-
    max_hold_seconds: float = 6.0
    smoothing_frames: int = 5  # klzavy priemer pravdepodobnosti

    # Pohybove znaky (J, Z, slova)
    window_frames: int = 30  # dlzka okna, ktore sa posiela sekvencnemu modelu
    min_window_frames: int = 12
    motion_threshold: float = 1.2  # sucet pohybu (v jednotkach velkosti ruky)
    still_threshold: float = 0.04  # pohyb za snimku, pod ktorym ruka "stoji"
    jitter_floor: float = 0.015  # drobne chvenie bodov sa do pohybu nezapocitava
    dynamic_min_confidence: float = 0.75
    dynamic_cooldown_seconds: float = 1.0


@dataclass
class TextConfig:
    """Spravanie skladania pismen do slov a viet."""

    auto_space_seconds: float = 1.5  # bez ruky dlhsie ako toto -> koniec slova
