"""Krok 2 linky: predspracovanie obrazu.

Digitalny obraz je matica pixelov. OpenCV ho nacitava v poradi farieb BGR,
MediaPipe vsak ocakava RGB - preto je prevod farebneho priestoru sucastou
predspracovania. Dalej sa obraz zmensi (rychlejsie spracovanie), zrkadlovo
otoci (pouzivatel sa vidi ako v zrkadle) a volitelne sa zosvetli a odsumi
(pomaha pri zlom osvetleni).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessorConfig:
    max_width: int = 960  # sirsie snimky sa zmensia na tuto sirku
    mirror: bool = True  # "selfie" pohlad
    enhance_light: bool = False  # vyrovnanie jasu (CLAHE) pri tmavom osvetleni
    denoise: bool = False  # jemne rozmazanie proti sumu kamery


class Preprocessor:
    def __init__(self, config: PreprocessorConfig | None = None):
        """Ulozi nastavenia a pripravi algoritmus CLAHE na vyrovnanie jasu."""
        self.config = config or PreprocessorConfig()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def resize(self, frame: np.ndarray) -> np.ndarray:
        """Zmensi prilis siroku snimku na max_width (rychlejsie spracovanie)."""
        h, w = frame.shape[:2]
        if w <= self.config.max_width:
            return frame
        scale = self.config.max_width / w
        return cv2.resize(frame, (self.config.max_width, round(h * scale)), interpolation=cv2.INTER_AREA)

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """Vyrovna jas v kanali L farebneho priestoru LAB (farby zostanu zachovane)."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        lab = cv2.merge((self._clahe.apply(l_channel), a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def process(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vrati dvojicu (snimka BGR na zobrazenie, snimka RGB pre MediaPipe)."""
        frame = self.resize(frame_bgr)
        if self.config.mirror:
            frame = cv2.flip(frame, 1)
        if self.config.denoise:
            frame = cv2.GaussianBlur(frame, (3, 3), 0)
        if self.config.enhance_light:
            frame = self.enhance(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame, rgb
