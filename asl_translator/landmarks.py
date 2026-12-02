"""Krok 3 linky: extrakcia 21 klucovych bodov ruky pomocou MediaPipe Hand Landmarker.

Uloha Hand Landmarker pouziva balik dvoch modelov: model detekcie dlane
najde ruku v obraze a model landmarkov na vyrezanom useku urci 21 bodov
ruky. Dalej teda nepracujeme so surovymi pixelmi, ale len s malym
vektorom suradnic, ktory nezavisi od pozadia ani oblecenia.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from asl_translator import config

NUM_LANDMARKS = 21

# Indexy dolezitych bodov (cislovanie podla MediaPipe).
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_TIP = 20
FINGERTIPS = (4, 8, 12, 16, 20)

# Spojnice bodov pre vykreslenie "kostry" ruky.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),  # palec
    (0, 5), (5, 6), (6, 7), (7, 8),  # ukazovak
    (5, 9), (9, 10), (10, 11), (11, 12),  # prostrednik
    (9, 13), (13, 14), (14, 15), (15, 16),  # prstennik
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # malicek + dlan
)


@dataclass
class HandObservation:
    """Jedna najdena ruka v jednej snimke.

    points  - (21, 3) suradnice x, y, z prepocitane tak, aby mali vsetky osi
              rovnaku mierku (x a z sa nasobia pomerom sirka/vyska obrazu).
    image_points - (21, 2) normalizovane suradnice 0..1 na vykreslenie.
    handedness - "Right" alebo "Left" (podla MediaPipe, pre zrkadleny obraz).
    """

    points: np.ndarray
    image_points: np.ndarray
    handedness: str = "Right"
    score: float = 1.0

    @classmethod
    def from_normalized(cls, normalized: np.ndarray, width: int, height: int,
                        handedness: str = "Right", score: float = 1.0) -> "HandObservation":
        """Vytvori pozorovanie ruky z bodov MediaPipe (0..1) a prepocita osi na rovnaku mierku."""
        normalized = np.asarray(normalized, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
        aspect = width / height
        points = normalized.copy()
        points[:, 0] *= aspect
        points[:, 2] *= aspect
        return cls(points=points, image_points=normalized[:, :2].copy(),
                   handedness=handedness, score=score)


def ensure_hand_model(path: Path = config.HAND_LANDMARKER_PATH) -> Path:
    """Stiahne model MediaPipe Hand Landmarker, ak este nie je na disku."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Sťahujem model MediaPipe do {path} …")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(config.HAND_LANDMARKER_URL, tmp)
        tmp.replace(path)
    return path


class HandDetector:
    """Obal nad MediaPipe Hand Landmarker.

    video=True  - rezim pre zivy prenos (vyuziva sledovanie ruky medzi snimkami)
    video=False - rezim pre samostatne obrazky (spracovanie datasetu)
    """

    def __init__(self, model_path: Path = config.HAND_LANDMARKER_PATH, video: bool = True,
                 min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        """Nacita model MediaPipe Hand Landmarker v rezime pre video alebo pre obrazky."""
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._video = video
        self._last_timestamp = -1
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_hand_model(model_path))),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: Optional[int] = None) -> Optional[HandObservation]:
        """Najde ruku v snimke RGB. Vrati None, ak na snimke nie je ziadna ruka."""
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(frame_rgb))
        if self._video:
            # MediaPipe vyzaduje rastuce casove znacky.
            ts = int(timestamp_ms if timestamp_ms is not None else self._last_timestamp + 33)
            ts = max(ts, self._last_timestamp + 1)
            self._last_timestamp = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)

        if not result.hand_landmarks:
            return None
        landmarks = result.hand_landmarks[0]
        normalized = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
        handedness, score = "Right", 1.0
        if result.handedness and result.handedness[0]:
            category = result.handedness[0][0]
            handedness, score = category.category_name, float(category.score)
        h, w = frame_rgb.shape[:2]
        return HandObservation.from_normalized(normalized, w, h, handedness, score)

    def close(self) -> None:
        """Uvolni model MediaPipe z pamate."""
        self._landmarker.close()

    def __enter__(self) -> "HandDetector":
        """Umozni pouzitie v bloku `with` - detektor sa na konci sam zatvori."""
        return self

    def __exit__(self, *exc) -> None:
        """Zatvori detektor pri odchode z bloku `with`."""
        self.close()
