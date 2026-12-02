"""Spojenie krokov do jednej datovej linky.

    kamera -> predspracovanie obrazu -> extrakcia klucovych bodov ruky -> klasifikacia -> zobrazenie

Linka dostava jednotlive moduly zvonka (dependency injection), takze
v testoch sa da napr. detektor MediaPipe nahradit falosnym detektorom
a kazdy krok sa da vymenit bez zasahu do ostatnych.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from asl_translator.landmarks import HandObservation
from asl_translator.preprocessing import Preprocessor
from asl_translator.recognizer import RecognitionState, SignRecognizer


class Detector(Protocol):
    def detect(self, frame_rgb: np.ndarray, timestamp_ms: Optional[int] = None) -> Optional[HandObservation]:
        """Rozhranie detektora: najde ruku v snimke RGB alebo vrati None."""
        ...


@dataclass
class FrameResult:
    display: np.ndarray  # predspracovana snimka BGR na zobrazenie
    hand: Optional[HandObservation]
    state: RecognitionState


class TranslatorPipeline:
    def __init__(self, preprocessor: Preprocessor, detector: Detector, recognizer: SignRecognizer):
        """Spoji jednotlive kroky linky (predspracovanie, detektor, rozpoznavac)."""
        self.preprocessor = preprocessor
        self.detector = detector
        self.recognizer = recognizer

    def process(self, frame_bgr: np.ndarray, now: float) -> FrameResult:
        """Prezenie jednu snimku celou linkou a vrati obraz na zobrazenie, ruku a stav rozpoznavania."""
        display, rgb = self.preprocessor.process(frame_bgr)
        hand = self.detector.detect(rgb, int(now * 1000))
        state = self.recognizer.update(hand, now)
        return FrameResult(display=display, hand=hand, state=state)
