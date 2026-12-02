"""Rozpoznavanie znakov v case: spaja staticky a pohybovy model.

Model vidi kazdu snimku zvlast, ale pouzivatel ukazuje znak dlhsie.
Rozpoznavac preto:
  * vyhladi pravdepodobnosti cez niekolko snimok (menej "blikania"),
  * zapise pismeno az vtedy, ked je stabilne `hold_seconds`,
  * sleduje pohyb ruky - ked sa pohyb skonci, posle posledne snimky
    sekvencnemu modelu (J, Z, slova),
  * pocas pohybu staticke pismena nezapisuje (prechodove tvary ruky
    by sa rozpoznali chybne).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from asl_translator.classifier import DynamicSignClassifier, Prediction, StaticSignClassifier
from asl_translator.config import RecognizerConfig
from asl_translator.features import frame_motion
from asl_translator.landmarks import HandObservation
from asl_translator.signs import NONE

_NEVER = float("-inf")


@dataclass
class RecognitionState:
    hand_present: bool = False
    prediction: Optional[Prediction] = None  # aktualny odhad na zobrazenie
    source: str = ""  # "static" alebo "dynamic"
    hold_progress: float = 0.0  # 0..1 - ako blizko je zapisanie znaku
    hold_remaining: float = 0.0  # kolko sekund este treba znak drzat
    motion: float = 0.0  # nazbierany pohyb v okne
    moving: bool = False
    committed: Optional[str] = None  # znak potvrdeny v tejto snimke
    committed_confidence: float = 0.0


class SignRecognizer:
    def __init__(self, static: Optional[StaticSignClassifier] = None,
                 dynamic: Optional[DynamicSignClassifier] = None,
                 config: Optional[RecognizerConfig] = None):
        """Ulozi modely a prahy a vynuluje vnutorny stav rozpoznavaca."""
        self.static = static
        self.dynamic = dynamic
        self.config = config or RecognizerConfig()
        self.reset()

    # ------------------------------------------------------------------ stav
    def reset(self) -> None:
        """Vymaze historiu snimok a kandidatov - napr. pri prepnuti rezimu."""
        c = self.config
        self._probs: deque[np.ndarray] = deque(maxlen=max(1, c.smoothing_frames))
        self._frames: deque[tuple[np.ndarray, str]] = deque(maxlen=c.window_frames)
        self._motions: deque[float] = deque(maxlen=c.window_frames)
        self._candidate: Optional[str] = None
        self._candidate_since = _NEVER
        self._lost_since: Optional[float] = None  # kedy kandidat docasne vypadol (pohyb, nizka istota)
        self._last_committed: Optional[str] = None
        self._cooldown_until = _NEVER
        self._dynamic_display: Optional[Prediction] = None
        self._dynamic_display_until = _NEVER

    @property
    def has_model(self) -> bool:
        """True, ak je nacitany aspon jeden model."""
        return self.static is not None or self.dynamic is not None

    # ------------------------------------------------------------------ hlavna metoda
    def update(self, hand: Optional[HandObservation], now: float) -> RecognitionState:
        """Spracuje jednu snimku a rozhodne, ci sa ma niektory znak zapisat do textu."""
        if hand is None:
            # Ruka zmizla: vsetko vynulujeme - dalsie rovnake pismeno sa da znova zapisat.
            self._probs.clear()
            self._frames.clear()
            self._motions.clear()
            self._candidate = None
            self._last_committed = None
            return RecognitionState(hand_present=False)

        c = self.config
        self._motions.append(frame_motion(self._frames[-1][0], hand.points) if self._frames else 0.0)
        self._frames.append((hand.points, hand.handedness))
        recent = list(self._motions)[-3:]
        moving = float(np.mean(recent)) > c.still_threshold
        motion = float(sum(max(0.0, m - c.jitter_floor) for m in self._motions))
        state = RecognitionState(hand_present=True, motion=motion, moving=moving)

        # 1) pohybovy znak - vyhodnoti sa na konci pohybu (alebo ked je okno plne)
        if self.dynamic is not None and now >= self._cooldown_until:
            enough = len(self._frames) >= c.min_window_frames and motion >= c.motion_threshold
            if enough and (not moving or len(self._frames) == c.window_frames):
                pred = self.dynamic.predict(list(self._frames))
                if pred.label != NONE and pred.confidence >= c.dynamic_min_confidence:
                    self._commit_dynamic(pred, now, state)
                    return state
                if not moving:
                    # Pohyb nebol ziadny znamy znak - zahodime ho a pokracujeme statickym modelom.
                    self._keep_last_frame()

        # 2) staticky znak - musi byt stabilny urcity cas
        if self.static is not None:
            self._probs.append(self.static.probabilities(hand.points, hand.handedness))
            pred = self.static.prediction_from_probabilities(np.mean(self._probs, axis=0))
            state.prediction, state.source = pred, "static"
            blocked = moving or now < self._cooldown_until or (
                self.dynamic is not None and motion >= c.motion_threshold)
            if blocked or pred.confidence < c.min_confidence or pred.label == NONE:
                # Kratky vypadok (zachvenie ruky, jedna neista snimka) odpocet nevynuluje.
                if self._candidate is not None and self._lost_since is None:
                    self._lost_since = now
                if self._lost_since is not None and now - self._lost_since > c.hold_grace_seconds:
                    self._candidate, self._lost_since = None, None
            else:
                self._lost_since = None
                if pred.label != self._candidate:
                    self._candidate, self._candidate_since = pred.label, now
                required = c.hold_seconds + (c.repeat_extra_seconds if pred.label == self._last_committed else 0.0)
                held = now - self._candidate_since
                state.hold_progress = min(1.0, held / required) if required > 0 else 1.0
                state.hold_remaining = max(0.0, required - held)
                if held >= required:
                    state.committed, state.committed_confidence = pred.label, pred.confidence
                    self._last_committed = pred.label
                    self._candidate_since = now  # pre pripadne zdvojene pismeno

        if self._dynamic_display is not None and now < self._dynamic_display_until:
            state.prediction, state.source = self._dynamic_display, "dynamic"
        return state

    # ------------------------------------------------------------------ pomocne
    def _commit_dynamic(self, pred: Prediction, now: float, state: RecognitionState) -> None:
        """Zapise rozpoznany pohybovy znak a na chvilu pozastavi dalsie rozpoznavanie."""
        c = self.config
        state.prediction, state.source = pred, "dynamic"
        state.committed, state.committed_confidence = pred.label, pred.confidence
        state.hold_progress = 1.0
        self._last_committed = pred.label
        self._cooldown_until = now + c.dynamic_cooldown_seconds
        self._dynamic_display, self._dynamic_display_until = pred, now + c.dynamic_cooldown_seconds
        self._candidate = None
        self._probs.clear()
        self._keep_last_frame()

    def _keep_last_frame(self) -> None:
        """Zahodi historiu pohybu, ponecha len poslednu snimku ako novy zaciatok."""
        last = self._frames[-1] if self._frames else None
        self._frames.clear()
        self._motions.clear()
        if last is not None:
            self._frames.append(last)
            self._motions.append(0.0)
