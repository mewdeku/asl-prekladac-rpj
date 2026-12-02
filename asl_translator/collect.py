"""Nahravanie vlastnych trenovacich dat z webkamery.

static  - pri podrzani znaku sa uklada kazda n-ta snimka (pismena, I-LOVE-YOU ...)
dynamic - nahravaju sa kratke klipy s pohybom (J, Z, slova, trieda NONE)

Ovladanie: [Medzera] spustit/pozastavit  [N] dalsi znak  [B] predchadzajuci  [Q] koniec
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np

from asl_translator import config
from asl_translator.dataset import append_static_rows, load_clips, load_static, save_clip
from asl_translator.landmarks import HandObservation
from asl_translator.signs import hint_for


@dataclass
class Recorder:
    """Logika nahravania nezavisla od kamery (da sa testovat bez hardveru)."""

    mode: str  # "static" | "dynamic"
    labels: Sequence[str]
    samples: int
    static_path: Path = config.STATIC_DATA_PATH
    dynamic_dir: Path = config.DYNAMIC_DATA_DIR
    every_n: int = 2  # static: uklada sa kazda n-ta snimka
    clip_seconds: float = 1.5  # dynamic: dlzka klipu
    countdown_seconds: float = 1.0
    pause_seconds: float = 0.8
    counts: dict[str, int] = field(default_factory=dict)

    index: int = 0
    active: bool = False
    phase: str = "idle"  # dynamic: idle | countdown | recording | pause
    message: str = ""
    _phase_start: float = 0.0
    _frame_no: int = 0
    _rows: list = field(default_factory=list)
    _clip: list = field(default_factory=list)
    _clip_frames: int = 0

    def __post_init__(self) -> None:
        """Skontroluje rezim, prevedie znaky na velke pismena a pripravi pocitadla vzoriek."""
        if self.mode not in ("static", "dynamic"):
            raise ValueError("mode musí byť 'static' alebo 'dynamic'")
        self.labels = [label.upper() for label in self.labels]
        for label in self.labels:
            self.counts.setdefault(label, 0)

    @property
    def label(self) -> str:
        """Znak, ktory sa prave nahrava."""
        return self.labels[self.index]

    @property
    def done(self) -> bool:
        """True, ked maju vsetky znaky pozadovany pocet vzoriek."""
        return all(self.counts[label] >= self.samples for label in self.labels)

    def toggle(self, now: float) -> None:
        """Spusti alebo pozastavi nahravanie (klaves medzera)."""
        self.active = not self.active
        if self.mode == "dynamic":
            self._set_phase("countdown" if self.active else "idle", now)
            self._clip.clear()
        if not self.active:
            self.flush()

    def select(self, step: int) -> None:
        """Prepne na dalsi (+1) alebo predchadzajuci (-1) znak; nahravanie sa pozastavi."""
        self.flush()
        self.active = False
        self.phase = "idle"
        self.index = (self.index + step) % len(self.labels)

    def flush(self) -> None:
        """Zapise nazbierane staticke vzorky z pamate do CSV suboru."""
        if self._rows:
            append_static_rows(self.static_path, self._rows)
            self._rows = []

    def _set_phase(self, phase: str, now: float) -> None:
        """Zmeni fazu nahravania klipu a zapamata si cas jej zaciatku."""
        self.phase, self._phase_start = phase, now

    def _label_finished(self) -> None:
        """Ukonci aktualny znak a presunie sa na najblizsi znak, ktory este nie je hotovy."""
        self.flush()
        self.active = False
        self.phase = "idle"
        self.message = f"{self.label}: hotovo ({self.counts[self.label]} vzoriek)"
        if not self.done:
            # presun na dalsi nedokonceny znak
            for step in range(1, len(self.labels) + 1):
                nxt = (self.index + step) % len(self.labels)
                if self.counts[self.labels[nxt]] < self.samples:
                    self.index = nxt
                    break

    def update(self, hand: Optional[HandObservation], now: float) -> None:
        """Spracuje jednu snimku: ulozi vzorku (static) alebo riadi odpocet a nahravanie klipu (dynamic)."""
        self._frame_no += 1
        if not self.active:
            return
        if self.mode == "static":
            if hand is not None and self._frame_no % self.every_n == 0:
                self._rows.append((self.label, hand.handedness, hand.points.copy()))
                self.counts[self.label] += 1
                if len(self._rows) >= 50:
                    self.flush()
                if self.counts[self.label] >= self.samples:
                    self._label_finished()
            return

        elapsed = now - self._phase_start
        if self.phase == "countdown" and elapsed >= self.countdown_seconds:
            self._clip, self._clip_frames = [], 0
            self._set_phase("recording", now)
        elif self.phase == "recording":
            self._clip_frames += 1
            if hand is not None:
                self._clip.append((hand.points.copy(), hand.handedness))
            if elapsed >= self.clip_seconds:
                self._finish_clip()
                if self.counts[self.label] >= self.samples:
                    self._label_finished()
                else:
                    self._set_phase("pause", now)
        elif self.phase == "pause" and elapsed >= self.pause_seconds:
            self._set_phase("countdown", now)

    def _finish_clip(self) -> None:
        """Ulozi nahraty klip; ak bola ruka viditelna v malo snimkach, klip zahodi."""
        frames = self._clip
        if len(frames) < 8 or len(frames) < 0.7 * max(1, self._clip_frames):
            self.message = "Klip zahodený – ruka nebola dostatočne viditeľná."
            return
        points = np.stack([p for p, _ in frames])
        save_clip(self.dynamic_dir, self.label, points, [h for _, h in frames])
        self.counts[self.label] += 1
        self.message = f"Uložený klip {self.counts[self.label]}/{self.samples} pre {self.label}"


def existing_counts(mode: str, static_path: Path, dynamic_dir: Path) -> dict[str, int]:
    """Zisti, kolko vzoriek kazdeho znaku uz je ulozenych na disku."""
    try:
        if mode == "static":
            return load_static(static_path).counts() if Path(static_path).exists() else {}
        counts: dict[str, int] = {}
        for label, _, _ in load_clips(dynamic_dir) if Path(dynamic_dir).exists() else []:
            counts[label] = counts.get(label, 0) + 1
        return counts
    except (ValueError, FileNotFoundError):
        return {}


def run_collect(mode: str, labels: Sequence[str], samples: int, source: Union[int, str] = 0,
                static_path: Path = config.STATIC_DATA_PATH, dynamic_dir: Path = config.DYNAMIC_DATA_DIR,
                clip_seconds: float = 1.5, hand_model: Path = config.HAND_LANDMARKER_PATH) -> int:
    """Okno na nahravanie trenovacich dat z webkamery (ovladanie klavesmi)."""
    from asl_translator.camera import Camera
    from asl_translator.landmarks import HandDetector
    from asl_translator.preprocessing import Preprocessor
    from asl_translator.ui import BAD, BLUE, GOOD, HEADER, MUTED, PINK, TEXT, WARN, TextRenderer, _bgr, draw_hand, open_window

    existing = existing_counts(mode, static_path, dynamic_dir)
    rec = Recorder(mode, labels, samples, static_path=static_path, dynamic_dir=dynamic_dir,
                   clip_seconds=clip_seconds,
                   counts={label.upper(): existing.get(label.upper(), 0) for label in labels})
    pre, tr = Preprocessor(), TextRenderer()
    window = "Nahravanie dat"
    start = time.perf_counter()
    with Camera(source) as camera, HandDetector(hand_model, video=True) as detector:
        open_window(window, 960, 540)
        while True:
            frame = camera.read()
            if frame is None:
                break
            now = time.perf_counter() - start
            display, rgb = pre.process(frame)
            hand = detector.detect(rgb, int(now * 1000))
            rec.update(hand, now)
            if hand is not None:
                draw_hand(display, hand, PINK if rec.active else BLUE)

            h = display.shape[0]
            cv2.rectangle(display, (0, 0), (display.shape[1], 118), _bgr(HEADER), -1)
            cv2.rectangle(display, (0, h - 72), (display.shape[1], h), _bgr(HEADER), -1)
            tr.text(f"Znak: {rec.label}   ({rec.counts[rec.label]}/{rec.samples})", (16, 10), 28, TEXT, bold=True)
            tr.text(hint_for(rec.label)[:90], (16, 48), 16, MUTED)
            if mode == "static":
                status = "NAHRÁVAM – podržte znak a jemne ním hýbte" if rec.active else "pozastavené"
            else:
                status = {"idle": "pozastavené", "countdown": "pripravte sa…",
                          "recording": "NAHRÁVAM – urobte pohyb", "pause": "pauza"}[rec.phase]
            tr.text(status, (16, 76), 20, BAD if rec.active and status.startswith("NAHR") else WARN, bold=True)
            tr.text(rec.message, (16, h - 60), 16, TEXT)
            tr.text("[Medzera] štart/pauza   [N] ďalší znak   [B] predchádzajúci   [Q] koniec", (16, h - 32), 16, MUTED)
            cv2.imshow(window, tr.flush(display))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or rec.done:
                break
            if key == ord(" "):
                rec.toggle(now)
            elif key == ord("n"):
                rec.select(+1)
            elif key == ord("b"):
                rec.select(-1)
        rec.flush()
        cv2.destroyAllWindows()
    print("Počty vzoriek:", ", ".join(f"{k}={v}" for k, v in rec.counts.items()))
    return 0
