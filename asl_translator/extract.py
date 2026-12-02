"""Spracovanie obrazkoveho datasetu (napr. Kaggle "ASL Alphabet") na klucove body.

Ocakavana struktura:  <priecinok>/<ZNAK>/*.jpg   (A/, B/, ..., space/, del/, nothing/)
Na obrazky sa spusti MediaPipe; obrazky bez najdenej ruky sa preskocia.
"""

from __future__ import annotations

import multiprocessing
import os
import random
from pathlib import Path
from typing import Iterable, Optional

import cv2

from asl_translator import config
from asl_translator.dataset import append_static_rows
from asl_translator.landmarks import HandDetector, ensure_hand_model
from asl_translator.signs import DELETE, SPACE

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
LABEL_ALIASES = {"space": SPACE, "del": DELETE, "delete": DELETE, "nothing": None}


def normalize_label(folder_name: str) -> Optional[str]:
    """Nazov priecinka -> label. Vrati None pre triedy bez ruky (napr. "nothing")."""
    key = folder_name.strip().lower()
    if key in LABEL_ALIASES:
        return LABEL_ALIASES[key]
    return folder_name.strip().upper()


_worker_detector = None


def _init_worker(hand_model: str, min_confidence: float) -> None:
    """Pripravi detektor MediaPipe v kazdom paralelnom procese (spusti sa raz na proces)."""
    global _worker_detector
    _worker_detector = HandDetector(Path(hand_model), video=False, min_detection_confidence=min_confidence)


def _process_chunk(task: tuple[str, list[str]]) -> tuple[str, int, list]:
    """Spracuje davku obrazkov jedneho znaku (bezi v samostatnom procese)."""
    label, files = task
    rows = []
    for file in files:
        image = cv2.imread(file)
        if image is None:
            continue
        hand = _worker_detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if hand is not None:
            rows.append((label, hand.handedness, hand.points))
    return label, len(files), rows


def extract_images(images_dir: Path, out_csv: Path = config.STATIC_DATA_PATH,
                   exclude: Iterable[str] = ("J", "Z"), limit: Optional[int] = None,
                   hand_model: Path = config.HAND_LANDMARKER_PATH, seed: int = 0,
                   min_confidence: float = 0.3, workers: Optional[int] = None,
                   chunk_size: int = 100) -> dict[str, int]:
    """Na fotkach z datasetu je ruka casto velka a orezana, preto sa pouziva nizsi
    prah detekcie (0,3) nez pri zivom obraze. Obrazky sa spracuvaju paralelne."""
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Priečinok s obrázkami neexistuje: {images_dir}")
    exclude = {e.upper() for e in exclude}
    folders = sorted(p for p in images_dir.iterdir() if p.is_dir())
    if not folders:
        raise ValueError(f"V {images_dir} nie sú žiadne podpriečinky so znakmi.")

    rng = random.Random(seed)
    tasks: list[tuple[str, list[str]]] = []
    totals: dict[str, int] = {}
    for folder in folders:
        label = normalize_label(folder.name)
        if label is None or label.upper() in exclude:
            print(f"  preskakujem {folder.name}")
            continue
        files = sorted(str(f) for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        rng.shuffle(files)
        if limit:
            files = files[:limit]
        totals[label] = len(files)
        tasks += [(label, files[i:i + chunk_size]) for i in range(0, len(files), chunk_size)]

    ensure_hand_model(hand_model)
    workers = max(1, min(workers or os.cpu_count() or 1, len(tasks) or 1))
    rows: dict[str, list] = {label: [] for label in totals}
    seen: dict[str, int] = {label: 0 for label in totals}
    done = 0
    with multiprocessing.get_context("spawn").Pool(
            workers, initializer=_init_worker, initargs=(str(hand_model), min_confidence)) as pool:
        for label, n, chunk_rows in pool.imap_unordered(_process_chunk, tasks):
            rows[label] += chunk_rows
            seen[label] += n
            done += n
            print(f"  spracované {done}/{sum(totals.values())} obrázkov", end="\r", flush=True)
    print()

    stats: dict[str, int] = {}
    for label in sorted(rows):
        append_static_rows(out_csv, rows[label])
        stats[label] = len(rows[label])
        print(f"  {label}: {stats[label]}/{totals[label]} obrázkov s rukou")
    print(f"Hotovo – {sum(stats.values())} vzoriek uložených do {out_csv}")
    return stats
