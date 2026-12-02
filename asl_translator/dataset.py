"""Ukladanie a nacitanie trenovacich dat.

Ukladaju sa "surove" klucove body (nie hotove priznaky), takze sposob
vypoctu priznakov sa da neskor zmenit bez noveho nahravania.

* staticke znaky: jeden CSV subor, riadok = label, handedness, x0, y0, z0 ... z20
* pohybove znaky: priecinok <label>/ so subormi .npz (points: (T, 21, 3), handedness)
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from asl_translator.landmarks import NUM_LANDMARKS

STATIC_HEADER = ["label", "handedness"] + [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in "xyz"]


@dataclass
class StaticDataset:
    points: np.ndarray  # (N, 21, 3)
    is_left: np.ndarray  # (N,) bool
    labels: np.ndarray  # (N,) str

    def __len__(self) -> int:
        """Pocet vzoriek v datasete."""
        return len(self.labels)

    def filter(self, exclude: Iterable[str]) -> "StaticDataset":
        """Vrati novy dataset bez vynechanych znakov (napr. J a Z)."""
        exclude = {e.upper() for e in exclude}
        keep = np.array([label.upper() not in exclude for label in self.labels], dtype=bool)
        return StaticDataset(self.points[keep], self.is_left[keep], self.labels[keep])

    def counts(self) -> dict[str, int]:
        """Pocet vzoriek pre kazdy znak, napr. {'A': 2295, 'B': 2250}."""
        values, counts = np.unique(self.labels, return_counts=True)
        return dict(zip(values.tolist(), counts.tolist()))


def append_static_rows(path: Path, rows: Sequence[tuple[str, str, np.ndarray]]) -> None:
    """Prida riadky (label, handedness, body (21,3)) na koniec CSV suboru."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(STATIC_HEADER)
        for label, handedness, points in rows:
            flat = np.asarray(points, dtype=np.float32).reshape(-1)
            writer.writerow([label, handedness] + [f"{v:.6f}" for v in flat])


def load_static(path: Path) -> StaticDataset:
    """Nacita staticke vzorky (kriticke body ruky) z CSV suboru."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Súbor s dátami neexistuje: {path}")
    labels, hands, values = [], [], []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != STATIC_HEADER:
            raise ValueError(f"Neočakávaná hlavička CSV v {path}")
        for row in reader:
            if not row:
                continue
            labels.append(row[0])
            hands.append(row[1])
            values.append([float(v) for v in row[2:]])
    if not labels:
        raise ValueError(f"Súbor {path} neobsahuje žiadne vzorky.")
    points = np.asarray(values, dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3)
    is_left = np.array([h.lower().startswith("l") for h in hands], dtype=bool)
    return StaticDataset(points, is_left, np.asarray(labels))


def save_clip(root: Path, label: str, points: np.ndarray, handedness: Sequence[str]) -> Path:
    """Ulozi jeden pohybovy klip do priecinka podla znaku pod jedinecnym nazvom."""
    folder = Path(root) / label
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    n = len(list(folder.glob("*.npz")))
    while (path := folder / f"{label}_{stamp}_{n:04d}.npz").exists():
        n += 1
    np.savez_compressed(path, points=np.asarray(points, dtype=np.float32),
                        handedness=np.asarray(list(handedness), dtype="U5"))
    return path


def load_clips(root: Path) -> list[tuple[str, np.ndarray, list[str]]]:
    """Vrati zoznam (label, body (T,21,3), handedness) zo vsetkych podpriecinkov."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Priečinok s pohybovými dátami neexistuje: {root}")
    clips = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for file in sorted(folder.glob("*.npz")):
            with np.load(file, allow_pickle=False) as data:
                clips.append((folder.name, data["points"].astype(np.float32), [str(h) for h in data["handedness"]]))
    return clips
