"""Prevod klucovych bodov ruky na vektor priznakov pre klasifikator.

Normalizacia robi priznaky nezavisle od:
  * polohy ruky v obraze  - suradnice sa pocitaju relativne k zapastiu,
  * vzdialenosti od kamery - delia sa velkostou dlane,
  * ruky (prava/lava)     - lava ruka sa zrkadlovo prevrati na pravu.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from asl_translator.landmarks import INDEX_TIP, MIDDLE_MCP, NUM_LANDMARKS, PINKY_TIP, WRIST

STATIC_FEATURE_DIM = NUM_LANDMARKS * 3  # 63
DYNAMIC_FEATURE_DIM = STATIC_FEATURE_DIM + 3  # + poloha zapastia voci zaciatku pohybu

_EPS = 1e-6


def canonicalize(points: np.ndarray, handedness: str) -> np.ndarray:
    """Lavu ruku zrkadlovo prevrati, aby model videl vzdy "pravu" ruku."""
    points = np.asarray(points, dtype=np.float32).reshape(NUM_LANDMARKS, 3).copy()
    if handedness.lower().startswith("l"):
        points[:, 0] *= -1.0
    return points


def hand_size(points: np.ndarray) -> float:
    """Velkost ruky = vzdialenost zapastia od klbu prostrednika (stabilna pre kazdy tvar ruky)."""
    size = float(np.linalg.norm(points[MIDDLE_MCP, :2] - points[WRIST, :2]))
    if size < _EPS:
        size = float(np.max(np.linalg.norm(points[:, :2] - points[WRIST, :2], axis=1)))
    return max(size, _EPS)


def static_features(points: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """63-rozmerny vektor tvaru ruky."""
    p = canonicalize(points, handedness)
    relative = (p - p[WRIST]) / hand_size(p)
    return relative.reshape(-1).astype(np.float32)


def static_features_batch(points: np.ndarray, is_left: np.ndarray) -> np.ndarray:
    """Rovnake ako `static_features`, ale pre cele pole (N, 21, 3) naraz (rychle trenovanie)."""
    p = np.asarray(points, dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3).copy()
    p[np.asarray(is_left, dtype=bool), :, 0] *= -1.0
    size = np.linalg.norm(p[:, MIDDLE_MCP, :2] - p[:, WRIST, :2], axis=1)
    fallback = np.max(np.linalg.norm(p[:, :, :2] - p[:, WRIST:WRIST + 1, :2], axis=2), axis=1)
    size = np.where(size < _EPS, fallback, size)
    size = np.maximum(size, _EPS)
    relative = (p - p[:, WRIST:WRIST + 1, :]) / size[:, None, None]
    return relative.reshape(len(p), -1).astype(np.float32)


def sequence_features(frames: Sequence[tuple[np.ndarray, str]]) -> np.ndarray:
    """Priznaky pre pohybovy znak: tvar ruky v kazdej snimke + draha zapastia.

    `frames` je zoznam dvojic (body (21,3), handedness). Vysledok ma tvar (T, 66).
    """
    if len(frames) == 0:
        return np.zeros((0, DYNAMIC_FEATURE_DIM), dtype=np.float32)
    first = canonicalize(*frames[0])
    origin, size = first[WRIST], hand_size(first)
    out = np.empty((len(frames), DYNAMIC_FEATURE_DIM), dtype=np.float32)
    for i, (points, handedness) in enumerate(frames):
        p = canonicalize(points, handedness)
        out[i, :STATIC_FEATURE_DIM] = ((p - p[WRIST]) / hand_size(p)).reshape(-1)
        out[i, STATIC_FEATURE_DIM:] = (p[WRIST] - origin) / size
    return out


def resample_sequence(sequence: np.ndarray, length: int) -> np.ndarray:
    """Linearne prevzorkuje sekvenciu (T, F) na pevny pocet snimok (length, F)."""
    sequence = np.asarray(sequence, dtype=np.float32)
    t = sequence.shape[0]
    if t == 0:
        raise ValueError("Prázdnu sekvenciu nie je možné prevzorkovať.")
    if t == 1:
        return np.repeat(sequence, length, axis=0)
    src = np.linspace(0.0, t - 1, num=length)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (src - lo)[:, None].astype(np.float32)
    return (1.0 - w) * sequence[lo] + w * sequence[hi]


def frame_motion(prev: np.ndarray, curr: np.ndarray) -> float:
    """Pohyb medzi dvoma snimkami v jednotkach velkosti ruky.

    Sleduje zapastie a konceky ukazovaka a malicka - presne tie body,
    ktorymi sa "kresli" J (malicek) a Z (ukazovak).
    """
    size = hand_size(curr)
    idx = (WRIST, INDEX_TIP, PINKY_TIP)
    return float(np.max(np.linalg.norm(curr[idx, :2] - prev[idx, :2], axis=1)) / size)


# --------------------------------------------------------------------------- augmentacia
def augment_batch(points: np.ndarray, rng: np.random.Generator, rotation_deg: float = 12.0,
                  scale: float = 0.10, noise: float = 0.008, per_sample: bool = True) -> np.ndarray:
    """Vektorova augmentacia pola (N, 21, 3).

    per_sample=False pouzije jednu transformaciu pre vsetky snimky - tak sa
    augmentuje cely pohybovy klip, aby draha pohybu zostala suvisla.
    """
    p = np.asarray(points, dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3)
    n = len(p) if per_sample else 1
    angle = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg, size=n))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.zeros((n, 3, 3), dtype=np.float32)
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    factor = rng.uniform(1 - scale, 1 + scale, size=(n, 1, 1)).astype(np.float32)
    center = p[:, WRIST:WRIST + 1, :] if per_sample else p[:1, WRIST:WRIST + 1, :]
    out = np.einsum("nij,nkj->nki", rot, p - center) if per_sample else (p - center) @ rot[0].T
    out = out * factor + center
    size = np.linalg.norm(p[:, MIDDLE_MCP, :2] - p[:, WRIST, :2], axis=1)[:, None, None]
    out += rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * noise * size
    return out.astype(np.float32)
