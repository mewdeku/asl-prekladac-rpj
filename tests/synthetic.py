"""Generator syntetickych ruk na testovanie bez kamery a bez datasetu.

Ruka sa posklada z 21 bodov v rovnakom poradi ako v MediaPipe. Kazdy prst
moze byt vystrety alebo ohnuty - rozne kombinacie tvoria rozlisitelne "znaky".
"""

from __future__ import annotations

import numpy as np

from asl_translator.landmarks import HandObservation

# (vystrety palec, ukazovak, prostrednik, prstennik, malicek)
SHAPES = {
    "A": (True, False, False, False, False),
    "B": (False, True, True, True, True),
    "I": (False, False, False, False, True),
    "L": (True, True, False, False, False),
    "V": (False, True, True, False, False),
    "Y": (True, False, False, False, True),
    "W": (False, True, True, True, False),
}

_BASES = np.array([[-0.35, -0.25], [-0.30, -0.9], [-0.05, -1.0], [0.18, -0.95], [0.38, -0.85]])
_DIRS = np.array([[-0.8, -0.6], [-0.1, -1.0], [0.0, -1.0], [0.1, -1.0], [0.25, -1.0]])


def hand_points(shape: str, rng: np.random.Generator | None = None, center=(0.5, 0.6),
                size: float = 0.12, angle_deg: float = 0.0, noise: float = 0.0) -> np.ndarray:
    """Vrati body (21, 3) v "pomerovych" suradniciach obrazu."""
    extended = SHAPES[shape]
    pts = np.zeros((21, 3), dtype=np.float32)
    for f in range(5):
        base, direction = _BASES[f], _DIRS[f] / np.linalg.norm(_DIRS[f])
        seg = 0.32 if f else 0.28
        pts[1 + 4 * f, :2] = base
        for j in range(1, 4):
            if extended[f]:
                p = base + direction * seg * j
            else:  # ohnuty prst sa zatoci spat k dlani
                bend = direction * seg * (1.2 - 0.35 * j) + np.array([0.0, 0.18 * j])
                p = base + bend * (0.6 if f else 0.8)
            pts[1 + 4 * f + j, :2] = p
            pts[1 + 4 * f + j, 2] = -0.05 * j if extended[f] else -0.12
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts[:, :2] = pts[:, :2] @ rot.T
    pts *= size
    pts[:, 0] += center[0]
    pts[:, 1] += center[1]
    if noise and rng is not None:
        pts += rng.normal(0, noise * size, pts.shape).astype(np.float32)
    return pts


def observation(shape: str, rng=None, handedness: str = "Right", **kw) -> HandObservation:
    """Synteticka ruka zabalena ako HandObservation (ako by ju vratil detektor)."""
    pts = hand_points(shape, rng, **kw)
    return HandObservation(points=pts, image_points=np.clip(pts[:, :2], 0, 1), handedness=handedness)


def random_static_dataset(shapes=("A", "B", "L", "V", "Y"), per_class: int = 80, seed: int = 0):
    """Vzorky s nahodnou polohou, velkostou, natocenim, sumom a rukou (lava = zrkadlova)."""
    from asl_translator.dataset import StaticDataset

    rng = np.random.default_rng(seed)
    points, left, labels = [], [], []
    for shape in shapes:
        for _ in range(per_class):
            is_left = bool(rng.random() < 0.3)
            p = hand_points(shape, rng, center=(rng.uniform(0.3, 1.2), rng.uniform(0.4, 0.8)),
                            size=rng.uniform(0.07, 0.2), angle_deg=rng.uniform(-15, 15), noise=0.03)
            if is_left:
                p[:, 0] = 2 * p[0, 0] - p[:, 0]  # zrkadlovy obraz okolo zapastia
            points.append(p)
            left.append(is_left)
            labels.append(shape)
    return StaticDataset(np.stack(points), np.array(left), np.array(labels))


def trajectory(kind: str, t: np.ndarray) -> np.ndarray:
    """Draha zapastia (v jednotkach velkosti ruky) pre parameter t in [0, 1]."""
    if kind == "J":  # dole a oblukom dolava
        down = np.minimum(t / 0.6, 1.0)
        curve = np.clip((t - 0.6) / 0.4, 0, 1)
        x = -0.9 * np.sin(curve * np.pi / 2)
        y = 1.4 * down + 0.4 * np.sin(curve * np.pi)
        return np.column_stack([x, y])
    if kind == "Z":  # vpravo, sikmo vlavo dole, vpravo
        pts = np.array([[0, 0], [1.4, 0], [0, 1.2], [1.4, 1.2]], dtype=float)
        seg = np.minimum((t * 3).astype(int), 2)
        local = t * 3 - seg
        return pts[seg] + (pts[seg + 1] - pts[seg]) * local[:, None]
    if kind == "NONE":
        return np.column_stack([0.05 * np.sin(t * 7), 0.05 * np.cos(t * 5)])
    raise ValueError(kind)


DYNAMIC_SHAPE = {"J": "I", "Z": "L", "NONE": "B"}


def clip(kind: str, rng: np.random.Generator, frames: int = 36, size: float = 0.12):
    """Synteticky pohybovy klip: tvar ruky sa posuva po drahe znaku (J, Z, NONE)."""
    t = np.linspace(0, 1, frames)
    path = trajectory(kind, t) * size * rng.uniform(0.8, 1.2)
    center = np.array([rng.uniform(0.4, 0.8), rng.uniform(0.3, 0.5)])
    pts = np.stack([hand_points(DYNAMIC_SHAPE[kind], rng, center=center + p, size=size, noise=0.02)
                    for p in path])
    return pts, ["Right"] * frames


def random_clips(kinds=("J", "Z", "NONE"), per_class: int = 25, seed: int = 0):
    """Viac nahodnych klipov pre kazdy druh pohybu (trenovacie data pre testy)."""
    rng = np.random.default_rng(seed)
    return [(k, *clip(k, rng, frames=int(rng.integers(28, 45)))) for k in kinds for _ in range(per_class)]
