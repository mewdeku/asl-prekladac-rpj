"""Krok 1 linky: zachytavanie obrazu z kamery (alebo z videosuboru) pomocou OpenCV."""

from __future__ import annotations

from typing import Optional, Union

import cv2
import numpy as np


class Camera:
    """Tenky obal nad `cv2.VideoCapture`.

    `source` moze byt cislo kamery (0 = predvolena webkamera) alebo cesta
    k videosuboru - to sa hodi na testovanie bez kamery.
    """

    def __init__(self, source: Union[int, str] = 0, width: int = 1280, height: int = 720):
        """Otvori kameru alebo videosubor a nastavi pozadovane rozlisenie kamery."""
        self.source = source
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Nepodarilo sa otvoriť kameru/video '{source}'. "
                "Skontrolujte, či je kamera pripojená a nepoužíva ju iná aplikácia."
            )
        if isinstance(source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    @property
    def is_file(self) -> bool:
        """True, ak sa cita z videosuboru (nie zo zivej kamery)."""
        return not isinstance(self.source, int)

    def read(self) -> Optional[np.ndarray]:
        """Vrati dalsiu snimku vo formate BGR alebo None, ak sa uz neda citat."""
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        """Uvolni kameru, aby ju mohli pouzit ine aplikacie."""
        self._cap.release()

    def __enter__(self) -> "Camera":
        """Umozni pouzitie v bloku `with` - kamera sa na konci sama zatvori."""
        return self

    def __exit__(self, *exc) -> None:
        """Zatvori kameru pri odchode z bloku `with` (aj pri chybe)."""
        self.release()
