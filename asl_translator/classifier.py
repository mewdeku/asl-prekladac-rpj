"""Krok 4 linky: klasifikacia - predtrenovane modely, ktore z priznakov urcia znak.

Model sa uklada ako jeden subor `.npz` (komprimovany archiv NumPy):
    meta          - JSON: architektura, parametre siete, nazvy tried, metriky
    param/<meno>  - vahy siete (polia NumPy)
Subor sa nacitava s allow_pickle=False, takze nemoze spustit cudzi kod.
Na preklad nie je potrebny PyTorch - siete pocita modul inference.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from asl_translator import config
from asl_translator.features import resample_sequence, sequence_features, static_features
from asl_translator.inference import forward, softmax

FORMAT_VERSION = 1


@dataclass
class Prediction:
    """Vysledok klasifikacie: najpravdepodobnejsi znak, jeho istota a dalsie moznosti."""

    label: str
    confidence: float
    top: list[tuple[str, float]] = field(default_factory=list)  # najpravdepodobnejsie triedy


def save_bundle(path: Path, architecture: str, model_kwargs: dict, labels: Sequence[str],
                params: Mapping[str, np.ndarray], metrics: Optional[dict] = None,
                extra: Optional[dict] = None) -> Path:
    """Ulozi model (vahy + metadata) do jedneho suboru .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": FORMAT_VERSION,
        "architecture": architecture,
        "model_kwargs": dict(model_kwargs),
        "labels": list(labels),
        "metrics": dict(metrics or {}),
        "extra": dict(extra or {}),
    }
    arrays = {f"param/{name}": np.asarray(value, dtype=np.float32) for name, value in params.items()}
    with path.open("wb") as fh:  # pri otvorenom subore np.savez nepridava priponu .npz
        np.savez_compressed(fh, meta=np.array(json.dumps(meta)), **arrays)
    return path


def load_bundle(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Nacita model zo suboru .npz. Vrati (metadata, vahy)."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        params = {key[len("param/"):]: data[key] for key in data.files if key.startswith("param/")}
    if meta.get("format") != FORMAT_VERSION:
        raise ValueError(f"Nepodporovana verzia suboru modelu: {path}")
    return meta, params


class _BundleClassifier:
    """Spolocny zaklad pre staticky a pohybovy klasifikator (nacitanie modelu, predikcia)."""

    def __init__(self, meta: dict, params: dict[str, np.ndarray]):
        """Pripravi klasifikator z metadat a vah nacitanych zo suboru."""
        self.architecture: str = meta["architecture"]
        self.model_kwargs: dict = dict(meta["model_kwargs"])
        self.labels: list[str] = list(meta["labels"])
        self.metrics: dict = dict(meta.get("metrics", {}))
        self.extra: dict = dict(meta.get("extra", {}))
        self.params = params

    @classmethod
    def load(cls, path: Path):
        """Nacita model zo suboru; ak subor neexistuje alebo je poskodeny, vyhodi vynimku."""
        return cls(*load_bundle(path))

    @classmethod
    def load_optional(cls, path: Path):
        """Nacita model, ak existuje; inak vrati None (aplikacia bezi aj bez neho)."""
        return cls.load(path) if Path(path).exists() else None

    @property
    def validation_accuracy(self) -> Optional[float]:
        """Presnost modelu na validacnych datach zmerana pri trenovani (0..1) alebo None."""
        return self.metrics.get("val_accuracy")

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        """Spusti siet na davke vstupov a vrati pravdepodobnosti tried."""
        logits = forward(self.architecture, self.params, self.model_kwargs, np.ascontiguousarray(x, dtype=np.float32))
        return softmax(logits)

    def _to_prediction(self, probs: np.ndarray, k: int = 3) -> Prediction:
        """Z pravdepodobnosti vyberie k najpravdepodobnejsich tried."""
        order = np.argsort(probs)[::-1][:k]
        top = [(self.labels[i], float(probs[i])) for i in order]
        return Prediction(label=top[0][0], confidence=top[0][1], top=top)


class StaticSignClassifier(_BundleClassifier):
    """Rozpozna znak prstovej abecedy z jednej snimky."""

    def probabilities(self, points: np.ndarray, handedness: str) -> np.ndarray:
        """Pravdepodobnosti vsetkych tried pre jednu ruku (body 21x3)."""
        return self._probabilities(static_features(points, handedness)[None, :])[0]

    def predict(self, points: np.ndarray, handedness: str) -> Prediction:
        """Rozpozna znak z jednej ruky a vrati vysledok s istotou."""
        return self._to_prediction(self.probabilities(points, handedness))

    def prediction_from_probabilities(self, probs: np.ndarray) -> Prediction:
        """Vytvori vysledok z uz vypocitanych (napr. vyhladenych) pravdepodobnosti."""
        return self._to_prediction(probs)


class DynamicSignClassifier(_BundleClassifier):
    """Rozpozna pohybovy znak (J, Z, slovo) zo sekvencie snimok."""

    @property
    def sequence_length(self) -> int:
        """Pocet snimok, na ktory sa sekvencia prevzorkuje pred vstupom do siete."""
        return int(self.extra.get("sequence_length", config.SEQUENCE_LENGTH))

    def predict(self, frames: Sequence[tuple[np.ndarray, str]]) -> Prediction:
        """Rozpozna pohybovy znak zo zoznamu snimok (body ruky, handedness)."""
        seq = resample_sequence(sequence_features(frames), self.sequence_length)
        return self._to_prediction(self._probabilities(seq[None, :, :])[0])
