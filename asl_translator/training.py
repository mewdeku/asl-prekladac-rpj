"""Trenovanie modelov strojoveho ucenia.

Strojove ucenie vytvara model z dat namiesto rucneho pisania pravidiel:
model dostane vela prikladov (klucove body ruky + spravny znak) a sam
sa nauci, ako ich od seba rozlisit. Cast dat (validacna mnozina) sa pri
uceni nepouziva - na nej sa meria, ako presne model funguje na novych datach.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn

from asl_translator import config
from asl_translator.classifier import save_bundle
from asl_translator.dataset import StaticDataset, load_clips, load_static
from asl_translator.features import (
    DYNAMIC_FEATURE_DIM, STATIC_FEATURE_DIM, augment_batch, resample_sequence,
    sequence_features, static_features_batch,
)
from asl_translator.models import build_model


@dataclass
class TrainResult:
    labels: list[str]
    val_accuracy: float
    per_class: dict[str, float]
    confusion: list[list[int]]
    history: list[dict]
    model_path: Path


def stratified_split(labels: np.ndarray, val_fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rozdeli indexy na trenovacie a validacne tak, aby bola kazda trieda zastupena v oboch."""
    train_idx, val_idx = [], []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        if len(idx) >= 2:
            n_val = min(max(n_val, 1), len(idx) - 1)
        else:
            n_val = 0
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return np.array(sorted(train_idx), dtype=int), np.array(sorted(val_idx), dtype=int)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    """Matica zamen: riadok = skutocny znak, stlpec = predpovedany znak."""
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _report(labels: Sequence[str], cm: np.ndarray) -> tuple[float, dict[str, float]]:
    """Z matice zamen vypocita celkovu presnost a presnost pre kazdy znak."""
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total else 0.0
    per_class = {}
    for i, label in enumerate(labels):
        row = cm[i].sum()
        per_class[label] = float(cm[i, i] / row) if row else float("nan")
    return acc, per_class


def _print_summary(labels: Sequence[str], acc: float, per_class: dict[str, float], cm: np.ndarray) -> None:
    """Vypise presnost, najslabsie znaky a najcastejsie zameny."""
    print(f"\nPresnosť: {acc * 100:.2f} %")
    worst = sorted(((v, k) for k, v in per_class.items() if not np.isnan(v)))[:5]
    if worst:
        print("Najslabšie triedy: " + ", ".join(f"{k} {v * 100:.0f} %" for v, k in worst))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1], off.shape))[0][:5]
    pairs = [(labels[a], labels[b], off[a, b]) for a, b in pairs if off[a, b] > 0]
    if pairs:
        print("Najčastejšie zámeny (skutočný → predpovedaný): " + ", ".join(f"{a}→{b} ({n}×)" for a, b, n in pairs))


def _save_metrics(path: Path, result: TrainResult) -> None:
    """Ulozi vysledky trenovania (presnost, matica zamen, priebeh) do JSON suboru."""
    payload = {
        "labels": result.labels, "val_accuracy": result.val_accuracy, "per_class": result.per_class,
        "confusion": result.confusion, "history": result.history,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _plot(history: list[dict], path: Path) -> None:
    """Nakresli graf priebehu trenovania (ak je nainstalovany matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    epochs = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(epochs, [h["loss"] for h in history])
    a1.set_title("Chyba (loss) pri trénovaní")
    a1.set_xlabel("epocha")
    a2.plot(epochs, [h["val_accuracy"] * 100 for h in history], color="green")
    a2.set_title("Presnosť na validačných dátach (%)")
    a2.set_xlabel("epocha")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fit(model: nn.Module, make_train_x, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
         labels: list[str], epochs: int, batch_size: int, lr: float, patience: int, seed: int,
         verbose: bool) -> tuple[nn.Module, float, np.ndarray, list[dict]]:
    """Spolocna trenovacia slucka. `make_train_x(epoch)` vrati (augmentovane) trenovacie priznaky."""
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    yt = torch.from_numpy(y_train.astype(np.int64))
    xv = torch.from_numpy(x_val.astype(np.float32)) if len(x_val) else None
    yv = torch.from_numpy(y_val.astype(np.int64))
    best_score, best_acc, best_state, best_pred, stale = None, float("nan"), None, np.zeros(0, dtype=int), 0
    history = []
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        xt = torch.from_numpy(make_train_x(epoch).astype(np.float32))
        order = torch.randperm(len(xt), generator=gen)
        total, batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:  # BatchNorm potrebuje aspon 2 vzorky
                continue
            optimizer.zero_grad()
            loss = criterion(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        scheduler.step()

        model.eval()
        train_loss = total / max(1, batches)
        if xv is not None:
            with torch.no_grad():
                logits = model(xv)
                val_loss = float(criterion(logits, yv).item())
                pred = logits.argmax(dim=1).numpy()
            acc = float((pred == y_val).mean())
        else:
            pred, acc, val_loss = np.zeros(0, dtype=int), float("nan"), train_loss
        history.append({"epoch": epoch, "loss": train_loss, "val_loss": val_loss, "val_accuracy": acc})
        if verbose:
            print(f"epocha {epoch:3d}/{epochs}  loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
                  f"validácia {acc * 100:6.2f} %")

        # Najlepsi model = najvyssia presnost, pri zhode nizsia validacna chyba.
        score = (0.0 if np.isnan(acc) else acc, -val_loss)
        if best_score is None or score > best_score:
            best_score, best_acc, stale, best_pred = score, acc, 0, pred
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if patience and stale >= patience:
                if verbose:
                    print(f"Predčasné ukončenie – presnosť sa nezlepšila {patience} epôch.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    final_acc = best_acc if len(x_val) else float("nan")
    return model, final_acc, best_pred, history


def _finish(model, architecture, kwargs, labels, y_val, pred, acc, history, out, extra, verbose) -> TrainResult:
    """Vyhodnoti natrenovany model, ulozi ho spolu s metrikami a grafom."""
    cm = confusion_matrix(y_val, pred, len(labels)) if len(y_val) else np.zeros((len(labels),) * 2, int)
    acc_cm, per_class = _report(labels, cm)
    if len(y_val):
        acc = acc_cm
    metrics = {"val_accuracy": acc, "val_samples": int(len(y_val))}
    params = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()
              if not name.endswith("num_batches_tracked")}
    save_bundle(out, architecture, kwargs, labels, params, metrics=metrics, extra=extra)
    result = TrainResult(labels, acc, per_class, cm.tolist(), history, Path(out))
    _save_metrics(Path(out).with_suffix(".metrics.json"), result)
    _plot(history, Path(out).with_suffix(".png"))
    if verbose:
        _print_summary(labels, acc, per_class, cm)
        print(f"Model uložený do {out}")
    return result


# --------------------------------------------------------------------------- staticky model
def train_static(data: StaticDataset | Path = config.STATIC_DATA_PATH, out: Path = config.STATIC_MODEL_PATH,
                 exclude: Iterable[str] = (), epochs: int = 60, batch_size: int = 128, lr: float = 2e-3,
                 val_fraction: float = 0.2, patience: int = 12, augment: bool = True, seed: int = 42,
                 verbose: bool = True) -> TrainResult:
    """Natrenuje model pismen (StaticMLP) zo statickych vzoriek a ulozi ho."""
    dataset = data if isinstance(data, StaticDataset) else load_static(Path(data))
    dataset = dataset.filter(exclude)
    labels = sorted(set(dataset.labels.tolist()))
    if len(labels) < 2:
        raise ValueError("Na trénovanie sú potrebné aspoň 2 rôzne znaky.")
    if verbose:
        print(f"Statický model: {len(dataset)} vzoriek, {len(labels)} tried: {', '.join(labels)}")
    y = np.array([labels.index(label) for label in dataset.labels], dtype=int)
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = stratified_split(y, val_fraction, rng)
    pts_tr, left_tr = dataset.points[tr_idx], dataset.is_left[tr_idx]
    x_val = static_features_batch(dataset.points[va_idx], dataset.is_left[va_idx])

    def make_train_x(epoch: int) -> np.ndarray:
        """Pripravi trenovacie priznaky pre jednu epochu (zakazdym s inou nahodnou augmentaciou)."""
        pts = augment_batch(pts_tr, rng) if augment else pts_tr
        return static_features_batch(pts, left_tr)

    kwargs = {"input_dim": STATIC_FEATURE_DIM, "num_classes": len(labels), "hidden": 256, "dropout": 0.3}
    model = build_model("StaticMLP", **kwargs)
    model, acc, pred, history = _fit(model, make_train_x, y[tr_idx], x_val, y[va_idx], labels,
                                     epochs, batch_size, lr, patience, seed, verbose)
    return _finish(model, "StaticMLP", kwargs, labels, y[va_idx], pred, acc, history, out,
                   {"feature": "static_v1"}, verbose)


# --------------------------------------------------------------------------- pohybovy model
def _clip_features(points: np.ndarray, handedness: list[str], length: int,
                   rng: Optional[np.random.Generator]) -> np.ndarray:
    """Prevedie klip na priznaky pevnej dlzky; pri trenovani ho aj nahodne upravi (augmentacia)."""
    if rng is not None:
        # nahodne orezanie zaciatku/konca (ina rychlost a nacasovanie pohybu)
        t = len(points)
        cut = int(t * 0.15)
        a = int(rng.integers(0, cut + 1)) if cut else 0
        b = t - (int(rng.integers(0, cut + 1)) if cut else 0)
        if b - a >= 4:
            points, handedness = points[a:b], handedness[a:b]
        points = augment_batch(points, rng, per_sample=False)
    frames = list(zip(points, handedness))
    return resample_sequence(sequence_features(frames), length)


def train_dynamic(data_dir: Path = config.DYNAMIC_DATA_DIR, out: Path = config.DYNAMIC_MODEL_PATH,
                  epochs: int = 80, batch_size: int = 32, lr: float = 2e-3, val_fraction: float = 0.2,
                  patience: int = 20, sequence_length: int = config.SEQUENCE_LENGTH, augment: bool = True,
                  seed: int = 42, verbose: bool = True, clips: Optional[list] = None) -> TrainResult:
    """Natrenuje model pohybovych znakov (SequenceGRU) z nahratych klipov a ulozi ho."""
    clips = clips if clips is not None else load_clips(Path(data_dir))
    labels = sorted({label for label, _, _ in clips})
    if len(labels) < 2:
        raise ValueError("Na trénovanie sú potrebné klipy aspoň 2 rôznych znakov (napr. J, Z a NONE).")
    if verbose:
        counts = {label: sum(1 for c in clips if c[0] == label) for label in labels}
        print(f"Pohybový model: {len(clips)} klipov, triedy: " + ", ".join(f"{k} ({v})" for k, v in counts.items()))
    y = np.array([labels.index(label) for label, _, _ in clips], dtype=int)
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = stratified_split(y, val_fraction, rng)
    x_val = np.stack([_clip_features(clips[i][1], clips[i][2], sequence_length, None) for i in va_idx]) \
        if len(va_idx) else np.zeros((0, sequence_length, DYNAMIC_FEATURE_DIM), np.float32)

    def make_train_x(epoch: int) -> np.ndarray:
        """Pripravi augmentovane trenovacie sekvencie pre jednu epochu."""
        return np.stack([_clip_features(clips[i][1], clips[i][2], sequence_length, rng if augment else None)
                         for i in tr_idx])

    kwargs = {"input_dim": DYNAMIC_FEATURE_DIM, "num_classes": len(labels), "hidden": 128,
              "num_layers": 2, "dropout": 0.3}
    model = build_model("SequenceGRU", **kwargs)
    model, acc, pred, history = _fit(model, make_train_x, y[tr_idx], x_val, y[va_idx], labels,
                                     epochs, batch_size, lr, patience, seed, verbose)
    return _finish(model, "SequenceGRU", kwargs, labels, y[va_idx], pred, acc, history, out,
                   {"feature": "dynamic_v1", "sequence_length": sequence_length}, verbose)


# --------------------------------------------------------------------------- vyhodnotenie
def evaluate_static(model_path: Path = config.STATIC_MODEL_PATH, data: StaticDataset | Path = config.STATIC_DATA_PATH,
                    verbose: bool = True) -> dict:
    """Zmeria presnost natrenovaneho modelu na inych datach (napr. nezavisly testovaci dataset).

    Vzorky so znakmi, ktore model nepozna, sa preskocia.
    """
    from asl_translator.classifier import StaticSignClassifier

    clf = StaticSignClassifier.load(model_path)
    dataset = data if isinstance(data, StaticDataset) else load_static(Path(data))
    known = np.array([label in clf.labels for label in dataset.labels], dtype=bool)
    skipped = sorted(set(dataset.labels[~known].tolist()))
    dataset = StaticDataset(dataset.points[known], dataset.is_left[known], dataset.labels[known])
    if len(dataset) == 0:
        raise ValueError("Testovacie dáta neobsahujú žiadny znak, ktorý model pozná.")
    x = static_features_batch(dataset.points, dataset.is_left)
    probs = clf._probabilities(x)
    pred = probs.argmax(axis=1)
    y = np.array([clf.labels.index(label) for label in dataset.labels], dtype=int)
    cm = confusion_matrix(y, pred, len(clf.labels))
    acc, per_class = _report(clf.labels, cm)
    top3 = float(np.mean([y[i] in np.argsort(probs[i])[::-1][:3] for i in range(len(y))]))
    if verbose:
        print(f"Testovacie vzorky: {len(y)}" + (f" (preskočené neznáme triedy: {', '.join(skipped)})" if skipped else ""))
        _print_summary(clf.labels, acc, per_class, cm)
        print(f"Správny znak medzi 3 najpravdepodobnejšími: {top3 * 100:.2f} %")
    return {"accuracy": acc, "top3_accuracy": top3, "per_class": per_class, "confusion": cm.tolist(),
            "samples": int(len(y)), "skipped_labels": skipped}
