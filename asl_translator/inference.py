"""Vypocet neuronovych sieti (inferencia) v cistom NumPy.

PyTorch sa pouziva len na trenovanie. Aplikacia pri preklade pocita
siete StaticMLP a SequenceGRU sama pomocou NumPy - vdaka tomu nepotrebuje
kniznicu PyTorch (stovky MB) a spustitelny subor je vyrazne mensi.
Vysledky su rovnake ako v PyTorch (overuje test tests/test_inference.py).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-5  # rovnaka hodnota ako v nn.BatchNorm1d a nn.LayerNorm


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Logisticka funkcia 1 / (1 + e^-x), numericky stabilna aj pre velke zaporne x."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _linear(x: np.ndarray, params: dict, name: str) -> np.ndarray:
    """Plne prepojena vrstva: x @ W^T + b (rovnako ako nn.Linear)."""
    return x @ params[f"{name}.weight"].T + params[f"{name}.bias"]


def _batch_norm(x: np.ndarray, params: dict, name: str) -> np.ndarray:
    """BatchNorm v rezime vyhodnocovania - pouziva priemer a rozptyl ulozene pri trenovani."""
    mean, var = params[f"{name}.running_mean"], params[f"{name}.running_var"]
    return (x - mean) / np.sqrt(var + _EPS) * params[f"{name}.weight"] + params[f"{name}.bias"]


def _layer_norm(x: np.ndarray, params: dict, name: str) -> np.ndarray:
    """LayerNorm cez poslednu os (priznaky jednej snimky)."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + _EPS) * params[f"{name}.weight"] + params[f"{name}.bias"]


def softmax(logits: np.ndarray) -> np.ndarray:
    """Prevedie skore tried na pravdepodobnosti (sucet = 1)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def static_mlp_forward(params: dict, x: np.ndarray) -> np.ndarray:
    """Vypocet siete StaticMLP: (batch, 63) -> skore tried. Dropout sa pri vyhodnocovani nepouziva."""
    h = np.maximum(_batch_norm(_linear(x, params, "net.0"), params, "net.1"), 0.0)
    h = np.maximum(_batch_norm(_linear(h, params, "net.4"), params, "net.5"), 0.0)
    return _linear(h, params, "net.8")


def sequence_gru_forward(params: dict, x: np.ndarray, num_layers: int) -> np.ndarray:
    """Vypocet siete SequenceGRU: (batch, cas, priznaky) -> skore tried.

    Rovnice GRU (poradie bran r, z, n ako v PyTorch):
        r = sigmoid(W_ir x + b_ir + W_hr h + b_hr)
        z = sigmoid(W_iz x + b_iz + W_hz h + b_hz)
        n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
        h = (1 - z) * n + z * h
    """
    seq = _layer_norm(x, params, "input_norm")
    for layer in range(num_layers):
        w_ih, w_hh = params[f"gru.weight_ih_l{layer}"], params[f"gru.weight_hh_l{layer}"]
        b_ih, b_hh = params[f"gru.bias_ih_l{layer}"], params[f"gru.bias_hh_l{layer}"]
        hidden = w_hh.shape[1]
        h = np.zeros((seq.shape[0], hidden), dtype=seq.dtype)
        gates_x = seq @ w_ih.T + b_ih  # vstupna cast pre vsetky snimky naraz
        outputs = np.empty((seq.shape[0], seq.shape[1], hidden), dtype=seq.dtype)
        for t in range(seq.shape[1]):
            gx = gates_x[:, t]
            gh = h @ w_hh.T + b_hh
            r = _sigmoid(gx[:, :hidden] + gh[:, :hidden])
            z = _sigmoid(gx[:, hidden:2 * hidden] + gh[:, hidden:2 * hidden])
            n = np.tanh(gx[:, 2 * hidden:] + r * gh[:, 2 * hidden:])
            h = (1.0 - z) * n + z * h
            outputs[:, t] = h
        seq = outputs
    return _linear(seq[:, -1, :], params, "head.1")


def forward(architecture: str, params: dict, model_kwargs: dict, x: np.ndarray) -> np.ndarray:
    """Spusti spravnu siet podla nazvu architektury ulozeneho v modeli."""
    x = np.asarray(x, dtype=np.float32)
    if architecture == "StaticMLP":
        return static_mlp_forward(params, x)
    if architecture == "SequenceGRU":
        return sequence_gru_forward(params, x, int(model_kwargs.get("num_layers", 2)))
    raise ValueError(f"Neznama architektura modelu: {architecture}")
