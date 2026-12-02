"""Overenie, ze vypocet sieti v NumPy dava rovnake vysledky ako PyTorch."""

import subprocess
import sys

import numpy as np
import torch

from asl_translator.classifier import load_bundle, save_bundle
from asl_translator.inference import forward, softmax
from asl_translator.models import SequenceGRU, StaticMLP


def _randomize(model: torch.nn.Module) -> torch.nn.Module:
    """Nastavi nahodne vahy aj statistiky BatchNorm, aby test nebol trivialny."""
    torch.manual_seed(0)
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith("running_mean"):
                buf.normal_(0, 0.5)
            elif name.endswith("running_var"):
                buf.uniform_(0.5, 2.0)
        for p in model.parameters():
            p.normal_(0, 0.3)
    return model.eval()


def _params(model: torch.nn.Module) -> dict:
    """Vahy modelu ako polia NumPy (rovnako ako pri ukladani modelu)."""
    return {k: v.numpy() for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked")}


def test_static_mlp_matches_torch():
    """NumPy StaticMLP = PyTorch StaticMLP v rezime eval."""
    model = _randomize(StaticMLP(63, 7, hidden=32))
    x = np.random.default_rng(1).normal(size=(5, 63)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    got = forward("StaticMLP", _params(model), {}, x)
    assert np.allclose(got, expected, atol=1e-4)


def test_sequence_gru_matches_torch():
    """NumPy SequenceGRU = PyTorch SequenceGRU v rezime eval (2 vrstvy GRU)."""
    model = _randomize(SequenceGRU(66, 4, hidden=16, num_layers=2))
    x = np.random.default_rng(2).normal(size=(3, 24, 66)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    got = forward("SequenceGRU", _params(model), {"num_layers": 2}, x)
    assert np.allclose(got, expected, atol=1e-4)


def test_softmax_sums_to_one():
    """Pravdepodobnosti kazdeho riadku davaju sucet 1 aj pri velkych skore."""
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]]))
    assert np.allclose(p.sum(axis=1), 1.0) and p[0, 0] > 0.99


def test_bundle_roundtrip(tmp_path):
    """Model ulozeny do .npz sa nacita s rovnakymi vahami a metadatami."""
    params = {"net.0.weight": np.ones((2, 3), np.float32)}
    path = save_bundle(tmp_path / "m.npz", "StaticMLP", {"input_dim": 3}, ["A", "B"], params,
                       metrics={"val_accuracy": 0.5}, extra={"x": 1})
    meta, loaded = load_bundle(path)
    assert path.name == "m.npz" and meta["labels"] == ["A", "B"] and meta["metrics"]["val_accuracy"] == 0.5
    assert np.array_equal(loaded["net.0.weight"], params["net.0.weight"])


def test_app_does_not_import_torch():
    """Aplikacia (preklad) nesmie nacitat PyTorch - inak by bol spustitelny subor obrovsky."""
    code = ("import sys, asl_translator.app, asl_translator.collect, asl_translator.cli; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
