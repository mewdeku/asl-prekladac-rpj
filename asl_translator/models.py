"""Neuronove siete pre klasifikaciu znakov (PyTorch).

* StaticMLP   - viacvrstvovy perceptron pre staticke znaky (jedna snimka).
* SequenceGRU - sekvencny (rekurentny) model pre znaky s pohybom: J, Z a slova.
"""

from __future__ import annotations

import torch
from torch import nn


class StaticMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden: int = 256, dropout: float = 0.3):
        """Vytvori vrstvy perceptronu: 2 skryte vrstvy s BatchNorm, ReLU a Dropout."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, input_dim)
        """Vypocet siete pri trenovani: priznaky jednej snimky -> skore tried."""
        return self.net(x)


class SequenceGRU(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        """Vytvori sekvencny model: normalizacia vstupu, 2 vrstvy GRU a vystupna vrstva."""
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(input_dim, hidden, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, time, input_dim)
        """Vypocet siete pri trenovani: sekvencia snimok -> skore tried (z posledneho kroku GRU)."""
        out, _ = self.gru(self.input_norm(x))
        return self.head(out[:, -1, :])


ARCHITECTURES = {"StaticMLP": StaticMLP, "SequenceGRU": SequenceGRU}


def build_model(architecture: str, **kwargs) -> nn.Module:
    """Vytvori siet podla nazvu architektury (pouziva sa pri trenovani)."""
    try:
        return ARCHITECTURES[architecture](**kwargs)
    except KeyError as exc:
        raise ValueError(f"Neznáma architektúra modelu: {architecture}") from exc
