from collections.abc import Sequence
import torch
import torch.nn as nn


class DigitsMLP(nn.Module):
    def __init__(
        self,
        in_features: int = 64,
        hidden_dim: int | Sequence[int] = 128,
        num_classes: int = 10,
        dropout: float = 0.0,
    ):
        super().__init__()
        if isinstance(hidden_dim, int):
            hidden_dims = [hidden_dim, hidden_dim]
        else:
            hidden_dims = list(hidden_dim)

        layers: list[nn.Module] = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
