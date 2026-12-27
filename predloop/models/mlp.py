"""Feed-forward classifier."""

from __future__ import annotations


def mlp_class(input_dim):
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self, hidden_width=256, layers=2, dropout=0.15, **_):
            super().__init__()
            blocks = [
                nn.Linear(input_dim, hidden_width),
                nn.LayerNorm(hidden_width),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            for _ in range(max(0, layers - 1)):
                blocks += [
                    nn.Linear(hidden_width, hidden_width),
                    nn.LayerNorm(hidden_width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            self.net = nn.Sequential(*(blocks + [nn.Linear(hidden_width, 1)]))

        def forward(self, x):
            return self.net(x).squeeze(1)

    return MLP
