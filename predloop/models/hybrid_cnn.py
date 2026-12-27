"""Sequence encoder and token-feature fusion."""

from __future__ import annotations


def hybrid_class(TokenEncoder):
    import torch
    import torch.nn as nn

    class Hybrid(nn.Module):
        def __init__(
            self,
            d_model=96,
            nhead=4,
            layers=2,
            dropout=0.15,
            ff_width=256,
            conv_channels=32,
            kernel_size=15,
            pooling="max",
            **_,
        ):
            super().__init__()
            self.encoder = TokenEncoder(d_model, nhead, layers, dropout, ff_width)
            c1, c2, k = int(conv_channels), 2 * int(conv_channels), int(kernel_size)
            pool = nn.MaxPool1d(4) if pooling == "max" else nn.AvgPool1d(4)
            self.seq = nn.Sequential(
                nn.Conv1d(4, c1, k, padding=k // 2),
                nn.ReLU(),
                pool,
                nn.Conv1d(c1, c2, k, padding=k // 2),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
                nn.Flatten(),
            )
            self.head = nn.Sequential(
                nn.Linear(d_model + 2 * c2, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
            )

        def forward(self, x, s1, s2):
            return self.head(torch.cat([self.encoder(x), self.seq(s1), self.seq(s2)], 1)).squeeze(1)

    return Hybrid
