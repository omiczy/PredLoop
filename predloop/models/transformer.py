"""Learned feature-group tokens and tabular transformer."""

from __future__ import annotations


def transformer_classes(groups):
    import torch
    import torch.nn as nn

    class TokenEncoder(nn.Module):
        def __init__(self, d_model=96, nhead=4, layers=2, dropout=0.15, ff_width=256):
            super().__init__()
            self.names = list(groups)
            self.proj = nn.ModuleDict()
            for name in self.names:
                self.proj[name] = nn.Sequential(
                    nn.Linear(len(groups[name]), d_model), nn.LayerNorm(d_model)
                )
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            self.types = nn.Parameter(torch.zeros(1, len(self.names) + 1, d_model))
            layer = nn.TransformerEncoderLayer(
                d_model, nhead, ff_width, dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x):
            tokens = [self.cls.expand(x.shape[0], -1, -1)]
            for name in self.names:
                tokens.append(self.proj[name](x[:, groups[name]]).unsqueeze(1))
            return self.norm(self.encoder(torch.cat(tokens, 1) + self.types[:, : len(tokens)])[:, 0])

    class Transformer(nn.Module):
        def __init__(self, d_model=96, nhead=4, layers=2, dropout=0.15, ff_width=256, **_):
            super().__init__()
            self.encoder = TokenEncoder(d_model, nhead, layers, dropout, ff_width)
            self.head = nn.Sequential(
                nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
            )

        def forward(self, x):
            return self.head(self.encoder(x)).squeeze(1)

    return Transformer, TokenEncoder
