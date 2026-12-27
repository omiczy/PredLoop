"""Supported estimators and lazy neural model construction."""

from __future__ import annotations

from predloop.models.hybrid_cnn import hybrid_class
from predloop.models.mlp import mlp_class
from predloop.models.transformer import transformer_classes

TREE_MODELS = frozenset({"xgboost", "lightgbm", "catboost", "randomforest"})
TORCH_MODELS = frozenset({"transformer", "mlp", "hybrid_cnn"})
SEQUENCE_MODELS = frozenset({"hybrid_cnn"})
ARCH_KEYS = frozenset(
    {
        "d_model",
        "nhead",
        "layers",
        "dropout",
        "ff_width",
        "hidden_width",
        "conv_channels",
        "kernel_size",
        "pooling",
    }
)


def build_torch_classes(groups, input_dim):
    transformer, encoder = transformer_classes(groups)
    return transformer, mlp_class(input_dim), hybrid_class(encoder)
