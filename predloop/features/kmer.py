"""Lexicographic k-mer layout and valid-window frequencies."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Tuple

import numpy as np

from predloop.features.sequence import MASK_MOTIF
from predloop.utils.context import settings


@lru_cache(maxsize=8)
def _layout(k: int, masked: bool) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Share the same ordering and retained base-4 indices in Steps 4 and 8."""
    if not 1 <= k <= 8:
        raise ValueError("k must be between 1 and 8")
    words, indices = [], []
    for index, bases in enumerate(product("ACGT", repeat=k)):
        word = "".join(bases)
        if not masked or MASK_MOTIF not in word:
            words.append(word)
            indices.append(index)
    selected = np.asarray(indices, dtype=np.intp)
    selected.flags.writeable = False
    return tuple(words), selected


def kmer_frequencies(codes: np.ndarray, k: int, *, full_layout=False) -> np.ndarray:
    """Use masked codes and normalize over windows containing only valid bases."""
    words, retained = _layout(k, settings.gatc and not full_layout)
    n_words = len(words)
    if len(codes) < k:
        return np.zeros(n_words, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(codes, k)
    valid = (windows >= 0).all(axis=1)
    n_valid = int(valid.sum())
    if not n_valid:
        return np.zeros(n_words, dtype=np.float64)
    weights = 4 ** np.arange(k - 1, -1, -1)
    indices = (windows[valid] * weights).sum(axis=1)
    counts = np.bincount(indices, minlength=4**k)
    return counts[retained] / n_valid


def kmer_layout(k):
    return _layout(k, settings.gatc)


def kmers(k):
    return list(kmer_layout(k)[0])
