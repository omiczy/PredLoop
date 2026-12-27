"""Sequence encoding, masking and policy validation."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from predloop.utils.common import KMER_PREFIX, parse_anchor_feature
from predloop.utils.context import settings

MASK_MOTIF = "GATC"


SEQUENCE_POLICY = "GATC_to_NNNN_skip_overlapping_windows_raw_GC_v1"


BASE_CODES = np.full(256, -1, dtype=np.int64)


for _code, _base in enumerate("ACGT"):
    BASE_CODES[ord(_base)] = _code


def mask_gatc(sequence: str) -> str:
    """Preserve anchor coordinates. GATC is palindromic and cannot overlap itself."""
    return str(sequence).upper().replace(MASK_MOTIF, "NNNN")


def encode_bases(sequence: str, *, mask_sites: bool | None = None) -> np.ndarray:
    """Map A,C,G,T to 0..3 and unknown bases to -1. Use raw bases for GC only."""
    if mask_sites is None:
        mask_sites = settings.gatc
    text = mask_gatc(sequence) if mask_sites else str(sequence).upper()
    return BASE_CODES[np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8)]


def require_sequence_policy(meta: dict, source, rebuild: str) -> None:
    """Reject stale inputs even for k < 4, where the number of columns is unchanged."""
    if not settings.gatc:
        if meta.get("sequence_policy") == SEQUENCE_POLICY:
            raise ValueError(f"{source}: unexpected masked sequence. Re-run {rebuild}.")
        return
    if meta.get("sequence_policy") != SEQUENCE_POLICY:
        raise ValueError(f"{source}: missing or different GATC masking policy. Re-run {rebuild}.")
    for column in meta.get("numeric_cols", meta.get("kmer_columns", ())):
        parsed = parse_anchor_feature(column)
        if parsed and parsed[1] == KMER_PREFIX and MASK_MOTIF in parsed[2].upper():
            raise ValueError(f"{source}: unexpected masked feature {column}. Re-run {rebuild}.")


_BASE_LOOKUP = np.full(256, -1, dtype=np.int8)
for _index, _base in enumerate("ACGT"):
    _BASE_LOOKUP[ord(_base)] = _index


def encode_sequences(sequences: Sequence[str], length: int) -> np.ndarray:
    """Encode anchors as int8 base codes (-1 for N) once, instead of per epoch."""
    length = int(length)
    if length <= 0:
        raise ValueError("sequence_length must be positive; check the Step4 metadata")
    codes = np.full((len(sequences), length), -1, dtype=np.int8)
    for row, sequence in enumerate(sequences):
        text = mask_gatc(sequence) if settings.gatc else str(sequence)
        if len(text) != length:
            raise ValueError(
                "Row %d has a %dbp sequence but Step4 metadata declares %dbp" % (row, len(text), length)
            )
        codes[row] = _BASE_LOOKUP[np.frombuffer(text.encode("ascii"), dtype=np.uint8)]
    return codes


def codes_to_onehot(codes, device):
    """Expand int8 base codes into a (batch, 4, length) one-hot tensor on demand."""
    import torch

    codes = codes.to(device=device, dtype=torch.long)
    present = (codes >= 0).unsqueeze(1).to(torch.float32)
    index = codes.clamp_min(0).unsqueeze(1)
    out = torch.zeros(codes.shape[0], 4, codes.shape[1], device=device)
    return out.scatter_(1, index, present)
