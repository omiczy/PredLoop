"""Locked table updates and per-model reports."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import pandas as pd

LOCK_NAME = ".result_tables.lock"


_NUMERIC_KEYS = frozenset({"seed", "fold", "primary_seed", "fraction", "n_seeds"})


@contextmanager
def table_lock(directory: Path):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    handle = open(directory / LOCK_NAME, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def upsert_csv(
    path: Path,
    incoming: Optional[pd.DataFrame],
    keys: Sequence[str],
    *,
    already_locked: bool = False,
    stringify_keys: bool = False,
) -> pd.DataFrame:
    path = Path(path)
    if already_locked:
        return _upsert_csv_unlocked(path, incoming, keys, stringify_keys=stringify_keys)
    with table_lock(path.parent):
        return _upsert_csv_unlocked(path, incoming, keys, stringify_keys=stringify_keys)


def upsert_json_list(
    path: Path, incoming: Sequence[dict], keys: Sequence[str], *, already_locked: bool = False
) -> List[dict]:
    path = Path(path)
    if already_locked:
        return _upsert_json_list_unlocked(path, incoming, keys)
    with table_lock(path.parent):
        return _upsert_json_list_unlocked(path, incoming, keys)


def upsert_model_reproducibility(path: Path, incoming: dict, *, already_locked: bool = False) -> dict:
    path = Path(path)
    if already_locked:
        return _upsert_model_reproducibility_unlocked(path, incoming)
    with table_lock(path.parent):
        return _upsert_model_reproducibility_unlocked(path, incoming)


def upsert_json_maps(
    path: Path, incoming: dict, map_fields: Sequence[str] = ("subsets",), *, already_locked: bool = False
) -> dict:
    path = Path(path)
    if already_locked:
        return _upsert_json_maps_unlocked(path, incoming, map_fields)
    with table_lock(path.parent):
        return _upsert_json_maps_unlocked(path, incoming, map_fields)


def upsert_failures(
    path: Path,
    incoming: Sequence[dict],
    resolved: Iterable[tuple],
    keys: Sequence[str] = ("dataset", "model", "seed"),
    *,
    already_locked: bool = False,
) -> pd.DataFrame:
    path = Path(path)
    if already_locked:
        return _upsert_failures_unlocked(path, incoming, resolved, keys)
    with table_lock(path.parent):
        return _upsert_failures_unlocked(path, incoming, resolved, keys)


def concat_existing(paths: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        path = Path(path)
        if not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            frames.append(pd.read_csv(path))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _normalize_keys(frame: pd.DataFrame, keys: Sequence[str], stringify_keys: bool) -> pd.DataFrame:
    out = frame.copy()
    for key in keys:
        if key not in out.columns:
            raise ValueError("%s is missing merge key %s" % (frame.columns.tolist(), key))
        if stringify_keys:
            out[key] = out[key].map(lambda value: "*" if pd.isna(value) else str(value))
        elif key in _NUMERIC_KEYS:
            out[key] = pd.to_numeric(out[key], errors="coerce")
        else:
            out[key] = out[key].map(lambda value: value if pd.isna(value) else str(value))
    return out


def _dedupe(frame: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    if frame.empty:
        return frame.reset_index(drop=True)
    ordered = frame.copy()
    ordered["_row"] = range(len(ordered))
    ordered = ordered.sort_values("_row").drop_duplicates(list(keys), keep="last")
    return ordered.drop(columns=["_row"]).reset_index(drop=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.tmp.%d" % (path.name, os.getpid()))
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.tmp.%d" % (path.name, os.getpid()))
    frame.to_csv(tmp, index=False)
    os.replace(str(tmp), str(path))


def _upsert_csv_unlocked(
    path: Path, incoming: Optional[pd.DataFrame], keys: Sequence[str], stringify_keys: bool
) -> pd.DataFrame:
    existing = _read_csv(path)
    if incoming is None or incoming.empty:
        return existing
    incoming = _normalize_keys(pd.DataFrame(incoming), keys, stringify_keys)
    if existing.empty:
        merged = incoming
    else:
        existing = _normalize_keys(existing, keys, stringify_keys)
        merged = pd.concat([existing, incoming], ignore_index=True, sort=False)
    merged = _dedupe(merged, keys)
    _atomic_csv(path, merged)
    return merged


def _load_json(path: Path):
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _key_of(item: dict, keys: Sequence[str]) -> tuple:
    return tuple("" if item.get(key) is None else str(item.get(key)) for key in keys)


def _upsert_json_list_unlocked(path: Path, incoming: Sequence[dict], keys: Sequence[str]) -> List[dict]:
    raw = _load_json(path)
    existing = raw if isinstance(raw, list) else []
    by_key = {}
    for item in existing:
        if isinstance(item, dict):
            by_key[_key_of(item, keys)] = item
    for item in incoming or []:
        if isinstance(item, dict):
            by_key[_key_of(item, keys)] = item
    merged = list(by_key.values())
    _atomic_write_text(path, json.dumps(merged, indent=2, ensure_ascii=False, default=str))
    return merged


def _unique_keep_order(values: Sequence) -> list:
    seen = set()
    out = []
    for value in values:
        marker = (
            json.dumps(value, default=str)
            if not isinstance(value, (str, int, float, bool, type(None)))
            else value
        )
        if marker in seen:
            continue
        seen.add(marker)
        out.append(value)
    return out


def _upsert_model_reproducibility_unlocked(path: Path, incoming: dict) -> dict:
    raw = _load_json(path)
    existing = raw if isinstance(raw, dict) else {}
    merged = dict(existing)
    for key, value in (incoming or {}).items():
        if key in {"models", "seeds"}:
            continue
        merged[key] = value
    models = {}
    for item in existing.get("models", []) if isinstance(existing.get("models"), list) else []:
        if isinstance(item, dict) and item.get("model") is not None:
            models[str(item["model"])] = item
    for item in incoming.get("models", []) if isinstance(incoming.get("models"), list) else []:
        if isinstance(item, dict) and item.get("model") is not None:
            models[str(item["model"])] = item
    merged["models"] = list(models.values())
    merged["seeds"] = _unique_keep_order(
        list(existing.get("seeds") or []) + list(incoming.get("seeds") or [])
    )
    _atomic_write_text(path, json.dumps(merged, indent=2, ensure_ascii=False, default=str))
    return merged


def _upsert_json_maps_unlocked(path: Path, incoming: dict, map_fields: Sequence[str]) -> dict:
    raw = _load_json(path)
    existing = raw if isinstance(raw, dict) else {}
    merged = dict(existing)
    maps = set(map_fields)
    for key, value in (incoming or {}).items():
        if key in maps and isinstance(value, dict):
            current = dict(existing.get(key) or {}) if isinstance(existing.get(key), dict) else {}
            current.update(value)
            merged[key] = current
        else:
            merged[key] = value
    _atomic_write_text(path, json.dumps(merged, indent=2, ensure_ascii=False, default=str))
    return merged


def _upsert_failures_unlocked(
    path: Path, incoming: Sequence[dict], resolved: Iterable[tuple], keys: Sequence[str]
) -> pd.DataFrame:
    incoming_frame = pd.DataFrame(list(incoming)) if incoming else pd.DataFrame()
    merged = _upsert_csv_unlocked(
        path, incoming_frame if not incoming_frame.empty else None, keys, stringify_keys=True
    )
    resolved_set = {tuple(str(part) for part in row) for row in resolved}
    if merged.empty or not resolved_set:
        if incoming_frame.empty and not resolved_set:
            return merged
        _atomic_csv(path, merged)
        return merged
    keep = []
    for _, row in merged.iterrows():
        marker = tuple(str(row[key]) for key in keys)
        if marker in resolved_set:
            continue
        keep.append(row)
    cleaned = pd.DataFrame(keep, columns=merged.columns) if keep else merged.iloc[0:0].copy()
    _atomic_csv(path, cleaned)
    return cleaned.reset_index(drop=True)
