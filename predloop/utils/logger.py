"""Shared progress and parameter formatting."""

from __future__ import annotations

from typing import Dict


def log(message: str = "") -> None:
    print(message, flush=True)


def format_params(params: Dict) -> str:
    parts = []
    for key in sorted(params):
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            parts.append("%s=%s" % (key, value))
        elif isinstance(value, int):
            parts.append("%s=%d" % (key, value))
        else:
            parts.append("%s=%.5g" % (key, value))
    return ", ".join(parts)


def progress_bar(done: int, total: int, width: int = 24) -> str:
    filled = int(round(width * done / max(1, total)))
    return "[%s%s] %d/%d" % ("#" * filled, "-" * (width - filled), done, total)


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    return "%02d:%02d:%02d" % (total // 3600, (total % 3600) // 60, total % 60)
