"""Execution settings. Each pipeline step gets an isolated process."""

from dataclasses import dataclass


@dataclass
class Settings:
    gatc: bool = False
    multi: bool = False
    matched: bool = False
    group: str = ""
    min_gatc: int = 2
    match_sites: bool = True

    def metadata(self):
        if self.gatc:
            from predloop.features.sequence import SEQUENCE_POLICY

            return {"sequence_policy": SEQUENCE_POLICY}
        return {}


settings = Settings()
