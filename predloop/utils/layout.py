"""Output layout. Every command shares the same stage paths."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    root: Path
    group: str = ""

    def stage(self, n):
        name = (
            "config",
            "step1_merged",
            "step2_datasets",
            "step3_integrity",
            "step4_features",
            "step5_ready",
            "step6_reports",
            "step7_interpretation",
            "step8_ablation",
        )[n]
        return self.root / name / (self.group if n >= 2 else "")

    @property
    def models(self):
        return self.root / "step6_models" / self.group
