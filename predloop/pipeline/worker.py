"""Run one job in its own interpreter to isolate threads, seeds and worker pools."""

import importlib
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

from predloop.pipeline.plan import MODULES, parameters
from predloop.utils.context import settings


def run(spec, number, group, mode):
    a = Namespace(**json.loads(Path(spec).read_text(encoding="utf8")))
    settings.gatc = a.gatc
    settings.multi = bool(a.multi)
    settings.group = group
    settings.matched = a.matched
    settings.min_gatc = a.min_gatc
    settings.match_sites = not a.no_match_gatc
    if number == 0:
        from predloop.analysis.plotting import rebuild_all_plots

        return rebuild_all_plots(Path(a.output_root))
    args = parameters(a, number, group, mode)
    os.environ["PREDLOOP_NO_PLOT"] = "1" if args.no_plot else "0"
    if a.multi and number > 2:
        from predloop.sampling.species import read_entries

        read_entries(a)
    if number == 3:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(MODULES[number - 1])
    result = module.run(args)
    if number == 6 and a.multi:
        from predloop.sampling.species import DATASET
        from predloop.training.threshold import write_threshold_reports

        if a.plt == "NO" or a.plot_as_you_go:
            write_threshold_reports(Path(args.out_dir) / DATASET, draw=a.plt != "NO")
    return result or 0


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]))
