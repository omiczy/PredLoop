"""Test planning and file contracts using only the CLI dependencies."""

import contextlib
import io
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predloop.pipeline.cli import main
from predloop.pipeline.plan import MODULES, jobs, parameters
from predloop.utils.arguments import options, read_yaml, resolve
from predloop.utils.compare import report


def project(*args):
    return resolve(*options(["-c", str(ROOT / "examples/project.yaml"), *args]))


def raw(*args):
    return resolve(*options(["--start-step", "6", "--stop-step", "6", "--MODELS", "lightgbm", *args]))


class PlanTests(unittest.TestCase):
    def test_stage_modules_and_default_search_space(self):
        for module in [*MODULES, "predloop.pipeline.worker"]:
            with self.subTest(module=module):
                self.assertIsNotNone(find_spec(module))
        a = project("-e", "single")
        hp = parameters(a, 6, "", a.mode).hyperparams
        self.assertIn("lightgbm", read_yaml(hp)["models"])

    def test_examples_share_the_ablation_recipe(self):
        examples = ROOT / "examples"
        single = project("-e", "single")
        standalone = resolve(
            *options(["-c", str(examples / "multi_species.yaml"), "--SPLIT", "holdout_species"])
        )
        for a in (single, standalone):
            self.assertEqual(Path(a.ablation_yaml), examples / "ablation.yaml")
            self.assertGreater(a.layers, 0)
        for filename in ("project.yaml", "ablation.yaml"):
            header = (examples / filename).read_text(encoding="utf8").splitlines()[0]
            self.assertTrue((examples / header.split("$schema=")[-1]).is_file())

    def test_single(self):
        a = project("--TASK", "standard")
        self.assertEqual(a.experiment, "single")
        self.assertTrue(a.gatc)
        self.assertEqual(a.steps, list(range(2, 9)))
        self.assertEqual(a.groups, [])
        self.assertEqual(a.mode, "hierarchical")
        self.assertEqual(parameters(a, 2, "", a.mode).seed, a.step2_seed)
        self.assertEqual(parameters(a, 5, "", a.mode).seed, a.split_seed)
        self.assertEqual(parameters(a, 6, "", a.mode).n_iter, 20)
        self.assertEqual(parameters(a, 8, "", a.mode).n_iter, 12)

    def test_group_and_mode_are_independent(self):
        a = project("--task", "structure", "--GROUP", "A_A,B_B", "--mode", "all")
        self.assertEqual([x[1] for x in jobs(a) if x[0] == 2], ["A_A", "B_B"])
        fits = [x for x in jobs(a) if x[0] == 6]
        self.assertEqual(len(fits), 6)
        paths = [parameters(a, *job) for job in fits]
        self.assertEqual(len(set(x.model_dir for x in paths)), 6)
        self.assertTrue(Path(paths[0].input_dir).as_posix().endswith("step5_ready/A_A/hierarchical"))
        self.assertTrue(Path(paths[-1].out_dir).as_posix().endswith("step6_reports/B_B/specific"))
        self.assertTrue(all(x.annotation_yaml is None for x in paths))

    def test_paired_evaluation_does_not_split_the_model(self):
        a = project("-e", "single", "--matched", "--GTAC", "NO")
        self.assertFalse(a.gatc)
        self.assertEqual(a.shortfall, "keep_partial")
        self.assertEqual(len([x for x in jobs(a) if x[0] == 6]), 1)
        self.assertTrue(parameters(a, 6, "", a.mode).annotation_yaml)

    def test_kmer_detection(self):
        self.assertFalse(raw("--features", "all_omics,gc").gatc)
        self.assertTrue(raw("--features", "all_omics,3mer").gatc)
        self.assertTrue(project("-e", "single", "--features", "gc,log_dist").gatc)
        self.assertFalse(project("-e", "spatial", "--GTAC", "NO").gatc)
        with self.assertRaises(ValueError):
            project("-e", "single", "--GTAC", "NO", "--GATC", "YES")

    def test_multi_species(self):
        joint = project("-e", "joint")
        self.assertEqual(joint.split, "chromosome")
        self.assertFalse(joint.gatc)
        transfer = project("--TASK", "multi_species", "--SPLIT", "holdout_species", "--GATC", "YES")
        self.assertEqual(transfer.experiment, "transfer")
        self.assertEqual(transfer.multi["split"]["holdout_species"]["test"], ["sp_c"])
        self.assertEqual(transfer.multi["settings"]["site_control"]["min_gatc"], 2)
        train = parameters(transfer, 6, "", transfer.mode)
        self.assertEqual(train.training_weight, "equal_species")
        self.assertEqual(Path(train.input_dir).name, "step5_ready")
        self.assertEqual(parameters(transfer, 8, "", transfer.mode).input_dir, train.input_dir)

    def test_reject_inconsistent_selections(self):
        for args in [
            ["-e", "single", "--GROUP", "A_A"],
            ["-e", "spatial", "--matched"],
            ["-e", "joint", "--MODE", "common"],
            ["-e", "joint", "--SPLIT", "holdout_species"],
            ["-e", "spatial", "--GROUP", "A_A,A_A"],
            ["--TASK", "standard", "--SPLIT", "chromosome"],
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                project(*args)

    def test_plan_creates_no_outputs(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            target = Path(tmp) / "plan"
            rc = main(
                ["plan", "-c", str(ROOT / "examples/project.yaml"), "-e", "spatial", "-o", str(target)]
            )
            self.assertEqual(rc, 0)
            self.assertFalse(target.exists())


class TableTests(unittest.TestCase):
    def test_timing_columns_and_missing_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "reference", Path(tmp) / "candidate"
            left, right = [d / "step6_reports/test_random_search.csv" for d in (before, after)]
            for f in (left, right):
                f.parent.mkdir(parents=True)
            left.write_text("auc,mean_fit_time\n0.91,6\n")
            self.assertFalse(report(before, after)["ok"])
            right.write_text("auc,mean_fit_time\n0.91,7\n")
            self.assertTrue(report(before, after)["ok"])
            self.assertFalse(report(before, after, strict=True)["ok"])
            right.write_text("auc,mean_fit_time\n0.92,6\n")
            self.assertFalse(report(before, after)["ok"])
            right.write_text("auc,mean_fit_time\n")
            self.assertFalse(report(before, after)["ok"])


if __name__ == "__main__":
    unittest.main()
