"""Check either a fresh smoke run or a specific saved smoke directory."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

from run import PROTOCOL, run
import numpy as np
from sklearn.datasets import load_digits

ROOT = PROTOCOL.parent.parent
ARCHIVE = ROOT / "results" / "01"


class PipelineTests(unittest.TestCase):
    folder = None

    def test_match_reference(self):
        if self.folder is None:
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            out = Path(temp.name) / "00"
            run(json.loads(PROTOCOL.read_text()), "00", out)
        else:
            out = self.folder

        def read_csv(name, base=out):
            with (base / name).open(newline="") as f:
                return list(csv.DictReader(f))

        rows = read_csv("seeds.csv")
        anchors = read_csv("anchors.csv")
        records = read_csv("trajectory.csv")
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(json.loads((out / "run.json").read_text())["group"], "00")
        self.assertEqual((len(rows), len(anchors), len(records)), (12, 6, 180))
        self.assertEqual(summary["anchors"]["count"], 6)
        sizes = dict(block=8448, top=10496, repair=10496, choose=10496,
                     full=16640, **{"global": 10408})
        source = (ROOT / "reference" / "trust_region_cl.py").is_file()
        if source:
            from reference import trust_region_cl as original
            X, labels = load_digits(return_X_y=True)
        else:
            saved = {(int(r["seed"]), r["method"]): r for r in read_csv("seeds.csv", ARCHIVE)}
            decisions = read_csv("anchors.csv", ARCHIVE)
        metrics = ("old_acc_pct", "new_acc_pct", "mean_acc_pct", "old_loss_delta", "new_loss")
        errors, rho_errors = [], []
        for seed in (0, 1):
            log = []
            for method, size in sizes.items():
                row, = [r for r in rows if int(r["seed"]) == seed and r["method"] == method]
                self.assertEqual(int(row["curvature_bytes"]), size)
                self.assertEqual(summary["means"][method]["curvature_bytes"], size)
                actual = np.array([float(row[k]) for k in metrics])
                if source:
                    expected = original.pilot(original.digits_stream(X / 128., labels, seed),
                                              method, log=log)
                else:
                    expected = np.array([float(saved[seed, method][k]) for k in metrics])
                errors.extend(abs(actual - expected))
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
            points = [r for r in anchors if int(r["seed"]) == seed]
            if not source:
                log = [(float(r["rho_top"]), float(r["rho_repair"]), float(r["rho_selected"]),
                        r["selected"] == "repair") for r in decisions if int(r["seed"]) == seed]
            self.assertEqual([int(r["after"]) for r in points], [2, 3, 4])
            for row, (a, c, selected, used) in zip(points, log, strict=True):
                self.assertEqual(row["selected"] == "repair", used)
                after = int(row["after"]) + 1
                deployed, = [r for r in records if int(r["seed"]) == seed and
                             r["method"] == "choose" and int(r["after"]) == int(r["task"]) == after]
                self.assertAlmostEqual(float(row["old_selected"]), float(deployed["old_delta_sum"]))
                self.assertAlmostEqual(float(row["drop_selected"]), float(deployed["acquisition_drop"]))
                actual = np.array([float(row[k]) for k in ("rho_top", "rho_repair", "rho_selected")])
                rho_errors.extend(abs(actual - [a, c, selected]))
                np.testing.assert_allclose(actual, [a, c, selected], atol=1e-8, rtol=0)
        print("12 trajectories vs.", "original" if source else "archive", "max metric and rho errors:",
              max(errors), max(rho_errors))


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        PipelineTests.folder = Path(sys.argv.pop())
    unittest.main()
