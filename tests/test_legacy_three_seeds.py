import csv
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import legacy_three_seeds as legacy


class LegacyThreeSeedsTests(unittest.TestCase):
    def test_change_only_seed_with_comments_and_crlf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "saved.toml"
            old = b"[experiment]\r\nseed = 42 # fixed protocol\r\n\r\n[other]\r\nseed = 7\r\n"
            path.write_bytes(old)
            new = legacy.seeded_toml(path, 43)
            self.assertEqual(new.encode(), old.replace(b"42", b"43"))
            self.assertEqual(tomllib.loads(new)["other"]["seed"], 7)

    def test_report_aggregates_only_three_valid_results(self):
        tag, keys = "casia_v2_val", legacy.METRICS
        method = "paper_edgecam"
        def completed(x):
            return {"status": "completed", "metrics": dict.fromkeys(keys, x), "source": "fixture"}
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "report"
            records = {(tag, method, 42): completed(0.0), (tag, method, 43): completed(0.5),
                       (tag, method, 44): {"status": "blocked", "reason": "no original proposal cache"}}
            with patch.object(legacy, "REPORT", report), patch.object(legacy, "DATASETS", (tag,)):
                legacy.render_report([42, 43, 44], records, "run.log")
                with report.with_suffix(".csv").open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertFalse(any(row["seed"] == "mean" for row in rows))
                self.assertEqual(rows[0]["pixel_f1"], "0.0")
                self.assertEqual(rows[2]["pixel_f1"], "")
                self.assertEqual(rows[2]["source_or_reason"], "no original proposal cache")
                records[tag, method, 44] = completed(1.0)
                legacy.render_report([42, 43, 44], records, "run.log")
                with report.with_suffix(".csv").open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                mean, std = [row for row in rows if row["seed"] in {"mean", "std"}]
                self.assertEqual((mean["pixel_f1"], std["pixel_f1"]), ("0.5", "0.5"))

    def test_only_defined_finite_metrics_are_accepted(self):
        actual = legacy.metric_values({"pixel_f1": 0.0, "iou": float("nan"), "image_f1": True, "image_auc": 1.5})
        self.assertEqual(actual, {"pixel_f1": 0.0, "iou": None, "image_f1": None, "image_auc": None})
