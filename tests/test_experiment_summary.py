import argparse
import csv
import json
import os
import runpy
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image

from edge_finer_research.data.manifest import ManifestRow, sha256_file, write_manifest
from edge_finer_research.reporting.experiment_summary import METHODS, build_summary, discover_runs
from edge_finer_research.reporting.provenance import atomic_json, write_evaluation_provenance
from edge_finer_research.reporting.render import render_summary


ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.repo = ROOT / "results" / "test_runtime" / uuid4().hex
        self.repo.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.repo)
        self.results = self.repo / "results"

    def make_run(self, method="02_edgecam", dataset="coverage_hifi_test", *, pf1=0.2, hashes=True):
        split = "test" if dataset == "coverage_hifi_test" else "val"
        manifest_name = "coverage_hifi_test.csv" if split == "test" else "casia_v2.csv"
        manifest = self.repo / "manifests" / manifest_name
        rows = [
            ManifestRow(f"{split}_{i}", dataset, split, f"group_{i}", f"{i}.png", f"{i}_gt.png",
                        int(i > 0), mask_sha256=("a" if i == 1 else "b") * 64 if hashes else "",
                        width=2, height=2, source_revision="fixture_v1")
            for i in range(2 if split == "test" else 3)
        ]
        write_manifest(rows, manifest)
        cam = self.results / method / dataset
        sop = cam.with_name(dataset + "_sop")
        evaluation = cam.with_name(dataset + "_sop_evaluation")
        metadata = {
            "status": "completed", "cam_provider": METHODS[method][2],
            "manifest_path": str(manifest), "manifest_sha256": sha256_file(manifest),
            "split": split, "samples": len(rows), "total_checkpoints": 4,
            "checkpoint_sha256": [str(i) * 64 for i in range(1, 5)],
            "checkpoint_epochs": list(range(1, 5)), "classification_gate": 0.5,
            "final_threshold": 0.05 if split == "test" else 0.5, "dtype": "float32",
            "reference_runs": {"edgecam": {}, "finer_cam": {}},
            "mcg_cache": {"mode": "accurate", "top_k": 50, "proposal_dir": f"cache/{dataset}",
                          "read_only": True, "sample_npz_and_metadata_sha256": "a" * 64},
        }
        atomic_json(cam / "run_metadata.json", metadata)
        atomic_json(cam / "completed.json", {"status": "completed", "samples": len(rows), "total_epochs": 4})
        atomic_json(sop / "completed.json", {
            "status": "completed", "split": split, "samples": len(rows), "proposal_format": "mcg_hwk",
            "expected_count": 50, "kernel_size": 3, "morphology_iterations": 1,
            "ground_truth_used_for_selection": False, "scoring": "paper_eq_7_8_sum",
        })
        if method != "02_edgecam":
            atomic_json(cam / "classification_parity.json", {
                "passed": True, "samples": len(rows), "max_abs_fake_probability_difference": 0,
                "predicted_label_mismatches": [], "fake_probability_mismatches": [],
                "valid_epoch_count_mismatches": [], "epoch_comparison": "counts",
            })
        for i, row in enumerate(rows):
            atomic_json(cam / f"{row.sample_id}.json", {"valid_epochs": i * 2, "total_epochs": 4})
        write_csv(cam / "image_predictions.csv", [
            {"sample_id": row.sample_id, "label": row.label, "predicted_label": row.label,
             "fake_score": 0.8 if row.label else 0.2} for row in rows
        ])
        write_csv(sop / "selection_index.csv", [{"sample_id": row.sample_id, "proposal_rank_one_based": 1}
                                                for row in rows])
        write_csv(evaluation / "per_image.csv", [
            {"sample_id": row.sample_id, "tp": 1, "tn": 3, "fp": 0, "fn": 0}
            for row in rows if row.label
        ])
        atomic_json(evaluation / "metrics.json", {
            "image_auc": 0.75, "image_f1": 0.5, "positive_class_f1_diagnostic": 0.6,
            "pixel_f1": pf1, "iou": 0.6, "c_f1": 0.42, "samples": len(rows) - 1,
            "metric_protocol": {"pixel_scope": "fake", "pixel_aggregation": "macro_per_image",
                                "image_f1": "harmonic_mean(sensitivity,specificity)", "mask_foreground": "nonzero"},
        })
        return argparse.Namespace(cam=cam, output_dir=evaluation, prediction_dir=sop, rows=rows,
                                  manifest=manifest, image_predictions=cam / "image_predictions.csv",
                                  split=split, pixel_scope="fake", prediction_suffix="__post_sop.npy")

    def summary(self):
        return build_summary(self.repo, self.results)

    def find(self, method):
        return next(run for run in self.summary()["runs"] if run["identity"]["method"] == method)

    def cli(self, *flags):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/build_experiment_summary.py"),
             "--repo-root", str(self.repo), *map(str, flags)],
            env=env, capture_output=True, text=True, encoding="utf-8",
        )

    def test_all_four_methods_two_cohorts_and_compact_markdown(self):
        for dataset in ("casia_v2_val", "coverage_hifi_test"):
            for i, method in enumerate(METHODS):
                self.make_run(method, dataset, pf1=(i + 1) / 10)
        summary = self.summary()
        self.assertEqual(summary["schema_version"], 1)
        self.assertEqual(summary["status_counts"], {"completed": 8, "partial": 0, "failed": 0})
        self.assertEqual({item["dataset"]["pixel_evaluation_samples"] for item in summary["runs"]}, {1, 2})
        self.assertEqual({item["metric_protocol"]["image_level_samples"] for item in summary["runs"]}, {2, 3})
        markdown = render_summary(summary)
        self.assertIn("## CASIAv2 validation (val)", markdown)
        self.assertIn("## COVERAGE test (test)", markdown)
        self.assertIn("**0.4000**", markdown)
        self.assertLess(len(markdown.splitlines()), 150)
        self.assertNotIn("test_1", markdown)
        self.assertNotIn("test_1", json.dumps(summary))

    def test_missing_metrics_and_missing_parity_are_unavailable(self):
        edge = self.make_run()
        finer = self.make_run("03_finer_cam")
        (edge.output_dir / "metrics.json").unlink()
        (finer.cam / "classification_parity.json").unlink()
        report = self.find("EdgeCAM")
        self.assertEqual(report["identity"]["status"], "partial")
        self.assertIsNone(report["metrics"]["pixel_f1"])
        report = self.find("Finer-CAM")
        self.assertEqual(report["identity"]["status"], "completed")
        self.assertIsNone(report["classification_parity"]["passed"])
        self.assertIn("parity_missing", {item["code"] for item in report["warnings"]})

    def test_partial_checkpoint_counts_and_failed_log_only_run(self):
        fixture = self.make_run()
        (fixture.cam / "completed.json").unlink()
        path = fixture.cam / "run_metadata.json"
        atomic_json(path, {**json.loads(path.read_text()), "status": "running"})
        atomic_json(fixture.cam / ".streaming_state/progress.json", {
            "completed_checkpoint_count": 2, "skipped_checkpoint_count": 1, "failed_checkpoint_count": 0,
        })
        log = self.results / "03_finer_cam/logs/coverage_hifi_test/run.fail/run.log"
        log.parent.mkdir(parents=True)
        log.write_text("FileNotFoundError: Missing MCG cache pair\nFailed in preflight_and_streaming.\n")
        edge, finer = self.summary()["runs"]
        self.assertEqual(edge["identity"]["status"], "partial")
        cp = edge["model"]["checkpoints"]
        self.assertEqual((cp["expected_count"], cp["discovered_count"], cp["processed_count"], cp["skipped_count"]), (4, 4, 2, 1))
        self.assertEqual(finer["identity"]["status"], "failed")
        self.assertIsNone(finer["model"]["checkpoints"]["processed_count"])
        self.assertIn("Eksik MCG", finer["last_attempt"]["diagnostic"])

    def test_epoch_statistics_and_map_average_checkpoint_reuse(self):
        self.make_run("04_fusion/map_average", "casia_v2_val")
        report = self.find("Map Average")
        cp = report["model"]["checkpoints"]
        self.assertEqual((cp["processed_count"], cp["discovered_count"], cp["source_checkpoint_count"]), (0, None, 4))
        self.assertEqual(cp["source_checkpoint_compatibility"], "recorded_match")
        self.assertIsNone(cp["failed_count"])
        self.assertEqual(report["cam"]["valid_epochs_per_image"],
                         {"observed_images": 3, "expected_images": 3, "min": 0, "mean": 2, "max": 4,
                          "zero_valid_epoch_images": 1})

    def test_old_cohorts_and_new_provenance_cannot_be_mixed(self):
        legacy = self.make_run()
        other = self.make_run("03_finer_cam", "casia_v2_val")
        path = legacy.output_dir / "per_image.csv"
        original = path.read_bytes()
        path.write_bytes((other.output_dir / "per_image.csv").read_bytes())
        self.assertEqual(self.find("EdgeCAM")["identity"]["status"], "failed")
        path.write_bytes(original)
        write_evaluation_provenance(legacy, {row.sample_id: row.mask_sha256 for row in legacy.rows if row.label})
        self.assertEqual(self.find("EdgeCAM")["dataset"]["ground_truth"]["status"], "hash_bound")
        metrics = legacy.output_dir / "metrics.json"
        atomic_json(metrics, {**json.loads(metrics.read_text()), "pixel_f1": 0.99})
        bad = self.find("EdgeCAM")
        self.assertEqual(bad["identity"]["status"], "failed")
        self.assertIsNone(bad["metrics"]["pixel_f1"])

    def test_comparison_requires_matching_ground_truth_and_zero_safe_baseline(self):
        self.make_run(pf1=0)
        finer = self.make_run("03_finer_cam", pf1=0.4)
        delta = self.find("Finer-CAM")["delta_vs_edgecam"]
        self.assertEqual(delta["pixel_f1_absolute"], 0.4)
        self.assertIsNone(delta["pixel_f1_relative_percent"])
        write_evaluation_provenance(finer, {finer.rows[1].sample_id: "c" * 64})
        self.assertEqual(self.find("Finer-CAM")["identity"]["status"], "failed")
        self.assertIsNone(self.find("Finer-CAM")["delta_vs_edgecam"])

    def test_missing_mask_hashes_never_allow_ranking(self):
        self.make_run(hashes=False)
        self.make_run("03_finer_cam", hashes=False, pf1=0.4)
        self.assertIsNone(self.find("Finer-CAM")["delta_vs_edgecam"])
        self.assertNotIn("**0.4000**", render_summary(self.summary()))

    def test_all_historical_rebuild_and_resume_deduplicate(self):
        fixture = self.make_run("03_finer_cam")
        original = (fixture.output_dir / "metrics.json").read_bytes()
        result = self.cli("--all")
        self.assertEqual(result.returncode, 0, result.stderr)
        central = self.results / "00_metadata/experiment_summary.json"
        first = central.read_bytes()
        self.assertTrue((fixture.cam / "experiment_summary.md").is_file())
        self.assertEqual(self.cli("--all").returncode, 0)
        self.assertEqual(central.read_bytes(), first)
        attempt = self.results / "03_finer_cam/logs/coverage_hifi_test/run.resumed"
        attempt.mkdir(parents=True)
        result = self.cli("--run-dir", fixture.cam, "--attempt-dir", attempt, "--outcome", "completed",
                          "--resume-used", "--prior-completed")
        self.assertEqual(result.returncode, 0, result.stderr)
        runs = json.loads(central.read_text(encoding="utf-8"))["runs"]
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0]["cam"]["resume_used"])
        self.assertEqual((fixture.output_dir / "metrics.json").read_bytes(), original)

    def test_failed_retry_preserves_previous_completed_run(self):
        fixture = self.make_run("03_finer_cam")
        attempt = self.results / "03_finer_cam/logs/coverage_hifi_test/run.failed_retry"
        attempt.mkdir(parents=True)
        result = self.cli("--run-dir", fixture.cam, "--attempt-dir", attempt, "--outcome", "failed",
                          "--failed-stage", "preflight_and_streaming", "--prior-completed")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.find("Finer-CAM")
        self.assertEqual(report["identity"]["status"], "completed")
        self.assertEqual(report["last_attempt"]["status"], "failed")
        self.assertEqual(report["metrics"]["pixel_f1"], 0.2)

    def test_legacy_final_log_detects_replaced_metrics_without_recalculation(self):
        fixture = self.make_run("03_finer_cam")
        log = self.results / "03_finer_cam/logs/coverage_hifi_test/run.original/run.log"
        log.parent.mkdir(parents=True)
        path = fixture.output_dir / "metrics.json"
        metrics = json.loads(path.read_text())
        log.write_text(f"Metrics JSON: {path}\n" + json.dumps(metrics), encoding="utf-8")
        self.assertEqual(self.find("Finer-CAM")["identity"]["status"], "completed")
        atomic_json(path, {**metrics, "pixel_f1": 0.65})
        report = self.find("Finer-CAM")
        self.assertEqual(report["identity"]["status"], "failed")
        self.assertIsNone(report["metrics"]["pixel_f1"])

    def test_evaluation_sidecar_does_not_change_metrics(self):
        fixture = self.make_run(hashes=False)
        mask_root = self.repo / "masks"
        mask_root.mkdir()
        for row in fixture.rows:
            mask = np.array([[255, 0], [0, 0]], np.uint8) if row.label else np.zeros((2, 2), np.uint8)
            Image.fromarray(mask).save(mask_root / row.mask_relpath)
            np.save(fixture.prediction_dir / f"{row.sample_id}__post_sop.npy", mask > 0)
        script = ROOT / "scripts/evaluate.py"
        args = [str(script), "--manifest", str(fixture.manifest), "--mask-root", str(mask_root),
                "--prediction-dir", str(fixture.prediction_dir), "--image-predictions", str(fixture.image_predictions),
                "--split", "test", "--prediction-suffix", "__post_sop.npy", "--pixel-scope", "fake", "--output-dir"]
        plain = self.repo / "plain"
        with patch.object(sys, "argv", [*args, str(plain)]):
            runpy.run_path(str(script), run_name="__main__")
        with self.assertRaises(FileExistsError), patch.object(sys, "argv", [*args, str(plain), "--report-provenance"]):
            runpy.run_path(str(script), run_name="__main__")
        with patch.object(sys, "argv", [*args, str(self.repo / "recorded"), "--report-provenance"]):
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual((plain / "metrics.json").read_bytes(), (self.repo / "recorded/metrics.json").read_bytes())
        self.assertTrue((self.repo / "recorded/evaluation_provenance.json").is_file())

    def test_future_descriptor_and_atomic_failure_preserve_previous_json(self):
        directory = self.results / "07_future/new_run"
        atomic_json(directory / "reporting.json", {
            "schema_version": 1, "experiment_id": "7", "method": "New method",
            "dataset": "fixture", "split": "val", "sop_expected": False,
        })
        self.assertEqual(discover_runs(self.results)[0].method, "New method")
        path = self.results / "00_metadata/experiment_summary.json"
        atomic_json(path, {"old": True})
        previous = path.read_bytes()
        with patch("edge_finer_research.reporting.provenance.os.replace", side_effect=OSError("injected")):
            with self.assertRaises(OSError):
                atomic_json(path, {"new": True})
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(path.parent.glob(".*.tmp")), [])
