import argparse
import csv
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import balanced_benchmark_report as report
import apply_sop
import evaluate
import run_balanced_benchmark as runner
from attention_inputs import BENCHMARKS, cache_paths, paths_for, validate_rows
from bootstrap_attention_baselines import casia_reuse
from retire_legacy_checkpoints import old_inventory
from train_edgecam_classifier import training_sampler
from edge_finer_research.data.manifest import ManifestRow, sha256_file, write_manifest
from edge_finer_research.reporting.provenance import atomic_json, fingerprint


def predictions(labels, scores, decisions=None):
    return [{"label": label, "fake_score": score, "predicted_label": pred}
            for label, score, pred in zip(labels, scores, decisions or [0] * len(labels), strict=True)]


class BalancedSamplingTests(unittest.TestCase):
    def test_seeded_train_only_weights_and_natural_legacy_default(self):
        rows = [SimpleNamespace(label=y, split="train") for y in ([0] * 7 + [1] * 3)]
        first, metadata = training_sampler(rows, balanced=True, seed=42)
        second, _ = training_sampler(rows, balanced=True, seed=42)
        self.assertTrue(first.replacement)
        self.assertEqual(len(first), len(rows))
        self.assertEqual(first.weights.tolist(), [1 / 7] * 7 + [1 / 3] * 3)
        self.assertEqual(list(first), list(second))
        self.assertEqual(list(first), list(second))
        self.assertEqual(metadata["train_class_counts"], {0: 7, 1: 3})
        self.assertEqual(metadata["validation"], "natural_order_unweighted")
        self.assertIsNone(training_sampler(rows, balanced=False, seed=42)[0])
        with self.assertRaises(ValueError):
            training_sampler([*rows, SimpleNamespace(label=0, split="val")], balanced=True, seed=42)


class OperatingPointTests(unittest.TestCase):
    def test_exact_tie_prefers_specificity_and_uses_inclusive_cutoff(self):
        val = predictions([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6])
        # At .9 sensitivity/specificity are (1/2, 1), at .7 (1, 1/2).
        self.assertEqual(report.select_threshold(val), 0.9)
        record = report.decision_metrics(val, 0.9, 0.3)
        self.assertEqual((record["tp"], record["fp"]), (1, 0))
        self.assertEqual(record["image_auc"], report.decision_metrics(val)["image_auc"])
        self.assertNotEqual(record["image_f1"], report.decision_metrics(val)["image_f1"])

    def test_tied_scores_are_one_group_fake_only_undefined(self):
        rows = predictions([1, 0], [0.7, 0.7])
        self.assertGreater(report.select_threshold(rows), 0.7)
        for key in ("image_auc", "image_f1", "specificity", "c_f1"):
            self.assertIsNone(report.decision_metrics(rows[:1], 0.5, 0.6)[key])
        with self.assertRaises(ValueError):
            report.select_threshold(rows[:1])

    def test_delta_requires_same_gt_and_method(self):
        proto = {"cam": {"config": "c", "method": "e", "base_config": "c", "fusion": "max"},
                 "sop": {"scoring": "paper"}}
        run = {"manifest_sha256": "a", "ground_truth_sha256": "b", "metric_protocol": "fake",
               "pixel_id_set_sha256": "s", "localization_protocol": proto, "gt_binding": "hash_bound",
               "pixel_f1": 0.75, "iou": 0.5}
        self.assertEqual(report.pixel_delta(run, {**run, "pixel_f1": 0.5})["pixel_f1"], 0.25)
        for key in ("manifest_sha256", "ground_truth_sha256", "localization_protocol", "gt_binding"):
            self.assertEqual(report.pixel_delta(run, {**run, key: "unexpected"})["status"], "unavailable")


class BenchmarkFilesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.image_dir = self.base / "images"
        self.mask_dir = self.base / "masks"
        self.image_dir.mkdir()
        self.mask_dir.mkdir()
        for filename in ("real.png", "fake.png"):
            Image.new("RGB", (2, 2)).save(self.image_dir / filename)
        self.mask = self.mask_dir / "mask.png"
        original = Image.new("L", (2, 2))
        original.putdata([0, 42, 255, 0])
        original.save(self.mask)
        self.rows = [ManifestRow("a", report.VAL, "val", "a", "real.png", "", 0, width=2, height=2),
                     ManifestRow("f", report.VAL, "val", "f", "fake.png", "mask.png", 1, width=2, height=2)]
        self.manifest = self.base / "val.csv"
        write_manifest(self.rows, self.manifest)

    def test_casiav2_nonzero_matches_evaluate_does_not_relax_other_data(self):
        accepted = validate_rows(self.rows, self.image_dir, self.mask_dir, "fake", set(), dataset=report.VAL)
        self.assertEqual(accepted["f"]["gt_sha256"], sha256_file(self.mask))
        for tag in BENCHMARKS.keys() - {report.VAL}:
            rows = self.rows
            if tag == "columbia_full":
                (self.image_dir / "4cam_auth").mkdir()
                (self.image_dir / "4cam_splc").mkdir()
                for name in ("4cam_auth/a.tif", "4cam_splc/f.tif"):
                    Image.new("RGB", (2, 2)).save(self.image_dir / name)
                rows = [replace(self.rows[0], image_relpath="4cam_auth/a.tif"),
                        replace(self.rows[1], image_relpath="4cam_splc/f.tif")]
            with self.assertRaisesRegex(ValueError, "reviewed binary"):
                validate_rows(rows, self.image_dir, self.mask_dir, "fake", set(), dataset=tag)
        for value in (0, 42):
            Image.new("L", (2, 2), value).save(self.mask)
            with self.assertRaisesRegex(ValueError, "foreground and background"):
                validate_rows(self.rows, self.image_dir, self.mask_dir, "fake", set(), dataset=report.VAL)

    def test_evaluation_report_binds_validation_predictions_and_actual_gt(self):
        import numpy as np
        cam = self.base / "cam"
        sop = self.base / "cam_sop"
        evaluation = self.base / "cam_sop_evaluation"
        cam.mkdir()
        sop.mkdir()
        np.save(sop / "f__post_sop.npy", np.array([[False, True], [True, False]]), allow_pickle=False)
        atomic_json(sop / "completed.json", {"status": "completed"})
        (sop / "selection_index.csv").write_text("sample_id\na\nf\n", encoding="utf-8")
        with (cam / "image_predictions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerows([
                ("sample_id", "label", "predicted_label", "fake_score"),
                ("a", 0, 0, 0.1), ("f", 1, 0, 0.3),
            ])
        hashes = ["a" * 64] * 100
        atomic_json(cam / "run_metadata.json", {
            "manifest_sha256": sha256_file(self.manifest), "checkpoint_sha256": hashes,
            "status": "completed", "split": "val", "samples": 2,
        })
        args = ["evaluate.py", "--manifest", str(self.manifest), "--mask-root", str(self.mask_dir), "--split", "val",
                "--image-predictions", str(cam / "image_predictions.csv"), "--prediction-dir", str(sop),
                "--output-dir", str(evaluation), "--prediction-suffix", "__post_sop.npy", "--strict-benchmark",
                "--report-provenance"]
        with patch.object(sys, "argv", args):
            evaluate.main()
        point = report.operating_point(cam, self.manifest, hashes)
        current = report.saved_result(cam, "paper_edgecam", self.rows, self.manifest, "val", point,
                                      expected_gt=fingerprint({"f": sha256_file(self.mask)}))
        self.assertEqual((current["pixel_f1"], current["iou"], current["pixel_samples"]), (1, 1, 1))
        self.assertEqual((current["image_default"]["image_f1"], current["image_validation_threshold"]["image_f1"]), (0, 1))
        self.assertEqual(current["image_validation_threshold"]["c_f1"], 1)
        with self.assertRaisesRegex(ValueError, "audited ground truth"):
            report.saved_result(cam, "paper_edgecam", self.rows, self.manifest, "val", point, expected_gt="different")

    def test_shared_cache_and_legacy_root_are_separate(self):
        shared = self.base / "results"
        args = argparse.Namespace(results_root=shared / "02_balanced_benchmark", shared_results_root=shared,
                                  checkpoint_dir=shared / "01_balanced_training/checkpoints")
        runner.ensure_output(args)
        self.assertEqual(cache_paths(args, "edition")[0], shared / "06_shared_sop/mcg_reconstructed/edition")
        args.checkpoint_dir = shared / "01_shared_training/checkpoints"
        with self.assertRaisesRegex(ValueError, "distinct"):
            runner.ensure_output(args)

    def test_columbia_requires_reviewed_full_color_and_hifi_provenance(self):
        receipt = self.base / "audit.json"
        supplied = self.base / "user-review.json"
        atomic_json(supplied, {"source": "Columbia original color + reviewed HiFi mask crosswalk"})
        value = {"status": "verified", "dataset": "columbia_full", "benchmark_ready": True,
                 "source_provenance_confirmed": True, "image_root": str(self.image_dir), "mask_root": str(self.mask_dir),
                 "reviewed_manifest": {"path": str(self.manifest), "sha256": sha256_file(self.manifest),
                                       "source_document": str(supplied), "source_document_sha256": sha256_file(supplied),
                                       "file_audit_passed": True}}
        args = argparse.Namespace(dataset="columbia_full", audit=receipt)
        atomic_json(receipt, value)
        with self.assertRaisesRegex(ValueError, "official_columbia_directory_counts"):
            paths_for(args)
        value["official_columbia_directory_counts"] = {"4cam_auth": 183, "4cam_splc": 180}
        atomic_json(receipt, value)
        with patch.dict("os.environ", {"COLUMBIA_MCG_CACHE_TAG": "columbia_full_reviewed"}):
            self.assertEqual(paths_for(args), (self.manifest, self.image_dir, self.mask_dir, "test",
                                               "fake", "columbia_full_reviewed", receipt))
        with patch.dict("os.environ", {"COLUMBIA_MCG_CACHE_TAG": "../outside"}):
            with self.assertRaisesRegex(ValueError, "cache edition"):
                paths_for(args)
        atomic_json(supplied, {"source": "unexpected"})
        with self.assertRaisesRegex(ValueError, "source review changed"):
            paths_for(args)

    def test_balanced_casia_resume_cannot_reuse_legacy_states(self):
        out = self.base / "balanced/edgecam/casia_v1plus_benchmark"
        source = out.with_name("casia_v1_benchmark")
        atomic_json(source / "completed.json", {"status": "completed"})
        atomic_json(source / ".streaming_state/benchmark_cache.json", {"schema_version": 1})
        self.assertEqual(casia_reuse(out, "casia_v1plus_benchmark", False), source)
        atomic_json(out / ".streaming_state/run_contract.json", {"benchmark": {"cache_source": None}})
        self.assertIsNone(casia_reuse(out, "casia_v1plus_benchmark", True))
        atomic_json(out / ".streaming_state/run_contract.json", {
            "benchmark": {"cache_source": str(self.base / "legacy/casia_v1_benchmark")},
        })
        with self.assertRaisesRegex(ValueError, "local model"):
            casia_reuse(out, "casia_v1plus_benchmark", True)

    def test_interrupted_sop_pair_and_index_can_resume_without_semantic_change(self):
        import numpy as np
        cams = self.base / "cams"
        candidates = self.base / "candidates"
        cams.mkdir()
        candidates.mkdir()
        for row in self.rows:
            np.save(cams / f"{row.sample_id}.npy", np.ones((2, 2), dtype=np.float32))
            proposals = np.zeros((50, 2, 2), dtype=np.uint8)
            proposals[0, 0, 0] = 1
            np.savez(candidates / f"{row.sample_id}.npz", proposals=proposals)
        final, resumed = self.base / "final", self.base / "interrupted"
        common = ["apply_sop.py", "--manifest", str(self.manifest), "--split", "val",
                  "--fused-cam-dir", str(cams), "--proposal-dir", str(candidates), "--proposal-format", "legacy_nhw"]
        with patch.object(sys, "argv", common + ["--output-dir", str(final)]):
            apply_sop.main()
        resumed.mkdir()
        for name in ("f__post_sop.npy", "selection_index.csv"):
            (resumed / name).write_bytes((final / name).read_bytes())
        with patch.object(sys, "argv", common + ["--output-dir", str(resumed), "--resume"]):
            with self.assertRaisesRegex(RuntimeError, "Partial SOP"):
                apply_sop.main()
        with patch.object(sys, "argv", common + ["--output-dir", str(resumed), "--resume", "--recover-interrupted"]):
            apply_sop.main()
        self.assertEqual({p.name: p.read_bytes() for p in final.iterdir()},
                         {p.name: p.read_bytes() for p in resumed.iterdir()})

    def test_checkpoint_sequence_and_legacy_inventory_do_not_delete(self):
        old = self.base / "01_shared_training/checkpoints"
        new = self.base / "01_balanced_training/checkpoints"
        for root in (old, new):
            root.mkdir(parents=True)
            for index in range(1, 101):
                (root / f"epoch_{index:03d}.pt").write_bytes(f"{root.name}:{index}".encode())
            (root / "best_validation_f1.pt").write_bytes(b"best")
            (root / "keep.txt").write_text("keep", encoding="utf-8")
        self.assertEqual(len(runner.checkpoint_series(new)), 100)
        inventory = old_inventory(old)
        self.assertEqual(len(inventory), 101)
        self.assertTrue(all(sha256_file(Path(item["path"])) == item["sha256"] for item in inventory))
        self.assertTrue((old / "keep.txt").is_file())
        (new / "epoch_100.pt").unlink()
        with self.assertRaisesRegex(RuntimeError, r"missing=\[100\]"):
            runner.checkpoint_series(new)

    def test_inventory_continues_after_missing_dataset(self):
        shared = self.base / "results"
        ckpt = shared / "01_balanced_training/checkpoints"
        ckpt.mkdir(parents=True)
        files = []
        for index in range(1, 101):
            path = ckpt / f"epoch_{index:03d}.pt"
            path.write_bytes(b"checkpoints fixture")
            files.append(path)
        args = argparse.Namespace(results_root=shared / "02_balanced_benchmark", shared_results_root=shared,
                                  checkpoint_dir=ckpt, dataset=[report.VAL, "coverage_hifi_test"],
                                  verify_only=True, audits={}, columbia_audit=None,
                                  prepare_mcg=False, mcg_root=self.base)
        def resolve(item):
            if item.dataset == report.VAL:
                raise FileNotFoundError("Val manifest")
            return self.manifest, self.image_dir, self.mask_dir, "val", "fake", item.dataset, None
        with patch.object(runner, "paths_for", side_effect=resolve), patch.object(
            runner, "benchmark_rows", return_value=(self.rows, self.rows,
              {"a": {"gt_sha256": None}, "f": {"gt_sha256": sha256_file(self.mask)}})
        ), patch.object(runner, "verify_cache", return_value={"status": "verified"}), patch.object(
            runner, "run_python"
        ) as launched:
            self.assertEqual(runner.run(args), 1)
            launched.assert_not_called()
        summary = json.loads((args.results_root / "00_metadata/balanced_inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["datasets"][report.VAL]["status"], "blocked")
        self.assertEqual(summary["datasets"]["coverage_hifi_test"]["status"], "ready")
