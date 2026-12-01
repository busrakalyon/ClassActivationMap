from __future__ import annotations

import csv
import json
import shutil
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image

from edge_finer_research.cams.streaming_fusion import StreamingMaxState, load_state, save_state_atomic
from edge_finer_research.data.benchmarks import (
    KNOWN_EXTRA, build_casia, build_plus, fingerprints, inspect_mask, normalized_index_digest,
    overlap_counts, parse_mvss_index, reconcile_indexes,
)
from edge_finer_research.data.manifest import ManifestRow, sha256_file, validate_manifest, write_manifest
from edge_finer_research.reporting import experiment_summary as summary
from edge_finer_research.reporting.provenance import atomic_json

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from audit_benchmarks import inspect_reference_pairs, scan_external
from benchmark_cam_cache import cache_protocol, sample_key, seed_states, select_reusable
from evaluate import main as evaluate
import run_casia_benchmark as runner
from run_casia_benchmark import verify_pixel_parity
from stream_edgecam_fusion import state_path
from stream_finer_cam_fusion import pending_rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        scratch = REPO / "results/test_runtime"
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = scratch / uuid4().hex
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.images, self.masks, self.corel = (self.root / name for name in ("images", "masks", "corel"))
        self.images.mkdir()
        self.masks.mkdir()
        self.corel.mkdir()
        self.real = "Au_art_0001.jpg"
        self.fake = "Sp_D_CND_A_art0001_nat0002_0001.jpg"
        self.mask = Path(self.fake).stem + "_gt.png"
        original = (
            f"./CASIAv1/Au/{self.real} None 0\n"
            f"./CASIAv1/TP/Sp/{self.fake} ./CASIAv1/mask/Sp/{self.mask} 1\n"
        )
        plus = (
            f"./corel-1k/training_set/flowers/640.jpg None 0\n"
            f"./CASIAv1/TP/Sp/{self.fake} ./CASIAv1/mask/Sp/{self.mask} 2\n"
        )
        self.original, self.plus = parse_mvss_index(original), parse_mvss_index(plus)
        self.rows = []
        for label, name in enumerate((self.real, self.fake)):
            pixels = np.arange(label * 30, label * 30 + 16, dtype=np.uint8).reshape(4, 4)
            Image.fromarray(pixels).save(self.images / name)
            self.rows.append(ManifestRow(f"id{label}", "casia_v1", "test", f"g{label}", name,
                                         self.mask if label else "", label, width=4, height=4))
        self.binary = np.eye(4, dtype=np.uint8) * 255
        Image.fromarray(self.binary).save(self.masks / self.mask)

    def audit(self, *, allow=False):
        return build_casia(self.original, self.rows, self.images, self.masks, allow_pixel_exclusions=allow)

    def test_published_categories_share_fake_pairs(self):
        reconcile_indexes(self.original, self.plus, replacements=1)
        self.assertEqual(self.plus[1].category, 2)
        with self.assertRaisesRegex(ValueError, "fake image/mask"):
            reconcile_indexes(self.original, self.plus[:1], replacements=1)
        with self.assertRaisesRegex(ValueError, "Invalid index path"):
            parse_mvss_index("./CASIAv1/../changed.jpg None 0")
        self.assertEqual(normalized_index_digest("a\r\nb\r\n"), normalized_index_digest("a\nb\n"))

    def test_known_extra_is_inventoried_and_not_silently_used(self):
        Image.fromarray(self.binary).save(self.images / KNOWN_EXTRA)
        audited, details = self.audit()
        self.assertEqual(len(audited), 2)
        self.assertEqual(details["outside_published_index"], [KNOWN_EXTRA])
        self.assertTrue(details["known_extra"]["present_in_image_root"])
        self.assertFalse(details["known_extra"]["in_published_index"])
        self.assertEqual(details["known_extra"]["matching_mask_candidates"], [])

    def test_missing_or_wrong_size_gt_requires_opt_in(self):
        Image.fromarray(self.binary[:, :-1]).save(self.masks / self.mask)
        audited, details = self.audit()
        self.assertIn("size mismatch", details["errors"][0]["reason"])
        self.assertEqual(audited[1].mask_relpath, "")
        (self.masks / self.mask).unlink()
        audited, details = self.audit(allow=True)
        self.assertFalse(details["errors"])
        self.assertEqual(len(details["pixel_exclusions"]), 1)
        self.assertTrue(validate_manifest(audited))
        self.assertFalse(validate_manifest(audited, allow_unmasked_fake=True))

    def test_plus_only_uses_exact_index_paths_and_keeps_fake_hashes(self):
        audited, _ = self.audit()
        directory = self.corel / "training_set/flowers"
        directory.mkdir(parents=True)
        Image.fromarray(self.binary).save(directory / "641.jpg")
        plus, issues = build_plus(self.plus, audited, self.images, self.corel, self.root)
        self.assertEqual(len(plus), 1)
        self.assertIn("640.jpg", issues[0]["image"])
        Image.fromarray(self.binary).save(directory / "640.jpg")
        plus, issues = build_plus(self.plus, audited, self.images, self.corel, self.root)
        self.assertFalse(issues)
        self.assertEqual(plus[0].sample_id, audited[1].sample_id)
        self.assertEqual(plus[0].image_sha256, audited[1].image_sha256)
        self.assertEqual(plus[0].mask_sha256, audited[1].mask_sha256)
        self.assertEqual(plus[1].mask_relpath, "")
        overlap = overlap_counts(fingerprints(audited, self.images), fingerprints(plus, self.root))
        self.assertEqual(overlap["exact_right_images_by_label"], {"0": 0, "1": 1})

    def test_external_inventory_is_blocked_for_unverified_mask_source(self):
        args = Namespace(dataset="columbia_full", image_root=self.images, mask_root=self.masks,
                         reviewed_manifest=None, reviewed_source=None)
        result = scan_external(args)
        self.assertFalse(result["benchmark_ready"])
        self.assertEqual(result["image_inventory"]["files"], 2)
        self.assertEqual(result["expected"], {"authentic": 183, "fake": 180})
        mask_path = self.masks / "sample_edgemask.png"
        Image.fromarray(self.binary).save(mask_path)
        manifest = self.root / "external.csv"
        row = ManifestRow("external", "columbia_full", "test", "external", self.fake,
                          mask_path.name, 1, image_sha256=sha256_file(self.images / self.fake),
                          mask_sha256=sha256_file(mask_path), width=4, height=4)
        write_manifest([row], manifest)
        args.reviewed_manifest = args.reviewed_source = manifest
        result = scan_external(args)
        self.assertIn("edgemask", result["reviewed_manifest"]["errors"][0]["reason"])

    def test_nonbinary_mask_rejected_without_repair(self):
        mask_path = self.masks / self.mask
        self.binary[0, 1] = 20
        Image.fromarray(self.binary).save(mask_path)
        original = mask_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "binary"):
            inspect_mask(mask_path, (4, 4))
        self.assertEqual(original, mask_path.read_bytes())

    def test_external_reference_pairs_validate_original_mask_and_crosswalk(self):
        audited, _ = self.audit()
        row = audited[1]
        crosswalk = self.root / "pairs.csv"
        write_csv(crosswalk, [{"fake_relpath": row.image_relpath, "original_relpath": self.real,
                              "mask_relpath": row.mask_relpath}])
        checked = inspect_reference_pairs(crosswalk, audited, self.images, self.masks)
        self.assertEqual((checked["reviewed_fakes"], checked["unique_original_bytes"]), (1, 1))
        self.assertFalse(checked["errors"])
        write_csv(crosswalk, [{"fake_relpath": row.image_relpath, "original_relpath": row.image_relpath,
                              "mask_relpath": row.mask_relpath}])
        checked = inspect_reference_pairs(crosswalk, audited, self.images, self.masks)
        self.assertIn("identical", checked["errors"][0]["reason"])

    def test_cache_identity_must_match_method_and_sample(self):
        audited, _ = self.audit()
        row = audited[1]
        records = {row.sample_id: row}
        source = self.root / "prior"
        destination = self.root / "next"
        directory = destination / ".streaming_state"
        directory.mkdir(parents=True)
        source_path = state_path(source / ".streaming_state", row.sample_id)
        state = StreamingMaxState(np.eye(4, dtype=np.float32), 2, 3,
                                  np.array([0.1, 0.5], dtype=np.float32), 1, 0.6)
        save_state_atomic(source_path, state, sample_id=row.sample_id)
        entries = {row.sample_id: {"sample": sample_key(row), "state_sha256": sha256_file(source_path)}}
        reused = select_reusable(audited, records, entries)
        args = Namespace(reuse_from=source, output_dir=destination)
        contract = {"image_size": 4, "total_checkpoints": 3, "cam_provider": "edgecam"}
        seed_states(args, audited, contract, reused, state_path)
        seed_states(args, audited, contract, reused, state_path)
        self.assertEqual(pending_rows(directory, audited, 0, 3, reused=reused), [0])
        loaded = load_state(state_path(directory, row.sample_id), expected_sample_id=row.sample_id)
        np.testing.assert_array_equal(loaded.map, state.map)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            select_reusable(audited, records, {row.sample_id: {**entries[row.sample_id], "sample": {}}})
        with self.assertRaisesRegex(ValueError, "state SHA256"):
            seed_states(args, audited, contract, {row.sample_id: "bad"}, state_path)
        self.assertNotEqual(cache_protocol(contract, {}), cache_protocol({**contract, "cam_provider": "finer"}, {}))
        self.assertNotEqual(cache_protocol(contract, {}), cache_protocol({**contract, "checkpoint_sha256": ["new"]}, {}))

    def test_optional_valid_fake_keeps_all_image_scores_and_casia_pixel_parity(self):
        audited, _ = self.audit()
        unmasked = ManifestRow("without_gt", "casia_v1", "test", "g2", "unmasked.jpg", "", 1, width=4, height=4)
        predictions = self.root / "predictions"
        predictions.mkdir()
        np.save(predictions / "id1__post_sop.npy", self.binary > 0)
        outputs = []
        for tag, real_id, probability in (("v1", "id0", 0.15), ("plus", "corel", 0.99)):
            authentic = ManifestRow(real_id, tag, "test", "g0", "auth.jpg", "", 0, width=4, height=4)
            rows = [authentic, audited[1], unmasked]
            manifest = self.root / f"{tag}.csv"
            output = self.root / tag
            classification = self.root / f"{tag}_prediction.csv"
            write_manifest(rows, manifest)
            scores = [probability, 0.95, 0.85]
            write_csv(classification, [
                {"sample_id": row.sample_id, "label": row.label, "fake_score": score,
                 "predicted_label": int(score >= 0.5)} for row, score in zip(rows, scores)
            ])
            args = ["evaluate.py", "--manifest", str(manifest), "--mask-root", str(self.masks),
                    "--prediction-dir", str(predictions), "--image-predictions", str(classification),
                    "--output-dir", str(output), "--pixel-scope", "valid_fake", "--report-provenance",
                    "--prediction-suffix", "__post_sop.npy"]
            with patch.object(sys, "argv", args):
                evaluate()
            outputs.append(output)
        parity = verify_pixel_parity(*outputs)
        self.assertTrue(parity["passed"])
        self.assertEqual((parity["compared_pixel_samples"], parity["pixel_f1"], parity["iou"]), (1, 1.0, 1.0))
        original, plus = (json.loads((path / "metrics.json").read_text()) for path in outputs)
        self.assertNotEqual(original["image_auc"], plus["image_auc"])
        plus["pixel_f1"] = 0.5
        atomic_json(outputs[1] / "metrics.json", plus)
        self.assertFalse(verify_pixel_parity(*outputs)["passed"])

    def test_summary_discovers_casia_benchmarks_as_separate_test_sets(self):
        for method in summary.METHODS:
            for name in ("casia_v1_benchmark", "casia_v1plus_benchmark"):
                directory = self.root / method / name
                atomic_json(directory / "run_metadata.json", {"status": "running"})
        found = summary.discover_runs(self.root)
        self.assertEqual(len(found), 8)
        self.assertEqual({item.dataset for item in found}, {"casia_v1_benchmark", "casia_v1plus_benchmark"})
        self.assertEqual({item.split for item in found}, {"test"})

    def test_four_methods_use_same_cache_and_resume_rejects_changed_protocol(self):
        audited, _ = self.audit()
        manifest = self.root / "benchmark.csv"
        write_manifest(audited, manifest)
        audit = self.root / "audit.json"
        atomic_json(audit, {"status": "verified"})
        options = Namespace(dataset=runner.PLUS, resume=False, audit=audit, checkpoint_dir=self.root / "epoch",
                            mcg_root=self.root / "mcg")
        proposals, metadata = self.root / "proposals", self.root / "metadata"
        receipt = {"samples": 2, "proposal_dir": str(proposals), "metadata_dir": str(metadata), "sha": "1"}
        stages = []

        def run(script, *args, log):
            stages.append((script, args))
            if "--output-dir" in args:
                dest = args[args.index("--output-dir") + 1]
                dest.mkdir(parents=True, exist_ok=True)
                markers = {"evaluate.py": "evaluation_provenance.json", "visualize_sop_results.py": "visualization_manifest.json"}
                atomic_json(dest / markers.get(script, "completed.json"), {"status": "completed"})

        with (patch.object(runner, "RESULTS", self.root / "results"),
              patch.object(runner, "run_python", side_effect=run),
              patch.object(runner, "verify_pixel_parity", return_value={"passed": True})):
            for method in runner.METHODS:
                runner.run_method(method, options, manifest, self.images, self.masks, proposals, metadata, receipt)
            heads = [stages[i] for i in range(0, len(stages), 5)]
            self.assertEqual([script for script, _ in heads], ["stream_edgecam_fusion.py", "stream_finer_cam_fusion.py",
                                                               "run_hybrid_fusion.py", "run_hybrid_fusion.py"])
            self.assertNotIn("--reuse-from", heads[2][1])
            self.assertTrue(all("--reuse-from" in heads[index][1] for index in (0, 1, 3)))
            self.assertTrue(all(args[args.index("--proposal-dir") + 1] == proposals
                                for script, args in stages if script == "apply_sop.py"))
            options.resume = True
            with self.assertRaisesRegex(ValueError, "Pipeline inputs changed"):
                runner.run_method("edgecam", options, manifest, self.images, self.masks,
                                  proposals, metadata, {**receipt, "sha": "2"})


if __name__ == "__main__":
    unittest.main()
