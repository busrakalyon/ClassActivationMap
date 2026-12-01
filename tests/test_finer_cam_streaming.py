import argparse
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np

from edge_finer_research.cams.epoch_fusion import fuse_epoch_cams
from edge_finer_research.cams.streaming_fusion import (
    discover_epoch_checkpoints, initial_streaming_state, save_state_atomic,
)
from edge_finer_research.config import load_toml
from edge_finer_research.data.manifest import ManifestRow
from edge_finer_research.proposals.mcg import MCGProposalCache, write_mcg_cache_atomic

try:
    import torch
except ModuleNotFoundError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from finer_cam_inputs import compare_classification, read_baseline, verify_cache
    if torch is not None:
        import stream_finer_cam_fusion as streaming

if torch is not None:
    from torch import nn

    from edge_finer_research.cams.base import CAMBatch
    from edge_finer_research.cams.contrastive_edgecam import ContrastiveEdgeCAM
    from edge_finer_research.cams.edgecam import PaperEdgeCAM
    from edge_finer_research.cams.finer_cam import PaperFinerCAM
    from edge_finer_research.models.checkpoints import save_checkpoint_atomic

    class EpochModel(nn.Module):
        def __init__(self, epoch):
            super().__init__()
            self.features = nn.Conv2d(2, 2, 1, bias=False)
            with torch.no_grad():
                self.features.weight.copy_(torch.eye(2).view(2, 2, 1, 1))
            self.epoch = epoch

        def resolve_target_layer(self, _path):
            return self.features

        def forward_logits(self, image):
            first, second = self.features(image).mean(dim=(2, 3)).unbind(1)
            slopes = (0.1, 1.0, 0.5)
            bias = (-1.0, 0.0, 0.75)
            return torch.stack((first, slopes[self.epoch - 1] * second + bias[self.epoch - 1]), 1)


class ScratchTest(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / "results" / "test_runtime" / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)


class InputTests(ScratchTest):
    def test_missing_cache_is_read_only(self):
        for name in ("proposals", "metadata", "mcg", "images"):
            (self.root / name).mkdir()
        row = ManifestRow("sample", "fixture", "test", "group", "sample.png", "sample_mask.png", 1,
                          image_sha256="f" * 64, width=2, height=2)
        paths = [self.root / name for name in ("images", "proposals", "metadata", "mcg")]
        with patch("finer_cam_inputs.mcg_git_commit", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "Missing MCG cache pair"):
                verify_cache([row], *paths)
        self.assertTrue(all(not list(path.iterdir()) for path in paths))
        archive = paths[1] / "sample.npz"
        info = paths[2] / "sample.json"
        write_mcg_cache_atomic(archive, MCGProposalCache(
            np.ones((2, 2, 50), dtype=np.uint8), np.ones(50), np.arange(1, 51, dtype=np.int32)
        ))
        payload = {"generator": "official_mcg_reconstructed", "sample_id": "sample",
                   "image_sha256": "f" * 64, "image_height": 2, "image_width": 2, "saved_top_k": 50,
                   "mcg_mode": "accurate", "mcg_source_commit": "fixture", "proposal_count_total": 50}
        info.write_text(json.dumps(payload), encoding="utf-8")
        before = archive.read_bytes(), info.read_bytes()
        with patch("finer_cam_inputs.mcg_git_commit", return_value="fixture"):
            result = verify_cache([row], *paths)
        self.assertTrue(result["read_only"])
        self.assertEqual((archive.read_bytes(), info.read_bytes()), before)

    def test_coverage_requires_completed_sop_and_evaluation(self):
        root = self.root / "coverage"
        root.mkdir()
        rows = [
            ManifestRow(sample, "fixture", "test", sample, sample + ".png", sample + "_mask.png",
                        label, width=2, height=2)
            for sample, label in (("real", 0), ("fake", 1))
        ]
        (root / "completed.json").write_text(
            json.dumps({"status": "completed", "samples": 2, "total_epochs": 3}), encoding="utf-8"
        )
        expected = {"total_checkpoints": 3, "split": "test"}
        (root / "run_metadata.json").write_text(json.dumps({
            **expected, "cam_provider": "paper_edgecam", "status": "completed",
            "computation_profile": {"actual_backend": {}}, "final_threshold": 0.05,
        }), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            read_baseline(root, rows, expected, require_sop=True)
        sop = root.with_name(root.name + "_sop")
        sop.mkdir()
        (sop / "completed.json").write_text(
            json.dumps({"status": "completed", "samples": 2, "split": "test"}), encoding="utf-8"
        )
        (root / "image_predictions.csv").write_text(
            "sample_id,label,predicted_label,fake_score\nreal,0,0,0.1\nfake,1,1,0.9\n", encoding="utf-8"
        )
        for row in rows:
            (root / f"{row.sample_id}.json").write_text(json.dumps({
                "total_epochs": 3, "method": "max", "valid_epochs": row.label,
            }), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            read_baseline(root, rows, expected, require_sop=True)
        evaluation = root.with_name(root.name + "_sop_evaluation")
        evaluation.mkdir()
        (evaluation / "metrics.json").write_text(json.dumps({
            "metric_protocol": {"pixel_scope": "fake"}, "samples": 1,
            "image_auc": 1.0, "image_f1": 1.0, "pixel_f1": 0.5, "iou": 0.3, "c_f1": 0.667,
        }), encoding="utf-8")
        predictions, counts, reference = read_baseline(root, rows, expected, require_sop=True)
        self.assertEqual([item["predicted_label"] for item in predictions], [0, 1])
        self.assertEqual(counts, {"real": 0, "fake": 1})
        self.assertEqual(reference["pre_sop_pixel_threshold"], 0.05)
        with self.assertRaisesRegex(ValueError, "SOP cache or protocol differs"):
            read_baseline(root, rows, expected, require_sop=True,
                          expected_sop={"proposal_metadata_dir": "another/cache"})

    def test_parity_checks_counts_labels_and_ranking(self):
        expected = [
            {"sample_id": "a", "label": 0, "predicted_label": 0, "fake_score": 0.499999},
            {"sample_id": "b", "label": 1, "predicted_label": 1, "fake_score": 0.500001},
        ]
        counts = {"a": 0, "b": 2}
        self.assertTrue(compare_classification(expected, expected, counts, counts)["passed"])
        self.assertFalse(compare_classification(expected, expected, counts, {**counts, "a": 1})["passed"])
        changed = [{**expected[0], "predicted_label": 1}, expected[1]]
        self.assertFalse(compare_classification(expected, changed, counts, counts)["passed"])
        reordered = [{**expected[0], "fake_score": 0.500002}, expected[1]]
        self.assertFalse(compare_classification(expected, reordered, counts, counts)["passed"])


@unittest.skipUnless(torch is not None, "PyTorch is not installed locally")
class FinerStreamingTests(ScratchTest):
    def test_epoch_order_and_inclusive_probability_gate(self):
        for name in ("epoch_3.pt", "epoch_01.pt", "epoch_002.pt", "best_validation_f1.pt"):
            (self.root / name).touch()
        self.assertEqual(
            [p.name for p in discover_epoch_checkpoints(self.root, expected_epochs=3)],
            ["epoch_01.pt", "epoch_002.pt", "epoch_3.pt"],
        )
        result = CAMBatch(torch.ones(1, 2, 2), torch.tensor([[0., 0.]]), torch.tensor([0]),
                          torch.tensor([1]), torch.tensor([True]))
        state = streaming.update_from_cam(initial_streaming_state((2, 2)), result, target=1, gate=0.5)
        self.assertEqual((state.valid_count, state.predicted_class, state.fake_score), (1, 0, 0.5))

    def test_real_efficientnet_arcface_checkpoint_contract(self):
        config = load_toml(ROOT / "configs" / "experiment1_edgecam.toml")
        model = streaming.build_model(config, pretrained=False).eval()
        checkpoint = self.root / "epoch_001.pt"
        digest = save_checkpoint_atomic({
            "config": config, "epoch": 1, "model_state": model.state_dict(),
            "inference_policy": "label_free_scaled_cosine",
        }, checkpoint)
        self.assertEqual(streaming.checkpoint_hashes([checkpoint]), [digest])
        cpu = torch.device("cpu")
        loaded = streaming.load_shared_model(checkpoint, config, epoch=1, device=cpu)
        with self.assertRaisesRegex(ValueError, "epoch or label-free"):
            streaming.load_shared_model(checkpoint, config, epoch=2, device=cpu)
        images = torch.rand(1, 3, 32, 32)
        layer = loaded.resolve_target_layer(config["model"]["target_layer"])
        with PaperFinerCAM(loaded, layer) as extractor:
            result = extractor.extract(images, 1)
        with torch.no_grad():
            expected = model.forward_logits(images)
        torch.testing.assert_close(result.logits, expected, atol=0, rtol=0)
        self.assertEqual(tuple(result.logits.shape), (1, 2))
        self.assertTrue(torch.isfinite(result.maps).all())

    def test_stream_resume_matches_materialized_and_preserves_baseline_predictions(self):
        self.exercise_stream_resume(PaperFinerCAM, "finer_cam")

    def test_contrastive_edgecam_stream_resume_matches_materialized(self):
        self.exercise_stream_resume(ContrastiveEdgeCAM, "contrastive_edgecam")

    def exercise_stream_resume(self, extractor_type, method):
        rows = [
            ManifestRow(sample, "fixture", "val", sample, sample + ".png", sample + "_mask.png",
                        label, width=3, height=4)
            for sample, label in (("real", 0), ("fake", 1))
        ]
        samples = [
            torch.tensor([[[3., 4.], [5., 6.]], [[0., 0.], [1., 0.]]]),
            torch.tensor([[[0., 1.], [0., 1.]], [[1., 0.], [2., 0.]]]),
        ]
        checkpoints = [self.root / f"epoch_{epoch:03}.pt" for epoch in (1, 2, 3)]
        expected_maps, expected_counts, expected_predictions = {}, {}, []
        for row, image in zip(rows, samples, strict=True):
            cams, valid = [], []
            for epoch in (1, 2, 3):
                model = EpochModel(epoch).eval()
                with PaperEdgeCAM(model, model.features) as baseline:
                    prediction = baseline.extract(image[None], 1)
                with extractor_type(model, model.features) as candidate:
                    finer = candidate.extract(image[None], 1)
                prob = float(prediction.logits.softmax(1)[0, 1])
                valid.append(prob >= 0.5)
                cams.append(finer.maps[0].numpy())
            materialized = fuse_epoch_cams(cams, valid=valid)
            expected_maps[row.sample_id] = streaming.resize_native(materialized.map, row)
            expected_counts[row.sample_id] = sum(valid)
            expected_predictions.append({"sample_id": row.sample_id, "label": row.label,
                                         "predicted_label": int(prediction.predicted_classes[0]),
                                         "fake_score": prob})
        self.assertEqual(expected_counts, {"real": 0, "fake": 2})
        args = argparse.Namespace(output_dir=self.root / "output", resume=False, image_root=self.root)
        config = {"runtime": {"device": "cpu"},
                  "finer_cam": {"gamma": 0.6, "target_class": 1, "reference_class": 0, "target_layer": "features"}}
        contract = {"image_size": 2, "classification_gate": 0.5, "normalization_epsilon": 1e-8,
                    "final_threshold": 0.05, "fusion": "gated_streaming_pixelwise_max"}

        def interrupt(path, state, *, sample_id):
            save_state_atomic(path, state, sample_id=sample_id)
            raise InterruptedError("synthetic interruption after state write")

        with (
            patch.object(streaming, "ManifestClassificationDataset",
                         return_value=[(image, row.label, row.sample_id) for image, row in zip(samples, rows)]),
            patch.object(streaming, "build_transforms"),
            patch.object(streaming, "verify_scientific_cam_runtime", return_value={"synthetic": True}),
            patch.object(streaming, "load_shared_model", side_effect=lambda _path, _config, *, epoch, device: EpochModel(epoch)),
        ):
            with patch.object(streaming, "save_state_atomic", side_effect=interrupt):
                with self.assertRaisesRegex(InterruptedError, "synthetic interruption"):
                    streaming.run_stream(args, {}, config, rows, checkpoints, contract,
                                         expected_predictions, expected_counts,
                                         extractor_type=extractor_type, candidate_name=method)
            args.resume = True
            with self.assertRaisesRegex(RuntimeError, "resume contract changed"):
                streaming.initialize_output(args.output_dir, {**contract, "final_threshold": 0.1}, resume=True)
            streaming.run_stream(args, {}, config, rows, checkpoints, contract,
                                 expected_predictions, expected_counts,
                                 extractor_type=extractor_type, candidate_name=method)

        for row in rows:
            sid = row.sample_id
            actual = np.load(args.output_dir / f"{sid}.npy")
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, expected_maps[sid])
            np.testing.assert_array_equal(np.load(args.output_dir / f"{sid}__pre_sop.npy"), actual >= 0.05)
            meta = json.loads((args.output_dir / f"{sid}.json").read_text())
            self.assertEqual(meta["valid_epochs"], expected_counts[sid])
        parity = json.loads((args.output_dir / "classification_parity.json").read_text())
        self.assertTrue(parity["passed"])
        self.assertEqual(parity[f"{method}_image_metrics"], parity["baseline_image_metrics"])
        self.assertTrue((args.output_dir / "completed.json").is_file())
        self.assertTrue(streaming.initialize_output(args.output_dir, contract, resume=True))
