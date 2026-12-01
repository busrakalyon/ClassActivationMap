import argparse
import json
import shutil
import sys
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from edge_finer_research.cams.map_average import equal_weight_average
from edge_finer_research.cams.streaming_fusion import (
    initial_streaming_state, save_state_atomic, update_streaming_max,
)
from edge_finer_research.data.manifest import ManifestRow, sha256_file, write_manifest

try:
    import torch
except ModuleNotFoundError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
if torch is not None:
    from torch import nn

    from edge_finer_research.cams.contrastive_edgecam import ContrastiveEdgeCAM
    from edge_finer_research.cams.edgecam import PaperEdgeCAM, paper_edgecam_tensor

    with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
        import run_hybrid_fusion as experiment
        from hybrid_inputs import check_source_map, map_inputs, read_references
        from stream_edgecam_fusion import resize_native, state_path

    class BinaryModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Conv2d(2, 2, 1, bias=False)
            with torch.no_grad():
                self.features.weight.copy_(torch.eye(2).view(2, 2, 1, 1))

        def forward_logits(self, image):
            a, b = self.features(image).mean(dim=(2, 3)).unbind(1)
            return torch.stack((2 * a - b, a + 0.5 * b), dim=1)


class AverageMathTests(unittest.TestCase):
    def test_average_preserves_fp32_and_does_not_renormalize(self):
        a = np.array([[0.0, 1.0], [0.1, 0.5]], dtype=np.float32)
        b = np.array([[0.4, 0.0], [0.5, 0.0]], dtype=np.float32)
        want = np.array([[0.2, 0.5], [0.3, 0.25]], dtype=np.float32)
        got = equal_weight_average(a, b)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, want)

    def test_rejects_wrong_shape_dtype_range_and_nonfinite(self):
        valid = np.zeros((2, 2), dtype=np.float32)
        for invalid in (
            valid[:, :1], valid.astype(bool), valid.astype(np.float64),
            *(np.full((2, 2), x, dtype=np.float32) for x in (-0.01, 1.01, np.nan, np.inf)),
        ):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype), self.assertRaises(ValueError):
                equal_weight_average(valid, invalid)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class ContrastiveMathTests(unittest.TestCase):
    def setUp(self):
        self.model = BinaryModel().eval()
        self.inputs = torch.tensor([[[[4., 1.], [0., 1.]], [[0., 1.], [4., 0.]]]])

    def test_gamma_zero_exactly_equals_edgecam_including_resize(self):
        with PaperEdgeCAM(self.model, self.model.features, output_size=(5, 7)) as baseline:
            edge = baseline.extract(self.inputs, 1)
        with ContrastiveEdgeCAM(self.model, self.model.features, gamma=0, output_size=(5, 7)) as contrastive:
            result = contrastive.extract(self.inputs, 1)
        torch.testing.assert_close(result.maps, edge.maps, atol=0, rtol=0)
        torch.testing.assert_close(result.logits, edge.logits, atol=0, rtol=0)
        self.assertTrue(torch.equal(result.predicted_classes, edge.predicted_classes))

    def test_gamma_point_six_gradient_uses_fake_minus_real_before_spatial_projection(self):
        class CapturingCAM(ContrastiveEdgeCAM):
            def project(self, activation, gradient):
                self.gradient = gradient
                return super().project(activation, gradient)

        expected_gradient = torch.ones_like(self.inputs) * torch.tensor([-0.05, 0.275]).view(1, 2, 1, 1)
        with CapturingCAM(self.model, self.model.features, gamma=0.6) as cam:
            result = cam.extract(self.inputs, 1)
            torch.testing.assert_close(cam.gradient, expected_gradient, atol=1e-7, rtol=0)
            with self.assertRaises(ValueError):
                cam.extract(self.inputs, 0)
        expected = paper_edgecam_tensor(self.inputs, expected_gradient)
        torch.testing.assert_close(result.maps, expected)
        self.assertEqual(result.logits[0].tolist(), [1.75, 2.125])
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_nonfinite_contrastive_input_fails_closed(self):
        with ContrastiveEdgeCAM(self.model, self.model.features) as cam:
            with self.assertRaises(FloatingPointError):
                cam.project(self.inputs, torch.full_like(self.inputs, float("inf")))
            with self.assertRaises(FloatingPointError):
                cam.extract(torch.full_like(self.inputs, float("nan")), 1)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class HybridInputTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / "results" / "test_runtime" / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        self.edge, self.finer = self.root / "edge", self.root / "finer"
        self.rows = [
            ManifestRow(x, "fixture", "test", x, f"{x}.png", f"{x}_mask.png", label,
                        image_sha256=str(label) * 64, width=3, height=5)
            for x, label in (("real", 0), ("fake", 1))
        ]
        self.predictions = [
            {"sample_id": row.sample_id, "label": row.label, "predicted_label": row.label,
             "fake_score": 0.8 if row.label else 0.2} for row in self.rows
        ]
        self.counts = {"real": 1, "fake": 2}
        self.protocol = {"total_checkpoints": 2, "checkpoint_epochs": [1, 2], "split": "test"}
        self.mcg = {"mode": "accurate", "top_k": 50, "proposal_dir": "proposals",
                    "metadata_dir": "metadata", "sample_npz_and_metadata_sha256": "cache_hash"}
        self.sop = {"proposal_format": "mcg_hwk", "proposal_metadata_dir": "metadata"}
        self.finer_fields = {"normalization_epsilon": 1e-8}
        self.backend = {
            "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False, "cuda_autocast_enabled": False,
            "float32_matmul_precision": "highest", "deterministic_algorithms": True,
            "cudnn_deterministic": True, "cudnn_benchmark": False,
        }

    def write_refs(self):
        for root, provider, config_hash in (
            (self.edge, "paper_edgecam", "shared_sha"), (self.finer, "paper_finer_cam_gradcam_single_reference", "finer_sha"),
        ):
            root.mkdir()
            shared_metadata = {
                **self.protocol, "checkpoint_sha256": ["a" * 64, "b" * 64],
                "status": "completed", "cam_provider": provider, "config_sha256": config_hash,
                "final_threshold": 0.05, "computation_profile": {"actual_backend": self.backend},
            }
            if root == self.finer:
                shared_metadata.update(self.finer_fields, shared_config_sha256="shared_sha", mcg_cache=self.mcg)
                experiment.write_json_atomic(root / "classification_parity.json", {"passed": True})
            else:
                shared_metadata["epsilon"] = 1e-8
            experiment.write_json_atomic(root / "run_metadata.json", shared_metadata)
            experiment.write_json_atomic(root / "completed.json", {
                "status": "completed", "samples": 2, "total_epochs": 2, "state_retained": True,
            })
            experiment.write_csv_atomic(root / "image_predictions.csv", self.predictions)
            experiment.write_json_atomic(root.with_name(root.name + "_sop") / "completed.json", {
                **self.sop, "status": "completed", "samples": 2, "split": "test",
            })
            experiment.write_json_atomic(root.with_name(root.name + "_sop_evaluation") / "metrics.json", {
                "image_auc": 1.0, "image_f1": 1.0, "pixel_f1": 0.5, "iou": 0.4, "c_f1": 0.5,
                "samples": 1, "metric_protocol": {"pixel_scope": "fake"},
            })
            for row, pred in zip(self.rows, self.predictions, strict=True):
                sid = row.sample_id
                experiment.write_json_atomic(root / f"{sid}.json", {
                    "valid_epochs": self.counts[sid], "total_epochs": 2, "method": "max", "dtype": "float32",
                })
                cam = np.array([[0.0, 0.125], [0.25, 1.0]], dtype=np.float32)
                if root == self.finer:
                    cam = cam.T.copy()
                if sid == "real":
                    cam = 1.0 - cam
                state = initial_streaming_state((2, 2))
                for index in range(2):
                    state = update_streaming_max(
                        state, cam, valid=index < self.counts[sid], logits=[0.0, 1.0],
                        predicted_class=pred["predicted_label"], fake_score=pred["fake_score"],
                    )
                save_state_atomic(state_path(root / ".streaming_state", sid), state, sample_id=sid)
                np.save(root / f"{sid}.npy", resize_native(state.map, row))

    def read_reference(self):
        return read_references(self.edge, self.finer, self.rows, self.protocol, "shared_sha",
                               self.finer_fields, "finer_sha", self.mcg, self.sop)

    def test_same_size_swapped_map_and_state_id_are_rejected(self):
        self.write_refs()
        path = self.edge / "real.npy"
        path.write_bytes((self.edge / "fake.npy").read_bytes())
        row, prediction = self.rows[0], self.predictions[0]
        with self.assertRaisesRegex(ValueError, "ID-bound streaming state"):
            check_source_map(self.edge, row, prediction, total=2, valid_epochs=1, image_size=2)
        state_root = self.finer / ".streaming_state"
        state_path(state_root, "real").write_bytes(state_path(state_root, "fake").read_bytes())
        with self.assertRaisesRegex(RuntimeError, "state sample ID mismatch"):
            check_source_map(self.finer, row, prediction, total=2, valid_epochs=1, image_size=2)

    def test_changed_image_hash_rejected_without_opening_ground_truth(self):
        images = self.root / "images"
        images.mkdir()
        rows = []
        for row in self.rows:
            path = images / row.image_relpath
            Image.new("RGB", (row.width, row.height), color=(row.label, 0, 0)).save(path)
            rows.append(replace(row, image_sha256=sha256_file(path)))
        manifest = self.root / "manifest.csv"
        write_manifest(rows, manifest)
        roots = (manifest, images, self.root / "absent_ground_truth")
        options = {"split": "test", "expected_samples": 2, "inspect_masks": False}
        self.assertEqual(experiment.checked_rows(*roots, **options), rows)
        Image.new("RGB", (3, 5), color="red").save(images / "real.png")
        with self.assertRaisesRegex(ValueError, "Image SHA-256 mismatch"):
            experiment.checked_rows(*roots, **options)

    def test_checkpoint_epoch_and_mcg_contract_mismatches(self):
        self.write_refs()
        self.read_reference()
        for name, path, delta, message in (
            ("checkpoint", self.finer / "run_metadata.json", {"checkpoint_sha256": ["a" * 64, "c" * 64]}, "checkpoint_sha256"),
            ("epoch", self.finer / "real.json", {"valid_epochs": 2}, "valid_epochs"),
            ("mcg", self.finer / "run_metadata.json", {"mcg_cache": {**self.mcg, "sample_npz_and_metadata_sha256": "different"}}, "MCG cache"),
        ):
            with self.subTest(name=name):
                previous = experiment.read_json(path)
                experiment.write_json_atomic(path, {**previous, **delta})
                with self.assertRaisesRegex(ValueError, message):
                    self.read_reference()
                experiment.write_json_atomic(path, previous)

    def test_map_average_uses_verified_sources_and_resumes_without_checkpoints(self):
        self.write_refs()
        contract, predictions, counts, _ = self.read_reference()
        sources = map_inputs(self.edge, self.finer, self.rows, predictions, counts, self.root,
                             total=2, image_size=2)
        args = argparse.Namespace(output_dir=self.root / "average", edgecam_dir=self.edge,
                                  finer_cam_dir=self.finer, resume=False)
        path = self.edge / "real.npy"
        original_bytes = path.read_bytes()
        path.write_bytes((self.edge / "fake.npy").read_bytes())
        with self.assertRaisesRegex(ValueError, "Parent CAM file changed"):
            experiment.run_average(args, self.rows, contract, predictions, counts, sources)
        path.write_bytes(original_bytes)
        args.resume = True
        experiment.run_average(args, self.rows, contract, predictions, counts, sources)
        for row in self.rows:
            sid = row.sample_id
            expected = (np.load(self.edge / f"{sid}.npy") + np.load(self.finer / f"{sid}.npy")) * 0.5
            np.testing.assert_array_equal(np.load(args.output_dir / f"{sid}.npy"), expected)
            meta = experiment.read_json(args.output_dir / f"{sid}.json")
            self.assertEqual(meta["image_sha256"], row.image_sha256)
            self.assertEqual(meta["map_sha256"]["edgecam"], sha256_file(self.edge / f"{sid}.npy"))
        self.assertEqual(experiment.read_predictions(args.output_dir / "image_predictions.csv", self.rows),
                         predictions)
        self.assertEqual(path.read_bytes(), original_bytes)
