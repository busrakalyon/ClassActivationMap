from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from edge_finer_research.cams.attention.gradient import GradientAttentionContrastiveCAM, attention_weights
from edge_finer_research.cams.contrastive_edgecam import ContrastiveEdgeCAM
from edge_finer_research.cams.streaming_fusion import save_state_atomic
from edge_finer_research.data.manifest import ManifestRow, sha256_file, write_manifest
from edge_finer_research.proposals.mcg import MCGProposalCache, write_mcg_cache_atomic
from edge_finer_research.proposals.sobel_guided import select_sobel_proposal, sobel_support
from edge_finer_research.proposals.sop import select_object_proposal
from edge_finer_research.reporting.benchmark_matrix import build_matrix
from edge_finer_research.reporting.experiment_summary import build_summary
from edge_finer_research.reporting.provenance import atomic_json
import test_finer_cam_streaming as fixtures
import test_hybrid_fusion as hybrid_tests

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import attention_selection
    import run_attention_benchmark as runner
    import stream_finer_cam_fusion as stream
    from attention_inputs import Inputs, validate_rows
    from evaluate import main as evaluate
    from finer_cam_inputs import verify_cache


class SobelTests(unittest.TestCase):
    def setUp(self):
        self.cam = np.ones((10, 18), dtype=np.float32)
        self.proposals = np.zeros((2, 10, 18), dtype=bool)
        self.proposals[0, 3:7, 2:6] = True
        self.proposals[1, 3:7, 11:15] = True

    def test_lambda_zero_exact_masks_indices_scores_and_tie(self):
        base = select_object_proposal(self.cam, self.proposals, expected_count=2)
        other = select_sobel_proposal(self.cam, self.proposals, np.zeros_like(self.cam), weight=0, expected_count=2)
        self.assertEqual((base.proposal_index, other.proposal_index), (0, 0))
        np.testing.assert_array_equal(base.scores, other.scores)
        np.testing.assert_array_equal(base.mask, other.mask)
        zero = select_sobel_proposal(self.cam * 0, self.proposals, self.cam, weight=.25, expected_count=2)
        self.assertEqual(zero.proposal_index, 0)

    def test_constant_rgb_and_native_shape(self):
        rgb = np.full((10, 18, 3), [35, 71, 66], dtype=np.uint8)
        values, status = sobel_support(rgb)
        self.assertEqual(status, "constant")
        self.assertEqual(values.dtype, np.float32)
        self.assertFalse(values.any())
        with self.assertRaisesRegex(ValueError, "Native"):
            select_sobel_proposal(self.cam, self.proposals, values[:, :3], weight=.25, expected_count=2)
        with self.assertRaises(ValueError):
            sobel_support(rgb[..., 0])

    def test_sobel_changes_winner(self):
        rgb = np.zeros((10, 18, 3), dtype=np.uint8)
        rgb[:, 11:, :] = 255
        support, status = sobel_support(rgb)
        self.assertEqual(status, "valid")
        self.assertEqual(float(support.max()), 1)
        chosen = select_sobel_proposal(self.cam, self.proposals, support, weight=.25, expected_count=2)
        self.assertEqual(chosen.proposal_index, 1)


class GDAMathTests(unittest.TestCase):
    def setUp(self):
        self.model = hybrid_tests.BinaryModel().eval()

    def cam(self, bc=.25, bs=.25, **kwargs):
        return GradientAttentionContrastiveCAM(self.model, self.model.features, beta_channel=bc, beta_spatial=bs, **kwargs)

    def test_beta_zero_exact_contrastive_and_single_forward_gradient(self):
        x = torch.rand(1, 2, 4, 4)
        with ContrastiveEdgeCAM(self.model, self.model.features) as base:
            a = base.extract(x, 1)
        with self.cam(0, 0) as cam:
            b = cam.extract(x, 1)
        self.assertTrue(torch.equal(a.maps, b.maps))
        with (patch.object(self.model, "forward_logits", wraps=self.model.forward_logits) as forward,
              patch("torch.autograd.grad", wraps=torch.autograd.grad) as grad, self.cam() as cam):
            c = cam.extract(x, 1)
        self.assertEqual((forward.call_count, grad.call_count), (1, 1))
        self.assertTrue(torch.equal(b.logits, c.logits))

    def test_hand_computed_signed_projection_and_ablation(self):
        activation = torch.tensor([[[[1., -1.]], [[2., 1.]]]])
        gradient = torch.tensor([[[[.5, .5]], [[2., 0.]]]])
        with self.cam(normalize=False) as cam:
            self.assertTrue(torch.equal(cam.project(activation, gradient), torch.tensor([[[1.1328125, 0.]]])))
        a, m = attention_weights(gradient, beta_channel=0, beta_spatial=.25, epsilon=1e-8)
        torch.testing.assert_close(a, torch.ones_like(a), rtol=0, atol=0)
        torch.testing.assert_close(m, torch.tensor([[[1.25, 1.05]]]))

    def test_batch_independent_constant_zero_and_nonfinite(self):
        a, g = torch.rand(2, 3, 4, 5), torch.rand(2, 3, 4, 5)
        g[1] *= .001
        with self.cam() as cam:
            maps = cam.project(a, g)
            for idx in range(2):
                self.assertTrue(torch.equal(maps[idx], cam.project(a[idx:idx+1], g[idx:idx+1])[0]))
            self.assertFalse(cam.project(a, torch.zeros_like(g)).any())
            self.assertFalse(cam.project(torch.ones_like(a), torch.ones_like(g)).any())
            for bad in (float("nan"), float("inf")):
                a[0, 0, 0, 0] = bad
                with self.assertRaises(FloatingPointError):
                    cam.project(a, g)


class PilotTests(fixtures.ScratchTest):
    def fixture(self):
        images, gt, proposals, metadata = [self.root / name for name in ("images", "gt", "proposals", "metadata")]
        for path in (images, gt, proposals, metadata):
            path.mkdir()
        rows, tensors, predictions, counts = [], [], [], {}
        for sid, label, val in (("real", 0, 4.0), ("fake", 1, 0.1)):
            image_path = images / (sid + ".png")
            rgb = np.zeros((8, 8, 3), dtype=np.uint8)
            rgb[:, 3:] = 255
            Image.fromarray(rgb).save(image_path)
            mask = np.zeros((8, 8), dtype=bool)
            mask[2:6, 2:6] = True
            mask_path = gt / (sid + ".png")
            if label:
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            row = ManifestRow(sid, "fixture", "val", sid, image_path.name, mask_path.name if label else "", label,
                              image_sha256=sha256_file(image_path), mask_sha256=sha256_file(mask_path) if label else "",
                              width=8, height=8)
            rows.append(row)
            x = torch.tensor([[[val, val], [val, val]], [[1., 0.], [2., 0.]]])
            tensors.append((x, label, sid))
            count = 0
            for epoch in range(1, 4):
                model = fixtures.EpochModel(epoch).eval()
                logits = model.forward_logits(x[None])
                probability = float(logits.softmax(1)[0, 1].detach())
                count += int(probability >= .5)
            counts[sid] = count
            predictions.append({"sample_id": sid, "label": label, "predicted_label": int(logits.argmax(1)),
                                "fake_score": probability})
            masks = np.repeat(mask[..., None], 50, axis=2).astype(np.uint8)
            write_mcg_cache_atomic(proposals / f"{sid}.npz", MCGProposalCache(masks, np.ones(50), np.arange(1, 51)))
            atomic_json(metadata / f"{sid}.json", {"generator": "official_mcg_reconstructed", "sample_id": sid,
                "image_sha256": row.image_sha256, "image_height": 8, "image_width": 8,
                "saved_top_k": 50, "mcg_mode": "accurate", "proposal_count_total": 50})
        manifest = self.root / "manifest.csv"
        write_manifest(rows, manifest)
        with patch("finer_cam_inputs.mcg_git_commit", return_value=None):
            mcg = verify_cache(rows, images, proposals, metadata, self.root)
        config, shared, finer = runner.validate_config()
        finer["runtime"]["device"] = "cpu"
        backend = {"actual_backend": {}}
        checkpoints = [self.root / f"epoch_{epoch:03d}.pt" for epoch in (1, 2, 3)]
        for path in checkpoints:
            path.write_bytes(path.name.encode())
        contract = {"checkpoint_epochs": [1, 2, 3], "checkpoint_sha256": [sha256_file(path) for path in checkpoints],
                    "total_checkpoints": 3, "samples": 2, "image_size": 2, "classification_gate": .5,
                    "normalization_epsilon": 1e-8, "final_threshold": .05, "positive_class": 1, "batch_size": 1,
                    "dtype": "float32", "normalize": True, "final_relu": True, "model": {}, "preprocessing": {},
                    "computation_profile": backend, "epoch_selection_policy": "gate", "normalization_order": "standard",
                    "fusion": "gated_streaming_pixelwise_max"}
        baseline = self.root / "baseline"
        stream.run_stream(argparse.Namespace(output_dir=baseline, resume=False, image_root=images), shared, finer,
                          rows, checkpoints, contract, predictions, counts, extractor_type=ContrastiveEdgeCAM)
        inputs = Inputs(manifest, images, gt, "val", "fake", rows, validate_rows(rows, images, gt, "fake", set()),
                        mcg, baseline, contract, predictions, counts,
                        {row.sample_id: sha256_file(baseline / f"{row.sample_id}.npy") for row in rows}, None)
        return inputs, (config, shared, finer), checkpoints

    def test_entrypoint_pilot_replay_matches_interrupted_resume(self):
        def tensors(rows, _root, _transforms):
            return [(torch.tensor([[[v, v], [v, v]], [[1., 0.], [2., 0.]]]), row.label, row.sample_id)
                    for row in rows for v in [4.0 if row.label == 0 else .1]]

        with (patch.object(stream, "ManifestClassificationDataset", side_effect=tensors),
              patch.object(stream, "verify_scientific_cam_runtime", return_value={"synthetic": True}),
              patch.object(stream, "load_shared_model", side_effect=lambda _p, _c, *, epoch, device: fixtures.EpochModel(epoch))):
            inputs, cfg, checkpoints = self.fixture()
            before = {name: sha256_file(inputs.baseline / name) for name in ("fake.npy", "run_metadata.json")}

            def invoke(pilot, *extras):
                with (patch.object(runner, "validate_config", return_value=cfg),
                      patch.object(runner, "pilot_ids", return_value={"real", "fake"}),
                      patch.object(runner, "preflight", return_value=inputs),
                      patch.object(runner, "prepare_gda", return_value=checkpoints),
                      patch.object(runner, "apply_profile", return_value={"actual_backend": {}}),
                      patch.object(sys, "argv", ["run_attention_benchmark.py", "--dataset", "casia_v2_val",
                                                "--results-root", str(self.root),
                                                *(["--pilot", pilot] if pilot else ["--defer-report"]), *extras])):
                    return runner.main()

            def stop(path, state, *, sample_id):
                save_state_atomic(path, state, sample_id=sample_id)
                raise InterruptedError("after persisted epoch state")

            self.assertEqual(invoke("replay"), 0)
            with patch.object(stream, "save_state_atomic", side_effect=stop):
                self.assertEqual(invoke("resume"), 1)
            self.assertEqual(invoke("resume", "--resume"), 0)
            directory = self.root / "00_metadata/attention_pilots/casia_v2_val"
            for method in runner.PRIMARY:
                a, b = (directory / kind / method for kind in ("replay", "resume"))
                for row in inputs.rows:
                    name = f"{row.sample_id}__post_sop.npy"
                    np.testing.assert_array_equal(np.load(runner.stage_directory(a, "") / name),
                                                  np.load(runner.stage_directory(b, "") / name))
                    if method == "gda_cecam":
                        np.testing.assert_array_equal(np.load(a / f"{row.sample_id}.npy"), np.load(b / f"{row.sample_id}.npy"))
                self.assertTrue(json.loads((b / "classification_parity.json").read_text())["passed"])
                self.assertTrue((b / "benchmark_completed.json").is_file())
            self.assertEqual(before, {name: sha256_file(inputs.baseline / name) for name in before})
            self.assertFalse(build_summary(ROOT, self.root)["runs"], "Pilots must not enter the main report")
            self.assertEqual(invoke(None), 0)
            reports = build_summary(ROOT, self.root)["runs"]
            self.assertEqual({item["identity"]["status"] for item in reports}, {"completed"})
            self.assertEqual({item["identity"]["method"] for item in reports}, {"SG-CECAM", "GDA-CECAM"})

    def test_sop_recovers_atomic_mask_written_before_receipt_and_rejects_tampering(self):
        with (patch.object(stream, "ManifestClassificationDataset", side_effect=lambda rows, *_: [
                    (torch.full((2, 2, 2), float(4 if row.label == 0 else 0)), row.label, row.sample_id) for row in rows]),
              patch.object(stream, "run_stream", side_effect=lambda args, *a, **k: self.mock_baseline(args))):
            inputs, _, _ = self.fixture()
        out = self.root / "sop"
        with patch.object(attention_selection, "atomic_json", side_effect=InterruptedError("power loss")):
            with self.assertRaisesRegex(InterruptedError, "power loss"):
                attention_selection.select_samples(inputs, inputs.baseline, out, weight=.25, resume=False, run_sha256="run")
        self.assertTrue((out / "real__post_sop.npy").is_file())
        self.assertFalse((out / "completed.json").exists())
        result = attention_selection.select_samples(inputs, inputs.baseline, out, weight=.25, resume=True, run_sha256="run")
        self.assertEqual((result["matched_samples"], result["native_cam_changed_count"]), (2, 0))
        with (out / "real__post_sop.npy").open("wb") as handle:
            np.save(handle, np.zeros((8, 8), dtype=bool))
        with self.assertRaisesRegex(RuntimeError, "real"):
            attention_selection.select_samples(inputs, inputs.baseline, out, weight=.25, resume=True, run_sha256="run")

    def mock_baseline(self, args):
        args.output_dir.mkdir()
        for name in ("real", "fake"):
            np.save(args.output_dir / f"{name}.npy", np.zeros((8, 8), dtype=np.float32))

    def test_matrix_has_seven_editions_six_cells_and_no_invented_measurements(self):
        matrix = build_matrix(self.root, [], "fixture")
        self.assertEqual(len(matrix["datasets"]), 7)
        for dataset in matrix["datasets"]:
            self.assertEqual(len(dataset["methods"]), 6)
            self.assertTrue(all(cell["metrics"]["pixel_f1"] is None for cell in dataset["methods"]))
        self.assertEqual(next(d for d in matrix["datasets"] if d["dataset"] == "casia_v1_benchmark")
                         ["literature"]["metrics"]["pixel_f1"], .338)

    def test_strict_evaluation_single_class_empty_gt_is_null(self):
        manifest = self.root / "manifest.csv"
        predictions = self.root / "predictions.csv"
        write_manifest([ManifestRow("a", "fixture", "test", "a", "a.jpg", "", 1, width=2, height=2)], manifest)
        predictions.write_text("sample_id,label,predicted_label,fake_score\na,1,1,0.9\n", encoding="utf-8")
        output = self.root / "evaluation"
        with patch.object(sys, "argv", ["evaluate.py", "--manifest", str(manifest), "--mask-root", str(self.root),
                          "--prediction-dir", str(self.root), "--image-predictions", str(predictions),
                          "--pixel-scope", "valid_fake", "--strict-benchmark", "--output-dir", str(output)]):
            evaluate()
        result = json.loads((output / "metrics.json").read_text())
        self.assertEqual(result["samples"], 0)
        self.assertEqual(result["image_samples"], 1)
        self.assertEqual(result["sensitivity_diagnostic"], 1)
        for key in ("image_auc", "image_f1", "c_f1", "specificity_diagnostic", "pixel_f1", "iou"):
            self.assertIsNone(result[key])
