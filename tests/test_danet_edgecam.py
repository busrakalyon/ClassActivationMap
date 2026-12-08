import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_danet_disk import imd_name
from run_danet_edgecam import (
    BASE_CONFIG, CASIA_V1, CASIA_V2, CONFIG, COLUMBIA, COVERAGE, columbia_adapters, compare, coverage_adapters,
    model_from_checkpoint,
)
from edge_finer_research.config import load_toml
from edge_finer_research.data.manifest import sha256_file
from edge_finer_research.models.checkpoints import save_checkpoint_atomic
from edge_finer_research.models.danet_edgecam import ChannelAttention, DualAttention, PositionAttention
from edge_finer_research.models.training import build_model
from edge_finer_research.reporting.provenance import atomic_json, fingerprint


class DANetTests(unittest.TestCase):
    def test_pam_chunking_matches_full_outputs_and_backprop(self):
        torch.manual_seed(42)
        full = PositionAttention(3, 12).double()
        full.scale.data.fill_(0.4)
        chunked = PositionAttention(3, 5).double()
        chunked.load_state_dict(full.state_dict())
        x = torch.randn(2, 3, 3, 4, dtype=torch.double, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        a, b = full(x), chunked(y)
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
        a.square().sum().backward()
        b.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad, rtol=1e-10, atol=1e-12)
        for one, two in zip(full.parameters(), chunked.parameters(), strict=True):
            torch.testing.assert_close(one.grad, two.grad, rtol=1e-10, atol=1e-12)

    def test_channel_attention_uses_channel_not_position_softmax(self):
        module = ChannelAttention()
        module.scale.data.fill_(0.7)
        x = torch.tensor([[[[0.1, 0.2]], [[-0.1, 0.3]], [[0.4, 0.2]]]], requires_grad=True)
        a = x[0, :, 0]
        weights = torch.stack([torch.stack([torch.dot(q, k) for k in a]).softmax(0) for q in a])
        torch.testing.assert_close(module(x)[0, :, 0], a + 0.7 * weights @ a)
        module(x).sum().backward()
        self.assertGreater(float(module.scale.grad.abs()), 0)

    def test_identity_initialization_and_frozen_backbone(self):
        shared = load_toml(BASE_CONFIG)
        options = load_toml(CONFIG)["adapter"]
        torch.manual_seed(3)
        model = model_from_checkpoint(shared, options)
        torch.manual_seed(3)
        original = build_model(shared, pretrained=False).eval()
        images = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(model.forward_logits(images), original.forward_logits(images), atol=0, rtol=0)
        model.train()
        self.assertFalse(model.base.training)
        self.assertTrue(model.attention.training)
        self.assertEqual({id(p) for p in model.parameters() if p.requires_grad}, {id(p) for p in model.attention.parameters()})
        model.forward_train(images, torch.tensor([0, 1])).square().sum().backward()
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        for module in (model.attention.pam, model.attention.cam):
            self.assertGreater(float(module.scale.grad.abs()), 0.0)

    def test_attention_branches_receive_the_same_input(self):
        module = DualAttention(2, 2)
        x = torch.randn(2, 2, 2, 2)
        seen = []
        for branch in (module.pam, module.cam):
            branch.register_forward_pre_hook(lambda _layer, args: seen.append(args[0]))
        torch.testing.assert_close(module(x), x, atol=0, rtol=0)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(item is x for item in seen))

    def test_disk_inventory_imd_match_does_not_match_coverage(self):
        for name in ("/own/results/IMD2020", "imd-2020.zip", "imd2020_real_life"):
            self.assertTrue(imd_name(name))
        for name in ("coverage_hifi_test", "01_balanced_training", ".git"):
            self.assertFalse(imd_name(name))

    def test_columbia_reuse_binds_exact_coverage_adapters_and_balanced_cnn(self):
        options = load_toml(CONFIG)["adapter"]
        base_hash = "a" * 64
        relevant = {"base_checkpoint_sha256": base_hash, "config_sha256": sha256_file(CONFIG),
                    "shared_config_sha256": sha256_file(BASE_CONFIG)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "adapter_training"
            training = {**relevant, "settings": options, "pixel_masks_read_for_training": False}
            atomic_json(root / "contract.json", training)
            model = DualAttention(320, options["pam_query_chunk_size"])
            paths, hashes = [], []
            for epoch in range(1, 6):
                path = root / "checkpoints" / f"epoch_{epoch:03d}.pt"
                paths.append(path)
                hashes.append(save_checkpoint_atomic({
                    "epoch": epoch, "contract_sha256": fingerprint(training), "model_state": model.state_dict(),
                }, path))
            source = root.parent / COVERAGE
            atomic_json(source / "completed.json", {"status": "completed", "total_epochs": 5})
            atomic_json(source / "run_metadata.json", {
                **relevant, "status": "completed", "cam_provider": "danet_edgecam", "adapter_checkpoint_sha256": hashes,
            })
            files, evidence = coverage_adapters(root, options, base_hash)
            self.assertEqual(files, paths)
            self.assertEqual(evidence["checkpoint_sha256"], hashes)
            self.assertFalse(evidence["trained_in_this_run"])
            with self.assertRaisesRegex(ValueError, "base_checkpoint_sha256"):
                coverage_adapters(root, options, "b" * 64)
            paths[-1].with_suffix(".pt.sha256").write_text("bad checksum", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "epoch_005.pt"):
                coverage_adapters(root, options, base_hash)

    def test_columbia_cannot_fall_back_to_training(self):
        for dataset in (COLUMBIA, CASIA_V1, CASIA_V2):
            with self.subTest(dataset=dataset), self.assertRaisesRegex(ValueError, "inference-only"):
                compare(SimpleNamespace(dataset=dataset), None, None, None, None)

    def test_casia_reuse_must_match_completed_columbia(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cam = root / COLUMBIA
            base_hash, digests = "a" * 64, ["b" * 64] * 5
            source = {"checkpoint_sha256": digests, "trained_in_this_run": False}
            metadata = {"status": "completed", "split": "test", "cam_provider": "danet_edgecam",
                        "base_checkpoint_sha256": base_hash, "config_sha256": sha256_file(CONFIG),
                        "shared_config_sha256": sha256_file(BASE_CONFIG), "adapter_checkpoint_sha256": digests}
            atomic_json(cam / "completed.json", {"status": "completed", "samples": 363, "total_epochs": 5})
            atomic_json(cam / "run_metadata.json", metadata)
            with patch("run_danet_edgecam.coverage_adapters", return_value=([root / "weights.pt"], source)):
                _, provenance = columbia_adapters(root, root, {}, base_hash)
                self.assertEqual(provenance["columbia_run_metadata_sha256"], sha256_file(cam / "run_metadata.json"))
                atomic_json(cam / "run_metadata.json", {**metadata, "adapter_checkpoint_sha256": ["c" * 64] * 5})
                with self.assertRaisesRegex(ValueError, "adapter_checkpoint_sha256"):
                    columbia_adapters(root, root, {}, base_hash)

    def test_columbia_reports_180_pairs_without_training_or_sop_replay(self):
        rows = [SimpleNamespace(sample_id=str(index), label=int(index < 180)) for index in range(363)]
        pixels = {row.sample_id: {"pixel_f1": 0.25} for row in rows if row.label}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.pt"
            base.write_bytes(b"synthetic base")
            manifest = root / "manifest.csv"
            manifest.write_text("fixture", encoding="utf-8")
            adapter = root / "adapter.pt"
            adapter.write_bytes(b"synthetic adapter")
            parents = {"paper_edgecam": root / "edge", "gda_cecam": root / "gda"}
            inputs = (manifest, root, root, "test", "fake", rows, {}, root, root, {}, "gt",
                      base, sha256_file(base), parents)
            args = SimpleNamespace(dataset=COLUMBIA, output_root=root / "columbia")
            reused = ([adapter], {"checkpoint_sha256": [sha256_file(adapter)]})
            evaluations = [({"pixel_f1": 0.25, "iou": 0.2}, pixels)] * 2 + [
                ({"pixel_f1": 0.5, "iou": 0.3}, {sid: {"pixel_f1": 0.5} for sid in pixels}),
            ]
            with patch.multiple("run_danet_edgecam",
                                train_adapters=unittest.mock.Mock(), timed_sop_replay=unittest.mock.Mock(),
                                apply_scientific_cam_profile=unittest.mock.Mock(return_value={}),
                                stream_maps=unittest.mock.Mock(return_value=1.0), run_python=unittest.mock.Mock(),
                                stage_output=unittest.mock.Mock(),
                                verify_evaluation=unittest.mock.Mock(side_effect=evaluations)):
                import run_danet_edgecam
                compare(args, load_toml(BASE_CONFIG), load_toml(CONFIG)["adapter"], inputs, None, reused)
                run_danet_edgecam.train_adapters.assert_not_called()
                run_danet_edgecam.timed_sop_replay.assert_not_called()
            report = (args.output_root / "comparison.md").read_text(encoding="utf-8")
            self.assertIn("363 görüntü", report)
            self.assertIn("180 manipüle", report)
            self.assertEqual(report.count("+0.250000"), 2)
            self.assertEqual(len((args.output_root / "paired_pixel_f1.csv").read_text().splitlines()), 181)
