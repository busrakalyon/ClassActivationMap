import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_danet_disk import imd_name
from run_danet_edgecam import BASE_CONFIG, CONFIG, model_from_checkpoint
from edge_finer_research.config import load_toml
from edge_finer_research.models.danet_edgecam import ChannelAttention, DualAttention, PositionAttention
from edge_finer_research.models.training import build_model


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
