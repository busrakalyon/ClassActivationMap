import os
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from torch import nn

    from edge_finer_research.cams.finer_cam import PaperFinerCAM, comparison_logits, grad_cam_map

    class ToyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Conv2d(2, 2, 1, bias=False)
            with torch.no_grad():
                self.features.weight.copy_(torch.eye(2).view(2, 2, 1, 1))

        def forward_logits(self, image):
            a, b = self.features(image).mean(dim=(2, 3)).unbind(1)
            return torch.stack((2 * a - b, a + 0.5 * b), dim=1)

        def forward(self, image):
            return self.forward_logits(image)

    def toy_input(device="cpu"):
        return torch.tensor([[[[4.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [4.0, 0.0]]]], device=device)


@unittest.skipUnless(torch is not None, "PyTorch is not installed locally")
class FinerCAMTests(unittest.TestCase):
    def test_gamma_zero_matches_standard_grad_cam(self):
        model, images = ToyClassifier(), toy_input()
        activations = model.features(images)
        first, second = activations.mean(dim=(2, 3)).unbind(1)
        gradient, = torch.autograd.grad((first + 0.5 * second).sum(), activations)
        grad_cam = (activations * gradient.mean(dim=(2, 3), keepdim=True)).sum(1).relu()
        with PaperFinerCAM(model, model.features, gamma=0, normalize=False) as extractor:
            result = extractor.extract(images, 1)
        torch.testing.assert_close(result.maps, grad_cam, atol=0, rtol=0)

    def test_fake_and_real_order_and_one_reference(self):
        logits = torch.tensor([[2.0, 4.0]])
        torch.testing.assert_close(comparison_logits(logits, target=1, reference=0, gamma=.6),
                                   torch.tensor([2.8]))
        with self.assertRaises(ValueError):
            comparison_logits(logits, target=1, reference=1, gamma=.6)
        with self.assertRaises(ValueError):
            comparison_logits(torch.ones(1, 3), target=1, reference=0, gamma=.6)
        model = ToyClassifier()
        with PaperFinerCAM(model, model.features) as extractor, self.assertRaises(ValueError):
            extractor.extract(toy_input(), 0)

    def test_contrastive_weights_precede_the_single_relu_and_normalization(self):
        model, images = ToyClassifier(), toy_input()
        # d(y_fake - 0.6*y_real) / dA has channels -0.2/4 and +1.1/4.
        expected = (-0.05 * images[:, 0] + 0.275 * images[:, 1]).relu()
        fake = (0.25 * images[:, 0] + 0.125 * images[:, 1]).relu()
        real = (0.5 * images[:, 0] - 0.25 * images[:, 1]).relu()
        normalized = expected / expected.max()
        separated = (fake / fake.max() - 0.6 * real / real.max()).relu()
        self.assertFalse(torch.allclose(normalized, separated))
        with PaperFinerCAM(model, model.features) as extractor:
            result = extractor.extract(images, 1)
            torch.testing.assert_close(result.maps, normalized)
            torch.testing.assert_close(result.logits, model.forward_logits(images).detach(), atol=0, rtol=0)
            self.assertIsNone(extractor._activation)
        with PaperFinerCAM(model, model.features, normalize=False) as extractor:
            for _ in range(3):
                torch.testing.assert_close(extractor.extract(images, 1).maps, expected)
                self.assertIsNone(extractor._activation)
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(len(model.features._forward_hooks), 0)

    def test_constant_zero_and_negative_gradients(self):
        activation = torch.ones(1, 2, 2, 3)
        for gradient in (torch.zeros_like(activation), -activation, activation):
            with self.subTest(gradient=gradient[0, 0, 0, 0].item()):
                self.assertEqual(torch.count_nonzero(grad_cam_map(activation, gradient)), 0)
        self.assertTrue(torch.all(grad_cam_map(activation, activation, normalize=False) == 2))

    def test_nonfinite_inputs_and_overflows_fail_closed(self):
        finite = torch.ones(1, 1, 2, 2)
        for value in (float("nan"), float("inf"), float("-inf")):
            invalid = torch.full_like(finite, value)
            for activation, gradient in ((finite, invalid), (invalid, finite)):
                with self.assertRaises(FloatingPointError):
                    grad_cam_map(activation, gradient)
            with self.assertRaises(FloatingPointError):
                comparison_logits(torch.tensor([[1.0, value]]), target=1, reference=0, gamma=.6)
        with self.assertRaises(FloatingPointError):
            grad_cam_map(finite * 1e30, finite * 1e30)

    def test_cpu_amp_is_disabled_in_extractor_and_resize_preserves_fp32(self):
        model = ToyClassifier()
        with PaperFinerCAM(model, model.features, output_size=(3, 5)) as extractor:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                result = extractor.extract(toy_input(), 1)
        self.assertEqual(result.maps.shape, (1, 3, 5))
        self.assertEqual(result.maps.dtype, torch.float32)
        self.assertFalse(result.maps.requires_grad)

    def test_cuda_matches_cpu_toy_model(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        cpu, gpu = ToyClassifier(), ToyClassifier().cuda()
        with PaperFinerCAM(cpu, cpu.features) as left, PaperFinerCAM(gpu, gpu.features) as right:
            reference = left.extract(toy_input(), 1)
            result = right.extract(toy_input("cuda"), 1)
        torch.testing.assert_close(result.maps.cpu(), reference.maps, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result.logits.cpu(), reference.logits, atol=1e-6, rtol=1e-6)

    @unittest.skipUnless(os.getenv("FINER_CAM_UPSTREAM_PARITY") == "1", "Optional upstream checkout")
    def test_official_gradcam_backend_single_reference_parity(self):
        from pytorch_grad_cam import FinerCAM, GradCAM
        from pytorch_grad_cam.utils.model_targets import FinerWeightedTarget

        model, images = ToyClassifier(), toy_input()
        with PaperFinerCAM(model, model.features) as extractor:
            result = extractor.extract(images, 1).maps.numpy()
        author = FinerCAM(model, [model.features], base_method=GradCAM)
        try:
            expected, *_ = author(images, targets=[FinerWeightedTarget(1, [0], alpha=0.6)])
        finally:
            author.base_cam.activations_and_grads.release()
        # Upstream adds eps in weighted reference/normalization and normalizes once more.
        np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-6)
