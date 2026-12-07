"""Target T4 gate: fused BiMamba parity, gradients, and all image resolutions."""
import copy
import unittest

import torch

from models.vim import BiMambaV2, Block, RMSNorm
from utils import build_model, load_model_spec, load_pretrained_weights


@unittest.skipUnless(torch.cuda.is_available(), "Requires a CUDA runtime")
class VimCUDATest(unittest.TestCase):
    def test_fused_bimamba_matches_reference(self):
        self.assertIn("T4", torch.cuda.get_device_name(0))
        torch.manual_seed(42)
        reference = BiMambaV2(dim=16)
        # Stable dt initialization for the small correctness fixture.
        for projection in (reference.dt_proj, reference.dt_proj_b):
            torch.nn.init.constant_(projection.bias, -3)
        x = torch.randn(2, 19, 16, requires_grad=True)
        expected = reference(x)
        expected.square().mean().backward()
        for precision in (torch.float32, torch.float16):
            actual_model = copy.deepcopy(reference).cuda()
            actual_model.zero_grad(set_to_none=True)
            actual_x = x.detach().cuda().requires_grad_()
            with torch.autocast("cuda", dtype=torch.float16, enabled=precision == torch.float16):
                actual = actual_model(actual_x)
                actual.float().square().mean().backward()
            torch.testing.assert_close(actual.float().cpu(), expected.detach(), atol=4e-3, rtol=4e-2)
            torch.testing.assert_close(actual_x.grad.cpu(), x.grad, atol=2e-4, rtol=6e-2)
            for (name, parameter), (_, ref) in zip(actual_model.named_parameters(), reference.named_parameters()):
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                torch.testing.assert_close(parameter.grad.cpu(), ref.grad, atol=3e-4, rtol=8e-2)

    def test_fused_add_rmsnorm_matches_reference(self):
        from mamba_ssm.ops.triton.layer_norm import rms_norm_fn
        norm = RMSNorm(192).cuda()
        x = torch.randn(2, 19, 192, device="cuda", requires_grad=True)
        residual = torch.randn_like(x, requires_grad=True)
        expected = norm(x + residual)
        actual, actual_residual = rms_norm_fn(x, norm.weight, None, residual=residual,
                                             eps=norm.eps, prenorm=True, residual_in_fp32=True)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(actual_residual, x + residual)
        actual.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_pretrained_multiresolution_train_and_inference(self):
        for size in (224, 384, 592):
            with self.subTest(resolution=size):
                kwargs, _, _ = load_model_spec("vim", size)
                model = build_model("vim", kwargs)
                load_pretrained_weights("vim", model)
                model.cuda().train()
                images = torch.randn(1, 3, size, size, device="cuda")
                out = model(images)
                out.float().square().mean().backward()
                self.assertEqual(out.shape, (1, 30))
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                model.eval()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    out = model(images)
                self.assertTrue(torch.isfinite(out).all())
                del model, images, out
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
