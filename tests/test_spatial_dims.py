import unittest

import torch

from pytorch_msssim import MS_SSIM, SSIM, ms_ssim, ssim


class TestSpatialDims(unittest.TestCase):
    def check_window(self, module, functional, spatial_dims, depth):
        # With a 3-tap window, 33 pixels allow all five MS-SSIM levels.
        generator = torch.Generator().manual_seed(42)
        x = torch.rand(1, 2, depth, 33, 33, generator=generator, requires_grad=True)
        y = 0.8 * x.detach() + 0.2 * torch.rand(x.shape, generator=generator)
        metric = module(channel=2, spatial_dims=spatial_dims, win_size=3, data_range=1)
        original_shape = metric.win.shape

        expected = functional(x.detach(), y, win_size=3, data_range=1)
        result = metric(x, y)
        self.assertTrue(torch.allclose(result, expected))
        self.assertEqual(metric.win.shape, original_shape)
        result.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_ssim_volume(self):
        self.check_window(SSIM, ssim, spatial_dims=2, depth=33)

    def test_ms_ssim_volume(self):
        self.check_window(MS_SSIM, ms_ssim, spatial_dims=2, depth=33)

    def test_ssim_single_slice(self):
        self.check_window(SSIM, ssim, spatial_dims=3, depth=1)

    def test_ms_ssim_single_slice(self):
        self.check_window(MS_SSIM, ms_ssim, spatial_dims=3, depth=1)
