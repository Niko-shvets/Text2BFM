import unittest

import numpy as np
import torch

from tex2bfm.models.latent_diffusion.data import apply_at_clip_length, root_targets
from tex2bfm.models.latent_diffusion.model import DenoiserConfig, LatentDiffusion, integrate_root, interval_frames
from tex2bfm.physics.reference.rotations import quaternion_multiply


class LatentDiffusionTests(unittest.TestCase):
    def make_model(self, variant="B"):
        config = DenoiserConfig(width=16, heads=2, root_layers=1, motion_layers=1,
                                ff_dim=32, diffusion_steps=8, variant=variant)
        return LatentDiffusion(config, latent_dim=4, text_dim=8, compression=4)

    def test_partial_interval_reconstructs_full_signed_turn(self):
        for transitions in (3, 4, 5):
            for sign in (-1, 1):
                yaw = np.linspace(0, sign * 2 * np.pi, transitions + 1)
                zeros = np.zeros_like(yaw)
                orientation = np.column_stack((np.cos(yaw / 2), zeros, zeros, np.sin(yaw / 2)))
                quaternion = quaternion_multiply(orientation, np.full(4, .5))
                xyz = np.column_stack((np.linspace(0, 1, len(yaw)), zeros, zeros + 1))
                root = root_targets(np.c_[xyz, quaternion], 4, 30, 0)
                frames = interval_frames(torch.tensor([transitions]), len(root), 4)
                path = integrate_root(root[None], frames / 30)
                final = torch.tensor([1., 0., sign * 2 * np.pi])
                torch.testing.assert_close(path[0, -1], final)
                self.assertEqual(int(frames.sum()), transitions)

    def test_group_norm_uses_only_the_actual_clip(self):
        norm = torch.nn.GroupNorm(2, 4)
        padded = torch.randn(2, 5, 4, requires_grad=True)

        def normalize(x):
            return norm(x.transpose(1, 2)).transpose(1, 2)

        expected = normalize(padded[:1, :2])
        result = apply_at_clip_length(normalize, padded, [2, 5], [2, 5])
        torch.testing.assert_close(result[:1, :2], expected)
        result[0, 0, 0].backward()
        self.assertGreater(float(padded.grad[0, :2].abs().sum()), 0)
        self.assertEqual(float(padded.grad[0, 2:].abs().sum()), 0)

    def test_motion_gradient_cannot_update_root_head_via_plan(self):
        model = self.make_model()
        x = torch.randn(2, 3, 4)
        steps = torch.tensor([0, 7])
        lengths = torch.tensor([3, 9])
        text = model.text_projection(torch.randn(2, 8))
        clean, _ = model(x, steps, text, lengths)
        clean.square().mean().backward()
        self.assertIsNone(model.root_head[-1].weight.grad)
        self.assertIsNotNone(model.plan_projection.weight.grad)
        self.assertIsNotNone(model.root_blocks[0].attn.in_proj_weight.grad)

    def test_ddim_finishes_at_the_clean_prediction(self):
        model = self.make_model().eval()
        text = torch.randn(2, 8)
        lengths = torch.tensor([1, 5])
        seed = 43
        noise = torch.randn((2, 2, 4), generator=torch.Generator().manual_seed(seed))
        cond = model.text_projection(text)
        cond = torch.cat((model.null_text.expand_as(cond), cond))
        with torch.no_grad():
            x, root = model(noise.repeat(2, 1, 1), torch.full((4,), 7), cond, lengths.repeat(2))
        uncond, cond = x.chunk(2)
        sample = model.sample(text, lengths, steps=1, guidance=2, generator=torch.Generator().manual_seed(seed))
        torch.testing.assert_close(sample.latent, uncond + 2 * (cond - uncond))
        torch.testing.assert_close(sample.root_conditional, root[2:])
        torch.testing.assert_close(sample.root_unconditional, root[:2])


if __name__ == "__main__":
    unittest.main()
