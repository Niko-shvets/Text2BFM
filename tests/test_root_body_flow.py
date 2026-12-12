import unittest

import numpy as np
import torch

from tex2bfm.physics.reference.rotations import quaternion_multiply, quaternion_to_rotation_6d
from tex2bfm.models.root_body.data import collate
from tex2bfm.models.root_body.model import ROOT_DIM, root_increments, root_windows


class RootBodyFlowTests(unittest.TestCase):
    def test_phase_intervals_label_target_states_and_exclude_initial_pose(self):
        x = np.zeros((6, ROOT_DIM + 2), np.float32)
        text = np.eye(4, dtype=np.float32)
        batch = collate([(x, text, [(0, 2, text[0]), (2, 5, text[1])]), (x[:2], text[:1], [])])
        self.assertEqual(batch["phase_ids"].tolist(), [[-1, 0, 0, 1, 1, 1], [-1] * 6])
        self.assertEqual(batch["motion_mask"][1].tolist(), [True, True, False, False, False, False])
        torch.testing.assert_close(batch["phase_weights"].sum(1), torch.tensor([2., 0.]))

    def test_heading_loss_preserves_signed_full_revolution(self):
        angles = np.linspace(0, 2 * np.pi, 31)
        turns = np.stack((angles, -angles)) / 2
        zeros = np.zeros_like(turns)
        yaw = np.stack((np.cos(turns), zeros, zeros, np.sin(turns)), axis=-1)
        orientation = quaternion_to_rotation_6d(quaternion_multiply(yaw, np.full(4, 0.5)))
        root = torch.zeros(2, 31, ROOT_DIM)
        root[..., 1] = 2.
        root[..., 3:] = torch.from_numpy(orientation)
        increments = root_increments(root, torch.tensor([0., 0., 1.]), fps=30)
        _, whole = root_windows(increments, torch.tensor([[[0, 30]], [[0, 30]]]), window=15)
        expected = torch.tensor([[[2., 0., 2 * np.pi]], [[2., 0., -2 * np.pi]]])
        torch.testing.assert_close(whole, expected, atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
