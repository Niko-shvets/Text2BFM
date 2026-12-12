import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from tex2bfm.physics.reference import ReferenceSchema
from tex2bfm.models.rollout_surrogate.train import RolloutDataset
from tex2bfm.physics.reference.rotations import quaternion_multiply, quaternion_to_rotation_6d
from tex2bfm.models.rollout_surrogate.model import RolloutReferenceModel, accumulated_yaw_loss
from tex2bfm.models.rollout_surrogate.data import ReferenceCollator


SCHEMA = ReferenceSchema(
    version="test", model_hash="test", nq=7, nv=6, root_joint_id=0, joints=(),
    r_gen_slices={"root_height": (0, 1), "root_planar_velocity": (1, 3), "root_orientation_6d": (3, 9)},
    r_aux_slices={}, contact_names=(), body_names=(),
)


class RolloutReferenceTests(unittest.TestCase):
    def test_partial_dataset_keeps_manifest_indices_and_fixed_membership(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["clip0", "clip1", "clip2", "clip3"]
            (root / "run_config.json").write_text(json.dumps({
                "format": "generator_rollout_latents_v1", "split": "train", "tasks": names,
            }))
            for i in (1, 3):
                np.savez(root / f"{i:06d}.npz",
                         metrics=json.dumps(dict(task_name=names[i], horizon=1, accepted=False)),
                         z_base=np.full((1, 2), i), qpos_base=np.zeros((2, 7)), qvel_base=np.zeros((2, 6)))
            (root / "000000.tmp").touch()
            with self.assertRaisesRegex(ValueError, "Missing rollout for clip0"):
                RolloutDataset(root)
            subset = RolloutDataset(root, allow_partial=True)
            (root / "000002.npz").touch()
            self.assertEqual(subset.tasks, ["clip1", "clip3"])
            self.assertEqual(len(subset), 2)
            np.testing.assert_array_equal(subset[1][0][0], [[3, 3]])

    def test_commands_use_post_step_pose_and_incoming_velocity(self):
        r = np.zeros((3, SCHEMA.r_gen_dim), dtype=np.float32)
        r[:, 0] = [1.0, 1.1, 1.2]
        r[:, 1] = [3, 6, 6]
        collator = ReferenceCollator(30)
        collator.builder = SimpleNamespace(schema=SCHEMA, build=lambda qpos, qvel: SimpleNamespace(r_gen=r))
        complete = np.zeros((3, 7)), np.zeros((3, 6))
        stopped = np.zeros((1, 7)), np.zeros((1, 6))
        batch = collator.rollout_batch([
            [(np.zeros((2, 2), np.float32), *complete), (np.zeros((2, 2), np.float32), *stopped)],
        ])
        torch.testing.assert_close(batch["reference"][0, :, 0], torch.tensor([1.1, 1.2]))
        torch.testing.assert_close(batch["reference"][0, :, 1].cumsum(0) / 30, torch.tensor([0.1, 0.3]))
        self.assertEqual(batch["frame_mask"].tolist(), [[True, True], [False, False]])
        self.assertTrue(batch["command_mask"].all())

    def test_auxiliary_loss_backpropagates_through_frozen_model(self):
        torch.manual_seed(4)
        model = RolloutReferenceModel(SCHEMA, 30, z_dim=3, width=8, depth=2).eval().requires_grad_(False)
        z = torch.randn(2, 4, 3, requires_grad=True)
        state = torch.randn(2, 13)
        mask = torch.ones(2, 4, dtype=torch.bool)
        reference_mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
        target = torch.randn(2, 4, SCHEMA.r_gen_dim)
        loss = model.generator_loss(
            z, mask, torch.tensor([0.5, 0.5]), reference=target, reference_mask=reference_mask,
            initial_state=state, time_min=0.3, time_max=0.9, max_samples=8, penalize_incomplete=True,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad[0, :3].abs().sum().item(), 0)
        self.assertEqual(z.grad[~reference_mask].abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_accumulated_yaw_distinguishes_full_turn_direction_and_ignores_padding(self):
        def orientations(angle):
            zeros = np.zeros_like(angle)
            yaw = np.stack((np.cos(angle / 2), zeros, zeros, np.sin(angle / 2)), axis=-1)
            return torch.tensor(quaternion_to_rotation_6d(quaternion_multiply(yaw, np.full(4, 0.5))),
                                dtype=torch.float32)[None]

        angle = np.linspace(0, 2 * np.pi, 31)[1:]
        target = orientations(angle)
        wrong = orientations(-angle)
        valid = torch.ones(1, len(angle), dtype=torch.bool)
        self.assertEqual(accumulated_yaw_loss(target, target, valid, 30).item(), 0)
        self.assertGreater(accumulated_yaw_loss(wrong, target, valid, 30).item(), 2)

        valid[:, 10:] = False
        wrong.requires_grad_(True)
        padded_loss = accumulated_yaw_loss(wrong, target, valid, 30)
        trimmed_loss = accumulated_yaw_loss(wrong[:, :10], target[:, :10], valid[:, :10], 30)
        torch.testing.assert_close(padded_loss, trimmed_loss)
        padded_loss.backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertEqual(wrong.grad[:, 10:].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
