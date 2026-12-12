"""CPU checks for paired generator diagnostics."""

import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tex2bfm.evaluation.baseline import evaluate_clip, load_records, main, save_clip, summarize
from tex2bfm.physics.rollout import RolloutEvaluator
from tex2bfm.models.vae import checkpoint


class GeneratorBaselineTests(unittest.TestCase):
    def test_pairs_controls_and_generated_samples_on_the_same_reference(self):
        agent = SimpleNamespace(
            cfg=SimpleNamespace(obs_dim=2, archi=SimpleNamespace(z_dim=2)),
            vae_cfg=SimpleNamespace(stride_t=2, down_t=1),
            vae=object(), goal_inference=lambda next_obs: next_obs,
            project_z=lambda z: z,
        )
        initial = dict(qpos=np.zeros(7), qvel=np.zeros(6))
        reference = (initial, None, 2)
        observed = []
        sampled = []

        def execute(commands, expected_reference, seed):
            self.assertIs(expected_reference, reference)
            self.assertEqual(seed, 42)
            observed.append(np.asarray(commands))
            return dict(rollout_loss=0.25, coverage=1, pose_m=0.1, root_m=0.2,
                        rotation_rad=0, completed=True, numerical_failure=False), {
                            "qpos": np.zeros((3, 7)), "qvel": np.zeros((3, 6)), "z": commands,
                        }

        def sample(record, horizon, seed, *, guidance_scale):
            sampled.append((horizon, seed, guidance_scale))
            return np.full((2, 2), seed)

        evaluator = SimpleNamespace(agent=agent, device="cpu",
                                    reference=lambda record, limit: reference,
                                    execute_contexts=execute, sample=sample, execute=execute)
        record = dict(task_name="walk", observation=np.arange(8).reshape(4, 2),
                      qpos=np.zeros((4, 7)), qvel=np.zeros((4, 6)))
        guidance = {"generated": 5., "cfg_1.0": 1.}
        with patch.object(checkpoint, "reconstruct", side_effect=lambda _, z, *_args: z + 1):
            row, traces = evaluate_clip(evaluator, record, 2, "reencode", [11, 12], 42, guidance)
        np.testing.assert_array_equal(observed[0], [[2, 3], [4, 5]])
        np.testing.assert_array_equal(observed[1], [[3, 4], [5, 6]])
        self.assertEqual(sampled, [(2, 11, 5.), (2, 12, 5.), (2, 11, 1.), (2, 12, 1.)])
        summary = summarize([row], guidance)
        self.assertEqual(summary["paired_deltas"]["vae_minus_direct"]["rollout_loss"], dict(mean=0., clips=1))
        self.assertEqual(summary["paired_deltas"]["cfg_1.0_minus_generated"]["coverage"]["mean"], 0.)
        with TemporaryDirectory() as output:
            archive = Path(output) / "clip.npz"
            save_clip(archive, row, traces, record, 30.)
            with np.load(archive, allow_pickle=False) as saved:
                self.assertEqual(saved["reference_qpos"].shape, (3, 7))
                np.testing.assert_array_equal(saved["cfg_1.0_000_z"], saved["generated_000_z"])
                self.assertEqual(json.loads(saved["metadata_json"].item())["horizon"], 2)

    def test_explicit_and_decoded_commands_use_same_scoring_for_early_stop(self):
        evaluator = RolloutEvaluator.__new__(RolloutEvaluator)
        evaluator.agent = SimpleNamespace(cfg=SimpleNamespace(archi=SimpleNamespace(z_dim=2)),
                                          decode_motion_contexts=lambda values, _: values)
        evaluator.envs, evaluator.device, evaluator.step_pool = [object()], "cpu", None
        evaluator.features = lambda poses: (
            np.repeat(poses[:, None, :3], 22, axis=1), poses[:, 3:7],
        )
        qpos = np.array([[0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0], [2, 0, 0, 1, 0, 0, 0]])
        qvel = np.zeros((3, 6))
        initial = dict(qpos=qpos[0], qvel=qvel[0])
        reference = (initial, evaluator.features(qpos), 2)
        trace = dict(qpos=qpos[:2], qvel=qvel[:2])
        execution = dict(terminated=True, truncated=False, completed=False, numerical_failure=False)
        with patch("tex2bfm.physics.rollout.execute_context_batch", return_value=[(trace, execution)]):
            oracle, _ = evaluator.execute_contexts(np.ones((2, 2)), reference, 42)
            generated, _ = evaluator.execute(torch.ones((1, 2, 2)), reference, 42)
        self.assertEqual(oracle, generated)
        self.assertEqual(oracle["coverage"], 0.5)
        self.assertEqual(oracle["rollout_loss"], 0.5)

    def test_task_override_only_loads_selected_held_out_records(self):
        names = ["a", "b", "c", "d"]
        index = [dict(task_name=name, is_amass=True) for name in names]
        train = names[np.random.RandomState(42).permutation(4)[-1]]
        held_out = names[np.random.RandomState(42).permutation(4)[0]]
        fields = dict.fromkeys(("qpos", "qvel", "observation", "ctxt_qwen", "vtxt"))

        def buffer(_path, *, keys, task_names=None):
            if keys == ["is_amass"]:
                return SimpleNamespace(storage=index)
            self.assertEqual(task_names, {held_out})
            return SimpleNamespace(storage=[dict(task_name=held_out, **fields)])

        module = SimpleNamespace(TextMotionBuffer=buffer)
        with patch.dict(sys.modules, {"tex2bfm.data.hdf5": module}):
            rows = load_records("test.h5", 42, 0.5, 1, [held_out], "reencode")
            self.assertEqual([row["task_name"] for row in rows], [held_out])
            with self.assertRaisesRegex(ValueError, "outside the held-out AMASS split"):
                load_records("test.h5", 42, 0.5, 1, [train], "reencode")

    def test_caption_filter_runs_after_verifying_training_split(self):
        names = ["a", "b", "c", "d"]
        order = np.random.RandomState(42).permutation(4)
        held_out = [names[i] for i in order[:2]]
        match = held_out[1]
        index = [dict(task_name=name, is_amass=True,
                      text="A person lifts a box" if name != held_out[0] else "A person dances")
                 for name in names]
        required = dict.fromkeys(("qpos", "qvel", "observation", "ctxt_qwen", "vtxt"))

        def buffer(_path, *, keys, task_names=None):
            if keys == ["is_amass", "text"]:
                return SimpleNamespace(storage=index)
            self.assertEqual(task_names, {match})
            return SimpleNamespace(storage=[dict(task_name=match, **required)])

        pattern = re.compile(r"\blifts? a box\b", re.IGNORECASE)
        module = SimpleNamespace(TextMotionBuffer=buffer)
        with patch.dict(sys.modules, {"tex2bfm.data.hdf5": module}):
            rows = load_records("test.h5", 42, 0.5, 1, None, "reencode",
                                validation_tasks=held_out, text_pattern=pattern)
            self.assertEqual([row["task_name"] for row in rows], [match])
            with self.assertRaisesRegex(ValueError, "differs from the saved training run"):
                load_records("test.h5", 42, 0.5, 1, None, "reencode",
                             validation_tasks=[match], text_pattern=pattern)

    def test_cli_reads_split_from_the_training_manifest(self):
        with TemporaryDirectory() as output:
            root = Path(output)
            for name in ("data.h5", "model.safetensors", "config.json", "vae.pt", "generator.pt"):
                (root / name).touch()
            manifest = root / "run_config.json"
            manifest.write_text(json.dumps(dict(split_seed=876, val_ratio=0.25, validation_tasks=["a"])))
            command = ["--dataset", str(root / "data.h5"), "--fb-source", str(root),
                       "--vae-checkpoint", str(root / "vae.pt"), "--vae-config", str(root / "config.json"),
                       "--generator-checkpoint", str(root / "generator.pt"),
                       "--generator-config", str(root / "config.json"),
                       "--training-run-config", str(manifest), "--output-root", str(root / "new")]
            with patch("tex2bfm.evaluation.baseline.run") as run:
                main(command)
            args = run.call_args.args[0]
            self.assertEqual((args.split_seed, args.val_ratio, args.validation_tasks), (876, 0.25, ["a"]))


if __name__ == "__main__":
    unittest.main()
