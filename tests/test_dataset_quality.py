from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from tex2bfm.evaluation import dataset_quality as quality
from tex2bfm.evaluation.latent_runs import discover_runs
from tex2bfm.models.latent_diffusion.data import codec_hashes, humenv_schema
from tex2bfm.models.latent_diffusion.motion_plan import MotionPlan
from tex2bfm.models.latent_flow_matching.model import CHECKPOINT_FORMAT, FlowConfig, LatentFlowMatching


class DatasetQualityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fb = self.root / "fb"
        self.fb.mkdir()
        (self.fb / "config.json").write_text("{}")
        (self.fb / "model.safetensors").write_bytes(b"test")

    def test_discovers_only_generators_and_matches_different_vaes_by_content(self):
        for i in range(2):
            folder = self.root / f"model{i}"
            folder.mkdir()
            vae_dir = self.root / f"vae{i}"
            vae_dir.mkdir()
            config = vae_dir / "vae_model_config.json"
            config.write_text("{}")
            weights = vae_dir / "best.pt"
            torch.save({"value": i}, weights)
            meta = dict(format=CHECKPOINT_FORMAT, codec_hashes=codec_hashes(self.fb, weights, config))
            torch.save(meta, folder / "ckpt_step_000000001.pt")
            torch.save(meta, folder / ("best.pt" if i else "ckpt_step_000000010.pt"))
        torch.save({"format": "rollout_reference_v1"}, self.root / "other.pt")
        runs = discover_runs(self.root)
        self.assertEqual([run.checkpoint.name for run in runs], ["ckpt_step_000000010.pt", "best.pt"])
        self.assertEqual([run.vae.parent.name for run in runs], ["vae0", "vae1"])
        torch.save({"value": 20}, self.root / "vae1/best.pt")
        with self.assertRaisesRegex(FileNotFoundError, "model1"):
            discover_runs(self.root)

    def test_errors_use_all_commands_and_only_executed_reference_frames(self):
        slices = dict(root_height=slice(0, 1), root_planar_velocity=slice(1, 3), root_orientation_6d=slice(3, 9))
        schema = SimpleNamespace(r_gen_slice=slices.__getitem__)
        z = np.array([[1., 0.], [1., 0.]])
        target = np.array([[1., 0.], [-1., 0.]])
        r = np.ones((1, 10))
        ref = np.zeros((2, 10))
        ref[-1] = 100
        scores = quality.motion_scores(z, target, r, ref, schema)
        self.assertEqual(scores["z_rmse"], 1.)
        self.assertEqual(scores["z_cosine"], 0.)
        self.assertEqual(scores["r_rmse"], 1.)
        self.assertIsNone(scores["delta_r_rmse"])
        self.assertIsNone(quality.motion_scores(z, z, r[:0], ref, schema)["r_rmse"])

    def test_summary_separates_splits_and_full_prompt_on_paired_clips(self):
        def row(split, value, multi, mode="full"):
            return dict(model="a", split=split, multi=multi, mode=mode, phase_source="manifest",
                        scores=dict(r_rmse=value, z_rmse=value))

        rows = [row("train", 1, False), row("val", 4, False), row("val", 2, True), row("val", 1, True, "mix")]
        result = {(x["split"], x["subset"], x["mode"]): x for x in quality.summarize(rows)}
        self.assertEqual(result["val", "all", "full"]["r_rmse"], 3)
        self.assertEqual(result["val", "multi", "full"]["r_rmse"], 2)
        self.assertEqual(result["val", "multi", "mix"]["clips"], 1)
        self.assertNotIn(("train", "multi", "full"), result)

    def test_manifest_plan_is_reused_and_captions_cover_each_phase(self):
        rows = [SimpleNamespace(z_length=5, record_id=name) for name in ("left", "right")]

        class Dataset:
            def __init__(self, record):
                self.records = [record]

            def __getitem__(self, index):
                return dict(record_id=self.records[index].record_id, text="Full.", qpos=np.zeros((6, 1)))

            def close(self):
                pass

        annotations = {r.record_id: [(0, 2, "Up."), (2, 5, "Walk.")] for r in rows}
        args = SimpleNamespace(manifest=Path("data"), phase_source="auto", seed=3, n=1, multi_only=False,
                               balanced_phases=False,
                               modes=["full", "composed", "mix"], planner_device="cpu")
        with (patch.object(quality, "open_datasets", return_value=tuple(map(Dataset, rows))),
              patch.object(quality, "phase_captions", return_value=annotations),
              patch.object(quality, "load_planner") as load):
            clips, _ = quality.select_clips(args, [], None, 10, 30)
        load.assert_not_called()
        for clip in clips:
            self.assertEqual(clip.captions("full"), ["Full."])
            self.assertEqual(clip.captions("composed"), ["Up. Then Walk."])
            self.assertEqual(clip.captions("mix"), ["Full.", "Up.", "Walk."])
            self.assertEqual(clip.plan.boundaries, (2,))

    def test_balanced_manifest_preserves_multi_group_and_samples_unannotated_without_planner(self):
        class Dataset:
            def __init__(self, split):
                self.records = [SimpleNamespace(z_length=5, record_id=f"{split}{i}") for i in range(7)]

            def __getitem__(self, index):
                return dict(record_id=self.records[index].record_id, text="Full.", qpos=np.zeros((6, 1)), z_length=5)

            def close(self):
                pass

        datasets = Dataset("train"), Dataset("val")
        annotations = {}
        for dataset in datasets:
            for record in dataset.records[:3]:
                annotations[record.record_id] = [(0, 2, "Up."), (2, 5, "Walk.")]
            annotations[dataset.records[3].record_id] = [(0, 5, "Walk.")]
        args = SimpleNamespace(manifest=Path("data"), phase_source="manifest", seed=3, n=2, multi_only=False,
                               balanced_phases=False, modes=["full", "composed", "mix"], planner_device="cpu")
        with (patch.object(quality, "open_datasets", return_value=datasets),
              patch.object(quality, "phase_captions", return_value=annotations),
              patch.object(quality, "load_planner") as load):
            baseline, _ = quality.select_clips(args, [], None, 10, 30)
            args.balanced_phases = True
            clips, _ = quality.select_clips(args, [], None, 10, 30)
            args.n = 3
            annotations["train4"] = [(0, 5, "Walk.")]
            with self.assertRaisesRegex(ValueError, "unannotated train"):
                quality.select_clips(args, [], None, 10, 30)
        load.assert_not_called()
        self.assertEqual([(c.record["record_id"], c.seed) for c in clips if c.multi],
                         [(c.record["record_id"], c.seed) for c in baseline])
        self.assertEqual(len({c.record["record_id"] for c in clips}), 8)
        rows = [dict(split=c.split, model="a", mode=mode, multi=c.multi, phase_source=c.source,
                     scores=dict(r_rmse=1)) for c in clips for mode in args.modes if c.captions(mode)]
        self.assertEqual(len(rows), 16)
        summary = {(r["split"], r["subset"], r["mode"]): r["clips"] for r in quality.summarize(rows)}
        for split in ("train", "val"):
            self.assertEqual(summary[split, "unannotated", "full"], 2)
            self.assertEqual(summary[split, "all", "full"], 4)
            for mode in args.modes:
                self.assertEqual(summary[split, "multi", mode], 2)

    def test_v2_cli_uses_shared_seeds_disjoint_sources_and_complete_clips(self):
        from humenv import HumEnv

        env = HumEnv(state_init="Default", render_mode=None)
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=0)
        schema = humenv_schema(env, 30.)
        obs = observation["proprio"].reshape(-1)
        states = dict(qpos=env.unwrapped.data.qpos, qvel=env.unwrapped.data.qvel, observation=obs)
        dataset = self.root / "v2.hdf5"
        with h5py.File(dataset, "w") as file:
            for i in range(12):
                group = file.create_group(str(i))
                group["source_file"] = str(i // 2)
                group["text"] = f"Caption {i}"
                for key, state in states.items():
                    group[key] = np.tile(state, (6, 1))
        config = FlowConfig(width=8, heads=2, ff_dim=16, root_layers=1, motion_layers=1)
        model = LatentFlowMatching(config, 4, 8, 1)
        payload = dict(format=CHECKPOINT_FORMAT, space="z", schema=schema.to_dict(),
                       codec_hashes=codec_hashes(self.fb, None, None, space="z"), model_config=asdict(config),
                       model_state=model.state_dict(), latent_dim=4, text_dim=8, compression=1,
                       text={"encoder": {"global_encoder": "llm2vec"}})
        torch.save(payload, self.root / "best.pt")
        nu = env.unwrapped.model.nu
        fb = SimpleNamespace(cfg=SimpleNamespace(archi=SimpleNamespace(z_dim=4), obs_dim=len(obs), action_dim=nu),
                             goal_inference=lambda next_obs: next_obs[:, :4], project_z=lambda value: value,
                             act=lambda obs, z, mean: torch.zeros(len(obs), nu))
        output = self.root / "eval"
        args = ["--run", str(self.root), "--v2-dataset", str(dataset), "--n", "2", "--multi-only",
                "--v2-val-ratio", "0.5", "--inference-steps", "2", "--device", "cpu", "--output-root", str(output)]
        single = MotionPlan(("Single.",), (), 5)
        multi = MotionPlan(("Turn.", "Walk."), (2,), 5)
        with (patch("tex2bfm.physics.controller.load_fb", return_value=fb),
              patch.object(quality.OnlineTextEncoder, "__call__", side_effect=lambda batch: dict(vtxt=torch.ones(len(batch), 8))),
              patch.object(quality, "load_planner", return_value=(None, None)) as load,
              patch.object(quality, "plan_with_loaded_model", side_effect=[single, multi, multi] * 2)):
            quality.main(args)
        load.assert_called_once()
        results = [json.loads(row) for row in (output / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(results), 12)
        sources = {}
        for split in ("train", "val"):
            rows = [r for r in results if r["split"] == split]
            self.assertEqual(len({(r["record_id"], r["seed"]) for r in rows}), 2)
            self.assertEqual({r["mode"] for r in rows}, {"full", "composed", "mix"})
            self.assertTrue(all(r["scores"]["steps_executed"] == 5 for r in rows))
            sources[split] = {int(r["record_id"]) // 2 for r in rows}
        self.assertFalse(sources["train"] & sources["val"])
        self.assertTrue((output / "summary.csv").is_file())
