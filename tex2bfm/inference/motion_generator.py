from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tex2bfm.models.w05.config import GeneratorAdapterConfig, GeneratorTrainConfig
from tex2bfm.models.w05.hub import GeneratorFBcprModelVAE
from tex2bfm.text.cached_features import TextEmbeddingEncoder
from tex2bfm.training.utils import smooth_z_sequence


class MotionGeneratorCore:
    def __init__(
        self,
        model_path: str,
        metamotivo_path: str,
        model_cfg_path: str,
        model_train_cfg_path: str,
        device: str,
        fb_model_specs: list[tuple[str, str]],
        local_files_only: bool = True,
        *,
        separate_components: bool = False,
        vae_checkpoint_path: str | None = None,
        vae_config_path: str | None = None,
    ) -> None:
        self.device = device
        self.local_files_only = local_files_only
        self.separate_components = separate_components
        self.vae_checkpoint_path = vae_checkpoint_path
        self.vae_config_path = vae_config_path
        if (vae_checkpoint_path or vae_config_path) and not separate_components:
            raise ValueError("Explicit VAE paths require separate_components=True.")

        self.agent, self.model_cfg, self.train_cfg = self._load_model(
            checkpoint_path=model_path,
            metamotivo_path=metamotivo_path,
            model_cfg_path=model_cfg_path,
            model_train_cfg_path=model_train_cfg_path,
        )

        self.text_encoder = TextEmbeddingEncoder(
            device=device,
            local_files_only=local_files_only,
            **({"load_t5": False, "qwen_device_map": {"": device}}
               if separate_components else {}),
        )

    @staticmethod
    def _apply_known_fields(cfg, payload: dict[str, Any] | None):
        if payload is None:
            return cfg

        valid_fields = set(cfg.__dataclass_fields__.keys())
        for key, value in payload.items():
            if key in valid_fields:
                setattr(cfg, key, value)

        return cfg

    @staticmethod
    def _load_json(path: str | Path) -> dict[str, Any]:
        json_path = Path(path)
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict):
            raise TypeError(
                f"Expected a JSON object in {json_path}, got {type(payload).__name__}"
            )

        return payload

    def _resolve_configs(
        self,
        train_cfg_path: str | Path | None,
        model_cfg_path: str | Path | None,
    ) -> tuple[GeneratorTrainConfig, GeneratorAdapterConfig]:
        train_cfg = GeneratorTrainConfig()
        model_cfg = GeneratorAdapterConfig()

        if train_cfg_path is not None:
            train_cfg_path = Path(train_cfg_path).expanduser()
            if train_cfg_path.exists():
                train_cfg = self._apply_known_fields(
                    train_cfg,
                    self._load_json(train_cfg_path),
                )

        if model_cfg_path is not None:
            model_cfg_path = Path(model_cfg_path).expanduser()
            if model_cfg_path.exists():
                model_cfg = self._apply_known_fields(
                    model_cfg,
                    self._load_json(model_cfg_path),
                )

        return train_cfg, model_cfg

    def _build_agent(
        self,
        checkpoint_path: str,
        metamotivo_path: str,
        model_config: GeneratorAdapterConfig,
        strict: bool = True,
    ):
        agent = GeneratorFBcprModelVAE.from_pretrained(
            metamotivo_path,
            local_files_only=self.local_files_only,
            mdm_vae=model_config,
        ).to(self.device)

        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        state_dict = payload.get("model_state", payload)
        agent.load_state_dict(state_dict, strict=strict)

        if (
            getattr(agent, "ema", None) is not None
            and getattr(agent, "train_modules", None) is not None
        ):
            agent.ema.shadow = {}
            agent.ema.backup = {}
            agent.ema._init_from(agent.train_modules)

        agent.eval()
        return agent

    def _load_model(
        self,
        checkpoint_path: str,
        metamotivo_path: str,
        model_cfg_path: str,
        model_train_cfg_path: str,
    ):
        train_cfg, model_cfg = self._resolve_configs(
            model_train_cfg_path,
            model_cfg_path,
        )

        if self.separate_components:
            # Inference uses the selected FB/VAE, never their copies in a full
            # training checkpoint. Reuse the rollout script's strict loaders.
            if self.vae_checkpoint_path is not None:
                model_cfg.vae_checkpoint_path = self.vae_checkpoint_path
            if self.vae_config_path is not None:
                model_cfg.vae_config_path = self.vae_config_path
            model_cfg.backbone_checkpoint_path = ""
            model_cfg.compile = model_cfg.use_ema = False
            model_cfg.freeze_vae_encoder = model_cfg.freeze_vae_decoder = True
            agent = self._build_component_agent(checkpoint_path, metamotivo_path, model_cfg)
            return agent, model_cfg, train_cfg

        agent = self._build_agent(
            checkpoint_path=checkpoint_path,
            metamotivo_path=metamotivo_path,
            model_config=model_cfg,
            strict=True,
        )

        return agent, model_cfg, train_cfg

    def _build_component_agent(self, checkpoint_path, metamotivo_path, model_cfg):
        from tex2bfm.physics.controller import load_fb
        from tex2bfm.models.w05.train import build_agent, extract_generator_weights, generator_state

        fb_path = Path(metamotivo_path)
        fb = load_fb(fb_path, "cpu")
        vae_cfg = self._load_json(model_cfg.vae_config_path)
        if vae_cfg["input_width"] != fb.cfg.archi.z_dim:
            raise ValueError("VAE input_width differs from the selected FB z_dim.")
        agent = build_agent(self._load_json(fb_path / "config.json"), model_cfg, fb, self.device)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw = payload.get("model_state", payload.get("state_dict", payload))
        state = extract_generator_weights(raw, generator_state(agent))
        self.checkpoint_weights = "saved_ema" if payload.get("evaluated_ema", False) else "saved"
        ema = payload.get("ema_state")
        if ema is not None and not payload.get("evaluated_ema", False):
            expected = {key for key, _ in agent.named_parameters()
                        if key.startswith(("generator_model.", "text_adapter."))}
            if set(ema) != expected:
                raise ValueError("EMA parameter keys differ from generator/text adapter.")
            for key, value in ema.items():
                if value.shape != state[key].shape:
                    raise ValueError(f"EMA shape mismatch: {key}")
                state[key] = value
            self.checkpoint_weights = "ema_state"
        incompatible = agent.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(f"Unexpected generator weights: {incompatible.unexpected_keys}")
        return agent.eval().requires_grad_(False)

    def encode_text(self, text: str):
        vtxt = self.text_encoder.clip_vtxt(text)
        ctxt, ctxt_mask = self.text_encoder.qwen_ctxt_tokens(
            text,
            padding=not (getattr(self.model_cfg, "phase_loss_weight", 0.0) > 0),
        )

        return self.emb_preprocess(
            ctxt=ctxt,
            ctxt_mask_arr=ctxt_mask,
            vtxt=vtxt,
        )

    def emb_preprocess(self, ctxt, ctxt_mask_arr, vtxt):
        vtxt = torch.from_numpy(
            np.asarray(vtxt, dtype=np.float32)
        ).to(self.device, non_blocking=True)

        if vtxt.dim() == 1:
            vtxt = vtxt.unsqueeze(0)
        elif vtxt.dim() == 3 and vtxt.shape[1] == 1:
            vtxt = vtxt.squeeze(1)

        ctxt = torch.from_numpy(
            np.asarray(ctxt, dtype=np.float32)
        ).to(self.device, non_blocking=True)

        if ctxt.dim() == 1:
            ctxt = ctxt.unsqueeze(0).unsqueeze(0)
        elif ctxt.dim() == 2:
            ctxt = ctxt.unsqueeze(0)

        if ctxt_mask_arr is None:
            ctxt_mask = ctxt.abs().sum(dim=-1) > 0
        else:
            ctxt_mask = torch.from_numpy(
                np.asarray(ctxt_mask_arr, dtype=np.bool_)
            ).to(self.device, non_blocking=True)

            if ctxt_mask.dim() == 1:
                ctxt_mask = ctxt_mask.unsqueeze(0)

        return ctxt, ctxt_mask, vtxt

    @torch.no_grad()
    def generate_z_sequence(self, text: str, seq_len: int | None = None):
        ctxt, ctxt_mask, vtxt = self.encode_text(text)

        if seq_len is None:
            seq_len = self.train_cfg.max_seq_length

        text_ctx = self.agent.tracking_inference(
            vtxt_input=vtxt,
            ctxt_input=ctxt,
            ctxt_mask=ctxt_mask,
            seq_length=seq_len,
            guidance_scale=self.model_cfg.guidance_scale,
        ).squeeze(0)

        text_ctx_smoothed = smooth_z_sequence(text_ctx, sigma=1.0)
        z_seq = self.agent.project_z(text_ctx_smoothed)

        return z_seq

    @torch.no_grad()
    def generate_z_sequence_from_emb(
        self,
        ctxt,
        ctxt_mask,
        vtxt,
        seq_len: int | None = None,
    ):
        ctxt, ctxt_mask, vtxt = self.emb_preprocess(
            ctxt=ctxt,
            ctxt_mask_arr=ctxt_mask,
            vtxt=vtxt,
        )

        if seq_len is None:
            seq_len = self.train_cfg.max_seq_length

        text_ctx = self.agent.tracking_inference(
            vtxt_input=vtxt,
            ctxt_input=ctxt,
            ctxt_mask=ctxt_mask,
            seq_length=seq_len,
            guidance_scale=self.model_cfg.guidance_scale,
        ).squeeze(0)

        text_ctx_smoothed = smooth_z_sequence(text_ctx, sigma=1.0)
        z_seq = self.agent.project_z(text_ctx_smoothed)

        return z_seq
