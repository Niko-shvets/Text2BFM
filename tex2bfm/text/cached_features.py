from __future__ import annotations

import numpy as np
import torch

from transformers import (
                AutoModel,
                AutoTokenizer,
                CLIPTextModel,
                CLIPTokenizer,
                T5EncoderModel,
                T5Tokenizer,
            )


class TextEmbeddingEncoder:
    def __init__(
        self,
        device: str | None = None,
        clip_model_name: str = "openai/clip-vit-large-patch14",
        t5_model_name: str = "t5-large",
        qwen_model_name: str = "Qwen/Qwen3-Embedding-8B",
        local_files_only: bool = False,
        load_t5: bool = True,
        qwen_device_map: str | dict = "auto",
        load_clip: bool = True,
    ) -> None:
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._text_cache: dict[str, dict[str, np.ndarray]] = {}

        clip_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        self.clip_tokenizer = self.clip_model = None
        if load_clip:
            self.clip_tokenizer = CLIPTokenizer.from_pretrained(
                clip_model_name, local_files_only=local_files_only,
            )
            self.clip_model = CLIPTextModel.from_pretrained(
                clip_model_name, torch_dtype=clip_dtype, local_files_only=local_files_only,
            ).to(self.device).eval()

        self.t5_tokenizer = self.t5_model = None
        if load_t5:
            self.t5_tokenizer = T5Tokenizer.from_pretrained(
                t5_model_name, local_files_only=local_files_only,
            )
            self.t5_model = T5EncoderModel.from_pretrained(
                t5_model_name, local_files_only=local_files_only,
            ).to(self.device)
            self.t5_model.eval()

        self.qwen_tokenizer = AutoTokenizer.from_pretrained(
            qwen_model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.qwen_model = AutoModel.from_pretrained(
            qwen_model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=qwen_device_map,
            local_files_only=local_files_only,
        ).eval()

    def clear_cache(self) -> None:
        self._text_cache.clear()

    @torch.no_grad()
    def clip_vtxt(self, text: str, max_length: int = 77) -> np.ndarray:
        if self.clip_model is None:
            raise RuntimeError("CLIP was disabled; initialize TextEmbeddingEncoder with load_clip=True")
        cached = self._text_cache.get(text)
        if cached is not None:
            return cached["vtxt"].copy()

        inputs = self.clip_tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.clip_model(**inputs)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return pooled.squeeze(0).to(torch.float16).cpu().numpy()

    @torch.no_grad()
    def t5_ctxt_tokens(
        self,
        text: str,
        max_length: int = 128,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.t5_model is None:
            raise RuntimeError("T5 was disabled; initialize TextEmbeddingEncoder with load_t5=True")
        cached = self._text_cache.get(text)
        if cached is not None:
            return cached["ctxt_t5"].copy(), cached["mask_t5"].copy()

        inputs = self.t5_tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_length,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.t5_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        ctxt = outputs.last_hidden_state.squeeze(0).to(torch.float16).cpu().numpy()
        mask = inputs["attention_mask"].squeeze(0).bool().cpu().numpy().astype("uint8")
        return ctxt, mask

    @torch.no_grad()
    def qwen_ctxt_tokens(
        self,
        text: str,
        max_length: int = 128,
        padding: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        cached = self._text_cache.get(text)
        if cached is not None:
            return cached["ctxt_qwen"].copy(), cached["mask_qwen"].copy()

        padding_value = "max_length" if padding else False
        inputs = self.qwen_tokenizer(
            text,
            return_tensors="pt",
            padding=padding_value,
            truncation=True,
            max_length=max_length,
        )
        device = next(self.qwen_model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        outputs = self.qwen_model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        hs = outputs.hidden_states[-1]
        ctxt = hs.squeeze(0).to(torch.float16).cpu().numpy()
        mask = inputs["attention_mask"].squeeze(0).bool().cpu().numpy().astype("uint8")
        return ctxt, mask

    @torch.no_grad()
    def build_text_features(
        self,
        text: str,
        clip_max_length: int = 77,
        t5_max_length: int = 128,
    ) -> dict[str, np.ndarray]:
        cached = self._text_cache.get(text)
        if cached is not None:
            return {key: value.copy() for key, value in cached.items()}

        vtxt = self.clip_vtxt(text, max_length=clip_max_length)
        ctxt_qwen, mask_qwen = self.qwen_ctxt_tokens(text, max_length=t5_max_length)
        ctxt_t5, mask_t5 = self.t5_ctxt_tokens(text, max_length=t5_max_length)

        features = {
            "ctxt_qwen": ctxt_qwen,
            "mask_qwen": mask_qwen,
            "vtxt": vtxt,
            "ctxt_t5": ctxt_t5,
            "mask_t5": mask_t5,
        }
        self._text_cache[text] = {key: value.copy() for key, value in features.items()}
        return features


__all__ = ["TextEmbeddingEncoder"]
