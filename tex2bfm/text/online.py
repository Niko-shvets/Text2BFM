from functools import cached_property
from pathlib import Path

import torch
from torch.nn.functional import normalize


QWEN = "Qwen/Qwen3-Embedding-8B"
LLM2VEC_BASE = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
LLM2VEC_ADAPTER = f"{LLM2VEC_BASE}-supervised"


def model_directory(source, local_files_only):
    path = Path(source).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if path.is_absolute():
        raise FileNotFoundError(path)
    from huggingface_hub import snapshot_download

    return snapshot_download(
        source, local_files_only=local_files_only,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
    )


class OnlineTextEncoder:
    """Encode each caption as one token for the W05 text inputs."""

    global_dim = 4096

    def __init__(
        self, *, global_encoder, qwen_device="cpu", llm2vec_device="cpu", qwen_model=QWEN,
        llm2vec_base=LLM2VEC_BASE, llm2vec_adapter=LLM2VEC_ADAPTER,
        local_files_only=False, qwen_batch_size=8, conditioning="pooled",
    ):
        if global_encoder not in ("qwen", "llm2vec") or qwen_batch_size < 1:
            raise ValueError("Select qwen or llm2vec and a positive Qwen batch size")
        if conditioning not in ("pooled", "qwen_tokens"):
            raise ValueError(f"Unknown text conditioning format: {conditioning!r}")
        self.global_encoder = global_encoder
        self.conditioning = conditioning
        self.qwen_device = torch.device(qwen_device)
        self.llm2vec_device = torch.device(llm2vec_device)
        self.qwen_batch_size = qwen_batch_size
        self.local_files_only = local_files_only
        self.sources = {}
        if global_encoder == "qwen" or conditioning == "qwen_tokens":
            self.sources["qwen_model"] = qwen_model
        if global_encoder == "llm2vec":
            self.sources.update(llm2vec_base=llm2vec_base, llm2vec_adapter=llm2vec_adapter)

    @cached_property
    def model_paths(self):
        return {key: model_directory(source, self.local_files_only)
                for key, source in self.sources.items()}

    @property
    def metadata(self):
        config = dict(global_encoder=self.global_encoder, conditioning=self.conditioning,
                      local_files_only=True, **self.model_paths)
        if "qwen_model" in self.sources:
            config.update(qwen_device=str(self.qwen_device), qwen_batch_size=self.qwen_batch_size)
        if "llm2vec_base" in self.sources:
            config["llm2vec_device"] = str(self.llm2vec_device)
        return config

    @staticmethod
    def dtype(device):
        return torch.bfloat16 if device.type == "cuda" else torch.float32

    @cached_property
    def qwen(self):
        from transformers import AutoModel, AutoTokenizer

        source = self.model_paths["qwen_model"]
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, padding_side="right")
        with torch.random.fork_rng(devices=[]):
            model = AutoModel.from_pretrained(
                source, local_files_only=True, torch_dtype=self.dtype(self.qwen_device),
                device_map={"": str(self.qwen_device)},
            ).eval().requires_grad_(False)
        return tokenizer, model

    @cached_property
    def llm2vec(self):
        try:
            from tex2bfm._vendor.llm2vec.llm2vec import LLM2Vec
        except ImportError as exc:
            raise RuntimeError("Install the llm2vec project extra to use this encoder") from exc

        with torch.random.fork_rng(devices=[]):
            model = LLM2Vec.from_pretrained(
                self.model_paths["llm2vec_base"], self.model_paths["llm2vec_adapter"],
                torch_dtype=self.dtype(self.llm2vec_device), local_files_only=True,
            )
        return model.to(self.llm2vec_device).eval().requires_grad_(False)

    def _llm2vec_vectors(self, texts):
        model = self.llm2vec
        vectors = []
        # Use single-caption pooling like Kimodo without encode() spawning workers on all GPUs.
        for text in texts:
            sentence = model.prepare_for_tokenization(model._convert_to_str("", text))
            features = model.tokenize([sentence]).to(self.llm2vec_device)
            vectors.append(model(features).float())
        return torch.cat(vectors)

    def record_features(self, caption):
        features = self([caption])
        return {
            "ctxt_qwen": features["ctxt_qwen"][0].cpu().numpy(),
            "mask_qwen": features["ctxt_mask"][0].cpu().numpy(),
            "vtxt": features["vtxt"][0].cpu().numpy(),
        }

    def _qwen_tokens(self, texts):
        tokenizer, model = self.qwen
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        inputs = inputs.to(self.qwen_device)
        mask = inputs["attention_mask"].bool()
        if not mask.any(dim=1).all():
            raise ValueError("Qwen returned an empty token sequence")
        chunks = []
        for start in range(0, len(texts), self.qwen_batch_size):
            stop = start + self.qwen_batch_size
            chunk = {key: value[start:stop] for key, value in inputs.items()}
            chunks.append(model(**chunk, use_cache=False).last_hidden_state.float())
        tokens = torch.cat(chunks)
        if not torch.isfinite(tokens[mask]).all():
            raise ValueError("Qwen returned non-finite text tokens")
        return tokens, mask

    @torch.no_grad()
    def __call__(self, texts):
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Online text encoding expects a batch of nonempty captions")
        if self.global_encoder == "qwen":
            tokens, mask = self._qwen_tokens(texts)
            pooled = tokens[torch.arange(len(texts), device=tokens.device), mask.sum(dim=1) - 1]
        else:
            pooled = self._llm2vec_vectors(texts)
        if pooled.shape != (len(texts), self.global_dim) or not torch.isfinite(pooled).all():
            raise ValueError(f"{self.global_encoder} must return finite [batch, {self.global_dim}] vectors")
        if self.conditioning == "pooled":
            mask = torch.ones((len(texts), 1), dtype=torch.bool, device=pooled.device)
            return dict(ctxt_qwen=pooled[:, None, :], ctxt_mask=mask, vtxt=pooled)

        # Older checkpoints used a sequence of Qwen tokens and a normalized global vector.
        if self.global_encoder == "llm2vec":
            tokens, mask = self._qwen_tokens(texts)
        vtxt = normalize(pooled.to(tokens.device), dim=-1) * self.global_dim ** 0.5
        return dict(ctxt_qwen=tokens.masked_fill(~mask[..., None], 0), ctxt_mask=mask, vtxt=vtxt)
