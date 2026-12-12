"""Hugging Face compatibility for W05 checkpoints."""

from huggingface_hub import PyTorchModelHubMixin

from .model import GeneratorFBcprModelVAE as W05


class GeneratorFBcprModelVAE(W05, PyTorchModelHubMixin):
    pass
