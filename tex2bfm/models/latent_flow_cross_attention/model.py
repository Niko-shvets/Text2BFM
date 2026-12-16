"""Condition both stages of latent flow matching on contextual Qwen tokens."""

from dataclasses import dataclass

import torch
from torch import nn

from tex2bfm.models.latent_flow_matching.model import FlowConfig, LatentFlowMatching


CHECKPOINT_FORMAT = "latent_flow_cross_attention_v1"


@dataclass(frozen=True)
class CrossAttentionConfig(FlowConfig):
    width: int = 768
    heads: int = 12
    root_layers: int = 6
    motion_layers: int = 12
    ff_dim: int = 3072
    token_dim: int = 4096


class GatedCrossAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, motion, context):
        tokens, padding, dropped = context
        update, _ = self.attention(self.norm(motion), tokens, tokens, key_padding_mask=padding,
                                   need_weights=False)
        # Mask the residual, not every key in a row (undefined softmax).
        if dropped is not None:
            update = update.masked_fill(dropped[:, None, None], 0)
        return self.gate * update


class CrossAttentionFlow(LatentFlowMatching):
    def __init__(self, config, latent_dim, text_dim, compression):
        super().__init__(config, latent_dim, text_dim, compression)
        self.token_projection = nn.Sequential(nn.LayerNorm(config.token_dim), nn.Linear(config.token_dim, config.width))
        for block in (*self.root_blocks, *self.motion_blocks):
            block.cross_attention = GatedCrossAttention(config.width, config.heads)

    def text_condition(self, text, *, text_tokens, text_mask, dropped=None, guided=False):
        if (text_tokens.ndim != 3 or text_tokens.shape[0] != len(text)
                or text_tokens.shape[2] != self.config.token_dim):
            raise ValueError(f"Expected Qwen tokens [batch, length, {self.config.token_dim}]")
        if text_mask.shape != text_tokens.shape[:2] or not text_mask.bool().any(dim=1).all():
            raise ValueError("Expected a matching Qwen mask with at least one valid token per caption")
        condition, _ = super().text_condition(text, dropped=dropped, guided=guided)
        padding = ~text_mask.to(device=text.device, dtype=torch.bool)
        tokens = text_tokens.to(text).masked_fill(padding[..., None], 0)
        tokens = self.token_projection(tokens)
        if guided:
            dropped = torch.arange(2 * len(text), device=text.device) < len(text)
            tokens = torch.cat((torch.zeros_like(tokens), tokens))
            padding = torch.cat((padding, padding))
        return condition, (tokens, padding, dropped)

    def loss(self, batch, **kwargs):
        return super().loss(batch, text_tokens=batch["ctxt_qwen"], text_mask=batch["ctxt_mask"], **kwargs)
