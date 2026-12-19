"""Semantic VAE construction and objectives for pointwise FB commands."""

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from tex2bfm.text.adapter import MultiModalTextConditionAdapter
from tex2bfm.models.vae.config import VAEConfig, VAESemTrainConfig
from tex2bfm.models.vae.sem_loss import MotionTextContrastiveLoss
from tex2bfm.models.vae.vae import VAE


def _apply_dataclass_overrides(cfg, overrides: dict | None):
    if overrides is None:
        return cfg

    valid_fields = set(cfg.__dataclass_fields__.keys())
    unknown_fields = sorted(set(overrides.keys()) - valid_fields)
    if unknown_fields:
        raise KeyError(
            f"Unknown override fields for {type(cfg).__name__}: {', '.join(unknown_fields)}"
        )

    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _resolve_latent_dim(input_width: int, vae_cfg: VAEConfig) -> int:
    if vae_cfg.latent_dim is not None:
        return int(min(max(1, vae_cfg.latent_dim), input_width))
    raw_dim = int(round(float(input_width) * float(vae_cfg.latent_ratio)))
    raw_dim = max(int(vae_cfg.min_latent_dim), raw_dim)
    raw_dim = min(int(vae_cfg.max_latent_dim), raw_dim, int(input_width))
    aligned = max(8, int(round(raw_dim / 8.0) * 8))
    return int(min(aligned, input_width))


def _mask_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_exp = mask.unsqueeze(-1).to(dtype=pred.dtype)
    denom = mask_exp.sum() * pred.shape[-1] + 1e-8
    return ((pred - target).pow(2) * mask_exp).sum() / denom


def _velocity_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 2:
        return pred.new_tensor(0.0)
    pred_vel = pred[:, 1:, :] - pred[:, :-1, :]
    target_vel = target[:, 1:, :] - target[:, :-1, :]
    vel_mask = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).to(dtype=pred.dtype)
    denom = vel_mask.sum() * pred.shape[-1] + 1e-8
    return ((pred_vel - target_vel).pow(2) * vel_mask).sum() / denom


def _kl_loss(dist: torch.distributions.Normal) -> torch.Tensor:
    mu = dist.loc
    std = dist.scale.clamp_min(1e-8)
    log_var = 2.0 * torch.log(std)
    kl = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp())
    return kl.mean()


def _align_reconstruction(z_gt: torch.Tensor, z_rec: torch.Tensor, mask: torch.Tensor):
    seq_len = min(z_gt.shape[1], z_rec.shape[1], mask.shape[1])
    return z_gt[:, :seq_len], z_rec[:, :seq_len], mask[:, :seq_len]


def _align_text_mask(ctxt: torch.Tensor, ctxt_mask: torch.Tensor) -> torch.Tensor:
    target_len = ctxt.shape[1]
    if ctxt_mask.shape[1] == target_len:
        return ctxt_mask
    if ctxt_mask.shape[1] < target_len:
        pad = torch.zeros(
            (ctxt_mask.shape[0], target_len - ctxt_mask.shape[1]),
            device=ctxt_mask.device,
            dtype=torch.bool,
        )
        return torch.cat([ctxt_mask, pad], dim=1)
    return ctxt_mask[:, :target_len]


def _augment_motion_batch(
    z_seq: torch.Tensor,
    z_mask: torch.Tensor,
    train_cfg: VAESemTrainConfig,
) -> torch.Tensor:
    if (not bool(train_cfg.aug_enabled)) or z_seq.numel() == 0:
        return z_seq

    out = z_seq.clone()
    valid = z_mask.unsqueeze(-1).to(dtype=out.dtype)
    bsz, tlen, fdim = out.shape

    # 1) Additive Gaussian noise on valid frames.
    if float(train_cfg.aug_noise_std) > 0.0 and float(train_cfg.aug_noise_prob) > 0.0:
        apply_noise = (
            torch.rand((bsz, 1, 1), device=out.device) < float(train_cfg.aug_noise_prob)
        ).to(dtype=out.dtype)
        noise = torch.randn_like(out) * float(train_cfg.aug_noise_std)
        out = out + noise * apply_noise * valid

    # 2) Global per-sample amplitude scaling.
    if float(train_cfg.aug_scale_prob) > 0.0:
        lo = float(min(train_cfg.aug_scale_min, train_cfg.aug_scale_max))
        hi = float(max(train_cfg.aug_scale_min, train_cfg.aug_scale_max))
        if hi > 0.0 and hi >= lo:
            scale = torch.empty((bsz, 1, 1), device=out.device).uniform_(lo, hi)
            apply_scale = (
                torch.rand((bsz, 1, 1), device=out.device) < float(train_cfg.aug_scale_prob)
            ).to(dtype=out.dtype)
            out = out * (1.0 + apply_scale * (scale - 1.0))

    # 3) Random feature dropout (entire channels for a sample).
    if float(train_cfg.aug_feature_drop_prob) > 0.0:
        keep = (
            torch.rand((bsz, 1, fdim), device=out.device) >= float(train_cfg.aug_feature_drop_prob)
        ).to(dtype=out.dtype)
        out = out * keep

    # 4) Random contiguous time masking on valid frames.
    if float(train_cfg.aug_time_mask_prob) > 0.0 and float(train_cfg.aug_time_mask_max_ratio) > 0.0:
        max_ratio = float(min(max(train_cfg.aug_time_mask_max_ratio, 0.0), 1.0))
        max_span = max(1, int(round(tlen * max_ratio)))
        if max_span > 0:
            for i in range(bsz):
                if torch.rand((), device=out.device) >= float(train_cfg.aug_time_mask_prob):
                    continue
                valid_len = int(z_mask[i].sum().item())
                if valid_len <= 1:
                    continue
                span_hi = min(max_span, valid_len)
                span = int(torch.randint(1, span_hi + 1, (1,), device=out.device).item())
                start_max = max(1, valid_len - span + 1)
                start = int(torch.randint(0, start_max, (1,), device=out.device).item())
                out[i, start : start + span, :] = 0.0

    # Ensure padded frames remain untouched zeros (consistent with masked losses).
    out = out * valid
    return out


def _ramped_weight(
    *,
    base_weight: float,
    step: int,
    warmup_steps: int,
    start_factor: float,
) -> float:
    if base_weight <= 0:
        return 0.0
    if warmup_steps <= 0:
        return float(base_weight)

    progress = min(1.0, max(0.0, float(step + 1) / float(max(1, warmup_steps))))
    scale = float(start_factor) + (1.0 - float(start_factor)) * progress
    return float(base_weight) * scale


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    warmup_start_factor: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps - 1))
    warmup_start_factor = float(min(max(warmup_start_factor, 0.0), 1.0))
    min_lr_ratio = float(min(max(min_lr_ratio, 0.0), 1.0))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            progress = float(step + 1) / float(max(1, warmup_steps))
            return warmup_start_factor + (1.0 - warmup_start_factor) * progress

        if total_steps <= warmup_steps + 1:
            return 1.0

        progress = float(step - warmup_steps + 1) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class GlobalMotionTextContrastiveHead(nn.Module):
    def __init__(
        self,
        *,
        motion_dim: int,
        text_dim: int,
        hidden_dim: int,
        dropout: float,
        temperature_init: float,
        max_logit_scale: float,
    ):
        super().__init__()
        if temperature_init <= 0:
            raise ValueError("temperature_init must be > 0.")

        self.max_logit_scale = float(max_logit_scale)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature_init)))

        self.motion_proj = nn.Sequential(
            nn.LayerNorm(motion_dim),
            nn.Linear(motion_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, text_dim),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, text_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        *,
        motion: torch.Tensor,
        motion_mask: torch.Tensor,
        text: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        weights = motion_mask.unsqueeze(-1).to(dtype=motion.dtype)
        denom = weights.sum(dim=1).clamp_min(1.0)
        pooled_motion = (motion * weights).sum(dim=1) / denom

        motion_repr = F.normalize(self.motion_proj(pooled_motion.float()), dim=-1)
        text_repr = F.normalize(self.text_proj(text.float()), dim=-1)

        labels = torch.arange(motion.shape[0], device=motion.device)
        logit_scale = self.logit_scale.exp().clamp(max=self.max_logit_scale)
        logits = logit_scale * (motion_repr @ text_repr.T)

        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        loss = 0.5 * (loss_i2t + loss_t2i)

        with torch.no_grad():
            pred_i2t = logits.argmax(dim=1)
            pred_t2i = logits.argmax(dim=0)
            metrics = {
                "acc_i2t": float((pred_i2t == labels).float().mean().item()),
                "acc_t2i": float((pred_t2i == labels).float().mean().item()),
                "logit_scale": float(logit_scale.item()),
            }

        return loss, metrics


class Phase1SemanticVAE(nn.Module):
    def __init__(
        self,
        *,
        vae: VAE,
        text_adapter: MultiModalTextConditionAdapter,
        sem_loss: MotionTextContrastiveLoss,
        vtxt_loss: GlobalMotionTextContrastiveHead,
        fb_kl_loss: Callable,
    ):
        super().__init__()
        self.vae = vae
        self.text_adapter = text_adapter
        self.sem_loss = sem_loss
        self.vtxt_loss = vtxt_loss
        self.fb_kl_loss = fb_kl_loss


def _build_phase1_modules(
    *,
    batch: dict,
    vae_cfg: VAEConfig,
    train_cfg: VAESemTrainConfig,
    device: str,
    fb_kl_loss: Callable,
) -> tuple[Phase1SemanticVAE, VAEConfig]:
    z_sample = batch['fb_traj_embedding']
    ctxt_sample = batch['ctxt_qwen']
    vtxt_sample = batch['vtxt']

    input_width = int(z_sample.shape[-1]) if vae_cfg.input_width is None else int(vae_cfg.input_width)
    latent_dim = _resolve_latent_dim(input_width, vae_cfg)
    vae_cfg.input_width = input_width
    vae_cfg.latent_dim = latent_dim

    vae = VAE(
        input_width=input_width,
        output_emb_width=latent_dim,
        down_t=vae_cfg.down_t,
        stride_t=vae_cfg.stride_t,
        width=vae_cfg.width,
        depth=vae_cfg.depth,
        dilation_growth_rate=vae_cfg.dilation_growth_rate,
        activation=vae_cfg.activation,
        norm=vae_cfg.norm,
        res_dropout=float(vae_cfg.res_dropout),
        pad_mode=vae_cfg.pad_mode,
        ae=vae_cfg.ae,
    ).to(device)

    text_adapter = MultiModalTextConditionAdapter(
        ctxt_dim=int(ctxt_sample.shape[-1]),
        vtxt_dim=int(vtxt_sample.shape[-1]),
        hidden_dim=int(train_cfg.text_adapter_hidden_dim),
        out_vtxt_dim=int(vtxt_sample.shape[-1]),
        out_ctxt_dim=int(ctxt_sample.shape[-1]),
        nhead=int(train_cfg.text_adapter_nhead),
        num_layers=int(train_cfg.text_adapter_num_layers),
        dropout=float(train_cfg.text_adapter_dropout),
    ).to(device)

    latent_seq_len = max(
        1,
        int(math.ceil(float(train_cfg.max_seq_length) / float(int(vae_cfg.stride_t) ** int(vae_cfg.down_t)))),
    )
    sem_loss = MotionTextContrastiveLoss(
        motion_dim=int(latent_dim),
        text_dim=int(ctxt_sample.shape[-1]),
        hidden_dim=int(train_cfg.sem_hidden_dim),
        num_heads=int(train_cfg.sem_num_heads),
        num_motion_layers=int(train_cfg.sem_motion_layers),
        max_motion_len=latent_seq_len,
        dropout=float(train_cfg.sem_dropout),
        temperature_init=float(train_cfg.sem_temperature_init),
        frame_score_mode=str(train_cfg.sem_frame_score_mode),
        token_pool_tau=float(train_cfg.sem_token_pool_tau),
        frame_pool_tau=float(train_cfg.sem_frame_pool_tau),
        importance_entropy_weight=float(train_cfg.sem_importance_entropy_weight),
        max_logit_scale=float(train_cfg.sem_max_logit_scale),
    ).to(device)

    vtxt_loss = GlobalMotionTextContrastiveHead(
        motion_dim=int(latent_dim),
        text_dim=int(vtxt_sample.shape[-1]),
        hidden_dim=int(train_cfg.sem_hidden_dim),
        dropout=float(train_cfg.sem_dropout),
        temperature_init=float(train_cfg.vtxt_temperature_init),
        max_logit_scale=float(train_cfg.vtxt_max_logit_scale),
    ).to(device)

    return Phase1SemanticVAE(
        vae=vae,
        text_adapter=text_adapter,
        sem_loss=sem_loss,
        vtxt_loss=vtxt_loss,
        fb_kl_loss=fb_kl_loss,
    ).to(device), vae_cfg


def _compute_phase1_loss(
    model: Phase1SemanticVAE,
    batch: dict,
    train_cfg: VAESemTrainConfig,
    device: str,
    *,
    sem_weight: float | None = None,
    vtxt_weight: float | None = None,
    apply_augment: bool = False,
    deterministic_reconstruction: bool = False,
    mask_latent_losses: bool = False,
    motion_objective=None,
):
    sem_weight = float(train_cfg.sem_weight if sem_weight is None else sem_weight)
    vtxt_weight = float(train_cfg.vtxt_weight if vtxt_weight is None else vtxt_weight)

    z_seq = batch['fb_traj_embedding'].to(device, non_blocking=True)
    z_mask = batch["mask"].to(device, non_blocking=True)
    obs_seq = batch["observation"].to(device, non_blocking=True)
    ctxt = batch['ctxt_qwen'].to(device, non_blocking=True)
    vtxt = batch['vtxt'].to(device, non_blocking=True)
    ctxt_mask = batch.get("ctxt_mask", None)
    if ctxt_mask is None:
        ctxt_mask = ctxt.abs().sum(dim=-1) > 0
    else:
        ctxt_mask = ctxt_mask.to(device, non_blocking=True).bool()
    ctxt_mask = _align_text_mask(ctxt, ctxt_mask)

    z_input = _augment_motion_batch(z_seq, z_mask, train_cfg) if apply_augment else z_seq

    if model.vae.ae:
        z_rec, m = model.vae(z_input)
        dist = None
        m_for_sem = m
    elif deterministic_reconstruction:
        _, dist = model.vae.encode(z_input)
        m = m_for_sem = dist.loc
        z_rec = model.vae.decode(m)
    else:
        z_rec, m, dist = model.vae(z_input)
        m_for_sem = dist.loc

    # print(z_input.shape, m.shape)

    z_gt, z_rec, z_mask = _align_reconstruction(z_seq, z_rec, z_mask)
    seq_len = min(z_gt.shape[1], obs_seq.shape[1], z_mask.shape[1])
    z_gt, z_rec, z_mask, obs_seq = (
        z_gt[:, :seq_len],
        z_rec[:, :seq_len],
        z_mask[:, :seq_len],
        obs_seq[:, :seq_len],
    )

    recon_loss = _mask_mse(z_rec, z_gt, z_mask)
    vel_loss = _velocity_loss(z_rec, z_gt, z_mask)
    kl_loss = z_gt.new_tensor(0.0) if dist is None else _kl_loss(dist)

    adapted = model.text_adapter(ctxt_emb=ctxt, vtxt_emb=vtxt, attention_mask=ctxt_mask)
    m_mask = torch.nn.functional.interpolate(
        z_mask.float().unsqueeze(1),
        size=m_for_sem.shape[1],
        mode="nearest",
    ).squeeze(1) > 0.5

    sem_loss, sem_metrics, _ = model.sem_loss(
        motion=m_for_sem,
        text=adapted.ctxt,
        motion_mask=m_mask,
        text_mask=adapted.ctxt_mask,
    )
    vtxt_loss, vtxt_metrics = model.vtxt_loss(
        motion=m_for_sem,
        motion_mask=m_mask,
        text=adapted.vtxt,
    )

    fb_kl_loss = model.fb_kl_loss(
        z1=z_rec,
        z2=z_gt,
        obs=obs_seq,
        mask=z_mask,
    )

    latent_l2 = m_for_sem.pow(2).mean()
    if mask_latent_losses:
        latent_weights = m_mask.unsqueeze(-1).to(dtype=m_for_sem.dtype)
        latent_denom = (latent_weights.sum() * m_for_sem.shape[-1]).clamp_min(1)
        latent_l2 = (m_for_sem.pow(2) * latent_weights).sum() / latent_denom
        if dist is not None:
            mu, std = dist.loc.float(), dist.scale.float().clamp_min(1e-8)
            pointwise_kl = 0.5 * (mu.pow(2) + std.pow(2) - 1 - 2 * std.log())
            kl_loss = (pointwise_kl * latent_weights).sum() / latent_denom

    total_loss = recon_loss + sem_weight * sem_loss + vtxt_weight * vtxt_loss + 0.1 * fb_kl_loss
    if train_cfg.vel_weight > 0:
        total_loss = total_loss + float(train_cfg.vel_weight) * vel_loss
    if (not model.vae.ae) and train_cfg.kl_weight > 0:
        total_loss = total_loss + float(train_cfg.kl_weight) * kl_loss
    if train_cfg.latent_l2_weight > 0:
        total_loss = total_loss + float(train_cfg.latent_l2_weight) * latent_l2

    stats = {
        "loss": total_loss.detach(),
        "recon": recon_loss.detach(),
        "vel": vel_loss.detach(),
        "kl": kl_loss.detach(),
        "fb_kl": fb_kl_loss.detach(),
        "sem": sem_loss.detach(),
        "vtxt": vtxt_loss.detach(),
        "latent_l2": latent_l2.detach(),
        "m_abs_mean": m.detach().abs().mean(),
        "acc_i2t": sem_metrics["acc_i2t"],
        "acc_t2i": sem_metrics["acc_t2i"],
        "vtxt_acc_i2t": vtxt_metrics["acc_i2t"],
        "vtxt_acc_t2i": vtxt_metrics["acc_t2i"],
        "sem_logit_scale": sem_metrics["logit_scale"],
        "vtxt_logit_scale": vtxt_metrics["logit_scale"],
        "sem_weight": sem_weight,
        "vtxt_weight": vtxt_weight,
    }
    if motion_objective is not None:
        extra, terms = motion_objective(z_rec, z_gt, z_mask, batch)
        total_loss = total_loss + extra
        stats.update(terms, loss=total_loss.detach())
    return total_loss, stats
