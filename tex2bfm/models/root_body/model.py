"""Two-stage rectified flow on explicit humanoid poses."""

import torch
from torch import nn
from torch.nn import functional as F

from tex2bfm.models.w05.backbone.network.encoders import TimestepEmbeddingEncoder
from tex2bfm.physics.reference.rotations import quaternion_to_matrix, quaternion_conjugate
from tex2bfm.models.rollout_surrogate.model import heading_increments, heading_vectors, masked_mean


ROOT_DIM = 9  # height, planar velocity in the starting frame, rotation in 6D


def root_increments(root, forward_axis, fps):
    """Outgoing XY displacement and signed change of heading for each transition."""
    yaw = heading_increments(heading_vectors(root[..., 3:ROOT_DIM], forward_axis))
    return torch.cat((root[:, :-1, 1:3] / fps, yaw[..., None]), dim=-1)


def root_windows(increments, spans, window):
    path = F.pad(increments.cumsum(dim=1), (0, 0, 1, 0))
    start, stop = spans.unbind(dim=-1)
    whole = path.gather(1, stop[..., None].expand(-1, -1, 3))
    whole = whole - path.gather(1, start[..., None].expand(-1, -1, 3))
    return path[:, window:] - path[:, :-window], whole


class FlowStage(nn.Module):
    def __init__(self, in_dim, out_dim, width, heads, depth):
        super().__init__()
        self.input = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(
            nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(depth)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, out_dim))

    def forward(self, x, condition, text, motion_mask, text_mask):
        x = self.input(x) + condition
        for block in self.blocks:
            x = block(x, text, tgt_key_padding_mask=~motion_mask, memory_key_padding_mask=~text_mask)
        return self.output(x)


class RootBodyFlow(nn.Module):
    def __init__(self, motion_dim, text_dim, *, heading_base, fps, max_steps,
                 width, heads, root_layers, body_layers, phase_loss_weight):
        super().__init__()
        self.fps, self.max_steps = fps, max_steps
        self.phase_loss_weight = phase_loss_weight
        self.window = max(1, round(0.5 * fps))
        self.register_buffer("motion_mean", torch.zeros(motion_dim))
        self.register_buffer("motion_std", torch.ones(motion_dim))
        self.register_buffer("window_scale", torch.ones(3))
        base_inverse = quaternion_to_matrix(quaternion_conjugate(heading_base))
        self.register_buffer("forward_axis", torch.tensor(base_inverse[:, 0], dtype=torch.float32))

        self.text_project = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.null_text = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Embedding(max_steps + 1, width)
        self.time = TimestepEmbeddingEncoder(width, width, time_factor=1000)
        self.start = nn.Linear(motion_dim, width)
        if phase_loss_weight > 0:
            self.phase_query = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
            self.phase_attention = nn.MultiheadAttention(width, heads, batch_first=True)
            self.phase_readout = nn.Linear(width, text_dim)
            self.phase_input = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.phase_input.weight)
        self.root = FlowStage(motion_dim, ROOT_DIM, width, heads, root_layers)
        # Body sees height, local planar velocity, and incoming yaw increment.
        self.body = FlowStage(motion_dim - ROOT_DIM + 4, motion_dim - ROOT_DIM, width, heads, body_layers)

    def condition(self, text, text_mask, motion_mask, dropped):
        memory = self.text_project(text)
        memory = torch.where(dropped[:, None, None], self.null_text.to(memory.dtype), memory)
        positions = torch.arange(motion_mask.shape[1], device=text.device)
        text_mask = torch.where(dropped[:, None], torch.arange(text.shape[1], device=text.device) == 0, text_mask)
        last = torch.where(text_mask, torch.arange(text.shape[1], device=text.device), 0).amax(1)
        global_text = memory[torch.arange(len(text), device=text.device), last]
        phase = None
        if self.phase_loss_weight > 0:
            length = (motion_mask.sum(dim=1, keepdim=True) - 1).clamp_min(1)
            progress = ((positions - 0.5) / length).clamp(0, 1)
            duration = (length / self.max_steps).expand_as(progress)
            query = self.phase_query(torch.stack((progress, duration), dim=-1))
            attended, _ = self.phase_attention(query, memory, memory, key_padding_mask=~text_mask, need_weights=False)
            phase = (query + attended).masked_fill((dropped[:, None] | ~motion_mask)[..., None], 0)
        return memory, text_mask, global_text, phase

    def forward(self, x, time, motion_mask, condition):
        memory, text_mask, global_text, phase = condition
        positions = torch.arange(x.shape[1], device=x.device)
        features = self.position(positions) + self.time(time) + (self.start(x[:, 0]) + global_text)[:, None]
        if phase is not None:
            features = features + self.phase_input(phase)
        root_flow = self.root(x, features, memory, motion_mask, text_mask)
        clean_root = x[..., :ROOT_DIM] + (1 - time[:, None, None]) * root_flow
        clean_root = torch.cat((x[:, :1, :ROOT_DIM], clean_root[:, 1:]), dim=1)
        root = clean_root.float() * self.motion_std[:ROOT_DIM] + self.motion_mean[:ROOT_DIM]
        heading = heading_vectors(root[..., 3:ROOT_DIM], self.forward_axis)
        velocity = root[..., 1:3] / self.motion_std[1:3].mean()
        forward = (velocity * heading).sum(-1)
        lateral = velocity[..., 1] * heading[..., 0] - velocity[..., 0] * heading[..., 1]
        yaw = heading_increments(heading)
        local_root = torch.stack((clean_root[..., 0], forward, lateral, F.pad(yaw, (1, 0))), dim=-1)
        body = self.body(torch.cat((x[..., ROOT_DIM:], local_root), dim=-1),
                         features, memory, motion_mask, text_mask)
        return torch.cat((root_flow, body), dim=-1)

    def loss(self, batch, *, teacher_prob, cfg_dropout, path_weight, yaw_weight, generator=None, adversary=None):
        clean = (batch["motion"] - self.motion_mean) / self.motion_std
        mask = batch["motion_mask"]
        noise = torch.randn(clean.shape, device=clean.device, generator=generator)
        time = torch.rand(len(clean), device=clean.device, generator=generator)
        x = torch.lerp(noise, clean, time[:, None, None])
        x = torch.cat((clean[:, :1], x[:, 1:]), dim=1)
        dropped = torch.rand(len(clean), device=clean.device, generator=generator) < cfg_dropout
        condition = self.condition(batch["text"], batch["text_mask"], mask, dropped)
        phase = condition[-1]
        phase_loss = clean.new_zeros(())
        if phase is not None:
            ids = batch["phase_ids"]
            vectors = batch["phase_vectors"]
            valid = (ids >= 0) & ~dropped[:, None]
            weights = batch["phase_weights"] * valid
            scores = F.normalize(self.phase_readout(phase).float(), dim=-1) @ vectors.transpose(1, 2)
            cosine = scores.gather(-1, ids.clamp_min(0)[..., None]).squeeze(-1).float()
            phase_loss = ((1 - cosine) * weights).sum() / weights.sum().clamp_min(1)
            if teacher_prob > 0:
                use_teacher = torch.rand(len(clean), device=clean.device, generator=generator) < teacher_prob
                known = self.text_project(vectors)[torch.arange(len(clean), device=clean.device)[:, None], ids.clamp_min(0)]
                phase = torch.where((valid & use_teacher[:, None])[..., None], known, phase)
                condition = (*condition[:-1], phase)

        flow = self(x, time, mask, condition).float()
        flow_loss = masked_mean((flow[:, 1:] - (clean - noise)[:, 1:]).square(), mask[:, 1:])
        predicted = x + (1 - time[:, None, None]) * flow
        predicted = torch.cat((x[:, :1], predicted[:, 1:]), dim=1)
        root = predicted[..., :ROOT_DIM] * self.motion_std[:ROOT_DIM] + self.motion_mean[:ROOT_DIM]
        spans = batch["phase_spans"]
        short, whole = root_windows(root_increments(root, self.forward_axis, self.fps), spans, self.window)
        short_ref, whole_ref = root_windows(
            root_increments(batch["motion"][..., :ROOT_DIM], self.forward_axis, self.fps), spans, self.window,
        )
        short_error = F.smooth_l1_loss((short - short_ref) / self.window_scale, torch.zeros_like(short), reduction="none")
        whole_error = F.smooth_l1_loss((whole - whole_ref) / self.window_scale, torch.zeros_like(whole), reduction="none")
        short_mask = mask[:, self.window:]
        whole_mask = spans[..., 1] > spans[..., 0]
        path = (masked_mean(short_error[..., :2], short_mask) + masked_mean(whole_error[..., :2], whole_mask)) / 2
        yaw = (masked_mean(short_error[..., 2], short_mask) + masked_mean(whole_error[..., 2], whole_mask)) / 2
        loss = flow_loss + path_weight * path + yaw_weight * yaw + self.phase_loss_weight * phase_loss
        terms = {"flow": flow_loss, "path": path, "yaw": yaw, "phase": phase_loss}
        if adversary:
            # Frame zero is given to both stages. Score only the generated poses.
            valid = mask[:, 1:] & ((time >= .5) & (time <= .95))[:, None]
            motion = predicted[:, 1:] * self.motion_std + self.motion_mean
            extra, metrics = adversary.loss(motion, batch["motion"][:, 1:], valid)
            loss = loss + extra
            terms.update(metrics)
        return loss, terms

    @torch.no_grad()
    def sample(self, text, text_mask, initial_pose, horizon, *, steps, guidance, generator=None):
        if not 1 <= horizon <= self.max_steps or steps < 1:
            raise ValueError(f"Expected 1..{self.max_steps} motion steps and a positive sampling budget")
        batch, device = len(text), text.device
        initial = (initial_pose[:, None] - self.motion_mean) / self.motion_std
        noise = torch.randn(batch, horizon, initial.shape[-1], device=device, generator=generator)
        x = torch.cat((initial, noise), dim=1)
        guided = guidance > 1
        mask = torch.ones(batch * (2 if guided else 1), horizon + 1, dtype=torch.bool, device=device)
        dropped = torch.zeros(batch, dtype=torch.bool, device=device)
        if guided:
            text, text_mask = text.repeat(2, 1, 1), text_mask.repeat(2, 1)
            dropped = torch.cat((~dropped, dropped))
        condition = self.condition(text, text_mask, mask, dropped)
        for step in range(steps):
            time = torch.full((len(mask),), step / steps, device=device)
            flow = self(x.repeat(2, 1, 1) if guided else x, time, mask, condition)
            if guided:
                uncond, cond = flow.chunk(2)
                flow = uncond + guidance * (cond - uncond)
            x = torch.cat((initial, x[:, 1:] + flow[:, 1:] / steps), dim=1)
        return x * self.motion_std + self.motion_mean
