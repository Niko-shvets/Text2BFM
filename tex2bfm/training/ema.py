import torch
from torch import nn
from typing import Dict


class EMA:
    """Track an exponential moving average of trainable parameters."""
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self._init_from(model)

    def _init_from(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if p.requires_grad:
                # Сохраняем на том же устройстве что и параметр
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = p.detach().clone()
            else:
                # Переносим shadow на устройство параметра если расходятся
                if self.shadow[name].device != p.device:
                    self.shadow[name] = self.shadow[name].to(p.device)
                self.shadow[name].mul_(d).add_(p.detach(), alpha=(1.0 - d))

    @torch.no_grad()
    def store(self, model: nn.Module) -> None:
        self.backup = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if name in self.shadow
        }

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.data.copy_(self.shadow[name].to(p.device).data)

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in getattr(self, "backup", {}):
                p.data.copy_(self.backup[name].data)
        self.backup = {}
