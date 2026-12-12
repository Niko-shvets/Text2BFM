from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class ReferenceNormalizationStats:
    mean: np.ndarray
    std: np.ndarray
    count: int
    schema_version: str
    model_hash: str

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        if mean.ndim != 1 or std.shape != mean.shape:
            raise ValueError("normalization mean/std must be matching 1D arrays")
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("normalization stats contain NaN or Inf")
        if np.any(std <= 0.0):
            raise ValueError("normalization std must be positive")
        if self.count <= 0:
            raise ValueError("normalization count must be positive")
        if not self.schema_version or not self.model_hash:
            raise ValueError("schema_version and model_hash must be non-empty")
        object.__setattr__(self, "mean", mean.copy())
        object.__setattr__(self, "std", std.copy())

    def normalize(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[-1] != self.mean.shape[0]:
            raise ValueError(
                f"reference features must end in dimension {self.mean.shape[0]}"
            )
        return (values - self.mean) / self.std

    def denormalize(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[-1] != self.mean.shape[0]:
            raise ValueError(
                f"reference features must end in dimension {self.mean.shape[0]}"
            )
        return values * self.std + self.mean

    def save(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            mean=self.mean,
            std=self.std,
            count=np.asarray(self.count, dtype=np.int64),
            schema_version=np.asarray(self.schema_version),
            model_hash=np.asarray(self.model_hash),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceNormalizationStats":
        with np.load(Path(path), allow_pickle=False) as payload:
            return cls(
                mean=np.asarray(payload["mean"], dtype=np.float32),
                std=np.asarray(payload["std"], dtype=np.float32),
                count=int(payload["count"]),
                schema_version=str(payload["schema_version"]),
                model_hash=str(payload["model_hash"]),
            )


class RunningReferenceStats:
    """Streaming Welford statistics for continuous R_gen features only."""

    def __init__(self, feature_dim: int) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.feature_dim = int(feature_dim)
        self.count = 0
        self.mean = np.zeros(self.feature_dim, dtype=np.float64)
        self.m2 = np.zeros(self.feature_dim, dtype=np.float64)

    def update(
        self,
        values: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != self.feature_dim:
            raise ValueError(
                f"reference features must end in dimension {self.feature_dim}"
            )
        values = values.reshape(-1, self.feature_dim)
        if mask is not None:
            mask = np.asarray(mask, dtype=np.bool_).reshape(-1)
            if mask.shape[0] != values.shape[0]:
                raise ValueError("mask length does not match reference frames")
            values = values[mask]
        if not values.size:
            return
        if not np.isfinite(values).all():
            raise ValueError("normalization input contains NaN or Inf")

        batch_count = values.shape[0]
        batch_mean = values.mean(axis=0)
        batch_m2 = np.sum((values - batch_mean) ** 2, axis=0)
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * (batch_count / total)
        self.m2 += batch_m2 + delta * delta * self.count * batch_count / total
        self.count = total

    def finalize(
        self,
        schema_version: str,
        model_hash: str,
        epsilon: float = 1e-6,
    ) -> ReferenceNormalizationStats:
        if self.count < 2:
            raise RuntimeError("at least two reference frames are required")
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        variance = self.m2 / self.count
        std = np.maximum(np.sqrt(variance), epsilon)
        return ReferenceNormalizationStats(
            mean=self.mean.astype(np.float32),
            std=std.astype(np.float32),
            count=self.count,
            schema_version=schema_version,
            model_hash=model_hash,
        )
