"""Full-frame RGB and red-edge HSI preprocessing (Supplementary Table S9)."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
import torch

Scale = Literal["canopy", "leaf"]


def load_rgb(path: str | Path) -> torch.Tensor:
    """Return a contiguous float32 image [3, 224, 224] in [-1, 1]."""
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy((pixels - 0.5) / 0.5).permute(2, 0, 1).contiguous()


@dataclass(frozen=True)
class Patches:
    scale: Scale
    mean: np.ndarray
    std: np.ndarray
    cover: np.ndarray
    valid: np.ndarray


def extract_patches(cube: np.ndarray, *, scale: Scale) -> Patches:
    """Convert [512, 512, 204] reflectance in the study band order into 64 patches."""
    if scale not in ("leaf", "canopy"):
        raise ValueError("Expected 'leaf' or 'canopy'.")
    if cube.shape != (512, 512, 204):
        raise ValueError("Expected a 512 x 512 reflectance image with 204 bands.")
    # Study bands 96 and 120 (zero-based) correspond to 678.71 and 750.54 nm.
    threshold = 0.45 if scale == "leaf" else 0.25
    mean = np.zeros((8, 8, 204), dtype=np.float32)
    std = np.zeros_like(mean)
    cover = np.zeros((8, 8, 4, 4), dtype=np.float32)
    valid = np.zeros((8, 8), dtype=bool)
    for i, j in np.ndindex(8, 8):
        y, x = 64 * i, 64 * j
        block = np.asarray(cube[y:y + 64, x:x + 64], dtype=np.float32)
        mask = np.isfinite(block).all(axis=-1)
        mask &= ((block >= 0) & (block <= 1.2)).all(axis=-1)
        with np.errstate(invalid="ignore"):
            mask &= block[..., 120] - block[..., 96] > threshold
        cover[i, j] = mask.reshape(4, 16, 4, 16).mean(axis=(1, 3))
        pixels = block[mask]
        valid[i, j] = len(pixels) >= 64
        if len(pixels):
            mean[i, j] = pixels.mean(axis=0)
            std[i, j] = pixels.std(axis=0, ddof=0)
    if not valid.any():
        raise ValueError("No patch contains at least 64 vegetation pixels.")
    return Patches(scale, mean, std, cover, valid)


@dataclass(frozen=True)
class SpectralNormalizer:
    """Separate per-band parameters for patch means and standard deviations."""

    scale: Scale
    center: np.ndarray
    divisor: np.ndarray

    @classmethod
    def fit(cls, labeled_patches: Iterable[Patches]) -> "SpectralNormalizer":
        """Pass only labeled fitting observations from one scale and one split."""
        samples = list(labeled_patches)
        if not samples or len({p.scale for p in samples}) != 1:
            raise ValueError("Fit one normalizer per scale on nonempty labeled data.")
        profiles = []
        for field in ("mean", "std"):
            values = np.concatenate([getattr(p, field)[p.valid] for p in samples])
            if not len(values) or not np.isfinite(values).all():
                raise ValueError("Expected finite profiles from valid patches.")
            profiles.append((values.mean(axis=0), values.std(axis=0, ddof=0)))
        center, spread = (np.stack(v) for v in zip(*profiles))
        return cls(samples[0].scale, center, np.maximum(spread, np.float32(1e-6)))

    def transform(self, patches: Patches) -> dict[str, torch.Tensor]:
        """Return keyword inputs for HSIRegressor, without a batch dimension."""
        if patches.scale != self.scale:
            raise ValueError("The fitted scale and HSI sample scale differ.")
        return {
            "mean_spectrum": torch.from_numpy((patches.mean - self.center[0]) / self.divisor[0]),
            "std_spectrum": torch.from_numpy((patches.std - self.center[1]) / self.divisor[1]),
            "roi_map_4x4": torch.from_numpy(patches.cover),
            "valid_patch": torch.from_numpy(patches.valid),
        }
