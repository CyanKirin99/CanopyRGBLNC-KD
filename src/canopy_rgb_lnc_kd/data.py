"""Sample-level pairing and labeled-first minibatches."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

from .preprocessing import Patches, SpectralNormalizer, load_rgb


@dataclass(frozen=True)
class Sample:
    """Use None for a withheld LNC value. Match views by sample ID before construction."""

    sample_id: str
    canopy_rgb: str | Path
    lnc: float | None = None
    leaf_rgb: str | Path | None = None
    canopy_hsi: Patches | None = None
    leaf_hsi: Patches | None = None


class PairedDataset(Dataset):
    """One partition. Optional views must be present consistently across its rows."""

    def __init__(
        self,
        samples: Sequence[Sample],
        *,
        canopy_norm: SpectralNormalizer | None = None,
        leaf_norm: SpectralNormalizer | None = None,
    ):
        self.samples = tuple(samples)
        ids = [s.sample_id for s in self.samples]
        if not ids or not all(ids) or len(ids) != len(set(ids)):
            raise ValueError("Provide at least one sample with unique, nonempty IDs.")
        if any(s.lnc is not None and not math.isfinite(s.lnc) for s in self.samples):
            raise ValueError("Withhold labels using None.")
        for attr in ("leaf_rgb", "canopy_hsi", "leaf_hsi"):
            if len({getattr(s, attr) is None for s in self.samples}) > 1:
                raise ValueError(f"Inconsistent availability of {attr}.")
        self.norms = {}
        for scale, norm in (("canopy", canopy_norm), ("leaf", leaf_norm)):
            key = scale + "_hsi"
            if getattr(self.samples[0], key) is not None:
                if norm is None or norm.scale != scale:
                    raise ValueError(f"Supply a fitted {scale} normalizer.")
                if any(getattr(s, key).scale != scale for s in self.samples):
                    raise ValueError(f"Incorrect scale in {key}.")
                self.norms[key] = norm

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        item = {
            "sample_id": sample.sample_id,
            "canopy_rgb": load_rgb(sample.canopy_rgb),
            "labeled": sample.lnc is not None,
            "lnc": torch.tensor(float("nan") if sample.lnc is None else sample.lnc, dtype=torch.float32),
        }
        if sample.leaf_rgb is not None:
            item["leaf_rgb"] = load_rgb(sample.leaf_rgb)
        for key, norm in self.norms.items():
            item[key] = norm.transform(getattr(sample, key))
        return item


class MixedBatchSampler(Sampler[list[int]]):
    """Visit every fitting sample once per pass with labeled rows first per batch."""

    def __init__(self, dataset: PairedDataset, batch_size: int = 128, seed: int = 42):
        if batch_size < 3:
            raise ValueError("A mixed batch needs at least three samples.")
        self.labeled = [i for i, s in enumerate(dataset.samples) if s.lnc is not None]
        self.unlabeled = [i for i, s in enumerate(dataset.samples) if s.lnc is None]
        self.generators = [torch.Generator().manual_seed(seed) for _ in range(2)]
        total = len(dataset)
        ends = [*range(batch_size, total, batch_size), total]
        if len(ends) > 1 and total - ends[-2] < 16:
            previous = ends[-3] if len(ends) > 2 else 0
            ends[-2] = (previous + total) // 2
        self.slices = []
        for start, end in zip([0, *ends[:-1]], ends):
            lo, hi = (v * len(self.labeled) // total for v in (start, end))
            if hi == lo or end - start - (hi - lo) < 2:
                raise ValueError("Increase batch size to fit one labeled and two unlabeled rows per batch.")
            self.slices.append((slice(lo, hi), slice(start - lo, end - hi)))

    def __len__(self) -> int:
        return len(self.slices)

    def __iter__(self) -> Iterator[list[int]]:
        labeled, unlabeled = (
            [indices[i] for i in torch.randperm(len(indices), generator=rng).tolist()]
            for indices, rng in zip((self.labeled, self.unlabeled), self.generators)
        )
        for left, right in self.slices:
            yield labeled[left] + unlabeled[right]
