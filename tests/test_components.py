"""Offline CPU checks with synthetic samples only."""

from dataclasses import replace

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from canopy_rgb_lnc_kd.data import MixedBatchSampler, PairedDataset, Sample
from canopy_rgb_lnc_kd.losses import calibrate_weight, pair_distances, student_loss
from canopy_rgb_lnc_kd.models import HSIRegressor, RGBRegressor
from canopy_rgb_lnc_kd.preprocessing import SpectralNormalizer, extract_patches, load_rgb


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def patches():
    cube = np.zeros((512, 512, 204), dtype=np.float32)
    cube[:8, :8, 120] = 0.5
    cube[:4, :8, 0] = 1.0
    cube[:8, 64:72, 120] = 0.4
    cube[:8, 128:136, 120] = 0.75
    cube[0, 128, 42] = np.nan
    cube[1, 128, 1] = 1.21
    cube[:8, 192:200, 120] = 0.25
    return tuple(extract_patches(cube, scale=s) for s in ("canopy", "leaf"))


def test_red_edge_and_cover(patches):
    canopy, leaf = patches
    assert canopy.valid.sum() == 2 and leaf.valid.sum() == 1
    assert canopy.valid[0, :4].tolist() == [True, True, False, False]
    assert leaf.valid[0, 0]
    assert canopy.cover[0, 0, 0, 0] == 64 / 256
    assert canopy.cover[0, 2, 0, 0] == 62 / 256
    assert canopy.mean[0, 0, 0] == canopy.std[0, 0, 0] == 0.5


def test_normalization_uses_only_valid_profiles(patches):
    canopy, leaf = patches
    norm = SpectralNormalizer.fit([canopy])
    assert norm.center[:, 0].tolist() == [0.25, 0.25]
    assert norm.divisor[0, 1] == np.float32(1e-6)
    assert norm.transform(canopy)["mean_spectrum"][0, :2, 0].tolist() == [1.0, -1.0]
    with pytest.raises(ValueError):
        norm.transform(leaf)
    with pytest.raises(ValueError):
        SpectralNormalizer.fit([canopy, leaf])


def test_paired_views_and_masking(tmp_path, patches):
    path = tmp_path / "frame.png"
    Image.new("RGB", (645, 645), (255, 0, 0)).save(path)
    assert load_rgb(path)[:, 0, 0].tolist() == [1, -1, -1]
    canopy, leaf = patches
    row = Sample("a", path, 2.0, path, canopy, leaf)
    rows = [replace(row, sample_id=k, lnc=None) for k in ("b", "c")] + [row]
    data = PairedDataset(
        rows, canopy_norm=SpectralNormalizer.fit([canopy]), leaf_norm=SpectralNormalizer.fit([leaf])
    )
    batch = next(iter(DataLoader(data, batch_sampler=MixedBatchSampler(data))))
    assert batch["sample_id"][0] == "a"
    assert batch["labeled"].tolist() == [True, False, False]
    assert batch["lnc"][0] == 2 and batch["lnc"][1:].isnan().all()
    assert batch["leaf_rgb"].shape == batch["canopy_rgb"].shape == (3, 3, 224, 224)
    assert batch["leaf_hsi"]["valid_patch"].sum() == 3
    inputs = batch["canopy_hsi"]
    model = HSIRegressor().eval()
    with torch.no_grad():
        prediction, features = model(**inputs, return_features=True)
        assert prediction.shape == (3,) and features.shape == (3, 256)
        inputs["mean_spectrum"][~inputs["valid_patch"]] = 10
        torch.testing.assert_close(model(**inputs), prediction)
        inputs["valid_patch"][0] = False
        with pytest.raises(ValueError):
            model(**inputs)


def test_sample_identity_and_batches():
    rows = [Sample(str(i), "unused", 1.0 if i % 4 == 0 else None) for i in range(260)]
    with pytest.raises(ValueError):
        PairedDataset([rows[0], rows[0]])
    data = PairedDataset(rows)
    batches = list(MixedBatchSampler(data))
    assert batches == list(MixedBatchSampler(data))
    assert sorted(i for batch in batches for i in batch) == list(range(260))
    assert [len(b) for b in batches] == [128, 66, 66]
    for batch in batches:
        flags = [rows[i].lnc is not None for i in batch]
        assert flags == sorted(flags, reverse=True)
        assert flags.count(True) >= 1 and flags.count(False) >= 2


def test_rgb_features_and_freezing():
    model = RGBRegressor().eval()
    model.freeze_backbone()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    model.unfreeze_last_blocks()
    assert all(p.requires_grad for p in model.head.parameters())
    assert all(p.requires_grad for p in model.backbone.norm.parameters())
    for i, block in enumerate(model.backbone.blocks):
        assert all(p.requires_grad == (i >= 10) for p in block.parameters())
    with torch.no_grad():
        p, z = model(torch.ones(1, 3, 224, 224), return_features=True)
        assert p.shape == (1,) and z.shape == (1, 384)
        torch.testing.assert_close(p, model.head[2](z).flatten())


def test_prediction_distance_and_mixed_teachers():
    p = torch.tensor([3., 1., 4.], requires_grad=True)
    z = torch.tensor([[1., 2.], [0., 2.], [3., 0.]], requires_grad=True)
    labels = torch.tensor([1.])
    q = torch.tensor([3., 4.], requires_grad=True)
    t = torch.tensor([[1., 0., 0.], [1., 0., 0.]], requires_grad=True)
    weight = calibrate_weight(p[:1], labels, z[1:], t)
    assert weight == pytest.approx(0.2)
    assert student_loss(p, z, labels).item() == 4
    assert student_loss(p, z, labels, teacher_prediction=q).item() == 5
    distance = dict(teacher_features=t, distance_weight=weight)
    assert student_loss(p, z, labels, **distance).item() == pytest.approx(4.4)
    loss = student_loss(p, z, labels, teacher_prediction=q, **distance)
    assert loss.item() == pytest.approx(5.4)
    loss.backward()
    assert q.grad is None and t.grad is None
    assert p.grad.tolist() == [4., -1., 0.]
    assert z.grad[0].abs().sum() == 0 and z.grad[1:].abs().sum() > 0
    assert pair_distances(z).numel() == 3


def test_invalid_supervision():
    p, z, y = torch.ones(3), torch.eye(3), torch.zeros(1)
    with pytest.raises(ValueError):
        calibrate_weight(p[:1], y, z[1:], z[1:])
    with pytest.raises(ValueError):
        student_loss(p, z, y, teacher_prediction=p[1:, None])
    with pytest.raises(ValueError):
        student_loss(p, z, y, teacher_features=z[1:])
    with pytest.raises(ValueError):
        pair_distances(z[:1])
