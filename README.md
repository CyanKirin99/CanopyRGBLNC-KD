# CanopyRGBLNC-KD

PyTorch components for *Estimating leaf nitrogen concentration from canopy RGB images via cross-scale and cross-modal knowledge distillation*.

The student estimates leaf nitrogen concentration (LNC) from a single canopy RGB image. During fitting, a teacher can supply a scalar LNC prediction, distances between samples in feature space, or both. The two signals can come from different teachers. Only the canopy RGB model is needed at inference.

| Paper symbol | Observation | Regressor | Feature width |
| --- | --- | --- | ---: |
| C and distilled students | Canopy RGB | `RGBRegressor` | 384 |
| L | Leaf RGB | `RGBRegressor` | 384 |
| H | Canopy hyperspectral image (HSI) | `HSIRegressor` | 256 |
| X | Leaf HSI | `HSIRegressor` | 256 |

Each row uses a separately fitted model. In a two-letter student name, the first letter selects the prediction teacher and the second selects the distance teacher.

## Installation

Use Python 3.11 or later in a virtual environment. From the repository root, run

```sh
python -m pip install ".[test]"
python -m pytest -q
```

Tests use synthetic inputs and random initialization on CPU. The package does not download weights on import. The paper used the ImageNet-pretrained ViT-S/16 backbone `vit_small_patch16_224.augreg_in21k_ft_in1k`. Pass `pretrained=True` to request those weights through timm. A fitted LNC head is still required for meaningful estimates.

## Paired rice example

Observation 118 is the rice sample shown in Figures 2 and 3. The canopy and leaf views were acquired on the same day. The images are paired at the sample level.

| Canopy RGB | Leaf RGB |
| :---: | :---: |
| <img src="examples/118/canopy.png" width="300" alt="Rice canopy"> | <img src="examples/118/leaf.png" width="300" alt="Detached rice leaves"> |

From the repository root, check both RGB inputs without downloading weights.

```python
from canopy_rgb_lnc_kd.preprocessing import load_rgb

canopy = load_rgb("examples/118/canopy.png")
leaf = load_rgb("examples/118/leaf.png")
assert canopy.shape == leaf.shape == (3, 224, 224)
```

These two original RGB frames are the only study files distributed here. The example includes neither an LNC measurement nor hyperspectral data.

## Canopy RGB inference interface

```python
import torch
from canopy_rgb_lnc_kd.models import RGBRegressor
from canopy_rgb_lnc_kd.preprocessing import load_rgb

student = RGBRegressor()
student.load_state_dict(torch.load("student.pt", map_location="cpu", weights_only=True))
student.eval()
with torch.inference_mode():
    lnc = student(load_rgb("examples/118/canopy.png").unsqueeze(0))
```

Supply a full fitted model state dictionary. Replace the example path to use another image. The output has shape `[batch]` in the units of the fitted labels. The study used LNC as a percentage of dry mass. RGB processing preserves the full frame, resizes the square image from 645 × 645 to 224 × 224 by bicubic interpolation, and scales each channel to [−1, 1].

## Preparing paired inputs

Match observations by sample ID. The views need no pixel-level registration. Split by plot before preparing labels. Keep the validation and test sets outside all fitting and calibration calls.

[Preprocessing](src/canopy_rgb_lnc_kd/preprocessing.py) takes calibrated reflectance arrays in height, width, band order. For a headerless, little-endian float32 BIL file with the study dimensions, the corresponding array view is

```python
import numpy as np
from canopy_rgb_lnc_kd.preprocessing import extract_patches

bil = np.memmap("canopy.dat", dtype="<f4", mode="r", shape=(512, 204, 512))
patches = extract_patches(bil.transpose(0, 2, 1), scale="canopy")
```

Check the header, reflectance units and wavelength order first. The 204 bands span approximately 397–1004 nm. Zero-based bands 96 and 120 must correspond to 678.71 and 750.54 nm. Resample other sensors to the study grid before using the fixed indices.

- All bands of a pixel must be finite and within [0, 1.2]. The longer-wavelength reflectance minus the shorter must exceed 0.25 for canopy or 0.45 for leaf.
- Each of the 8 × 8 patches contains 64 × 64 pixels. At least 64 vegetation pixels make a patch valid. A sample with no valid patches raises an error.
- Each patch contributes two 204-band profiles (mean and population SD) and a 4 × 4 vegetation cover map. Only valid patches from labeled fitting samples determine the per-band normalization for each profile. The divisor has a floor of 10⁻⁶. Cover fractions remain unscaled.

[Sample and PairedDataset](src/canopy_rgb_lnc_kd/data.py) keep modalities together. Use `lnc=None` for withheld labels. Here `rows` is a sequence of `Sample` objects for a single fitting pool with canopy HSI. Supply a separate `leaf_norm` when including leaf HSI.

```python
from torch.utils.data import DataLoader
from canopy_rgb_lnc_kd.data import MixedBatchSampler, PairedDataset, Sample
from canopy_rgb_lnc_kd.preprocessing import SpectralNormalizer

# Example record for the array above, with an illustrative label
row = Sample("sample-001", "your_canopy.png", lnc=2.0, canopy_hsi=patches)

def mixed_loader(rows):
    norm = SpectralNormalizer.fit(r.canopy_hsi for r in rows if r.lnc is not None)
    data = PairedDataset(rows, canopy_norm=norm)
    return DataLoader(data, batch_sampler=MixedBatchSampler(data))
```

Reuse each fitted normalizer unchanged for other partitions of the same split. The mixed sampler visits every fitting sample once per pass and puts labeled rows first within each batch. It requires at least one labeled and two unlabeled rows per batch. Withheld LNC values collate to NaN. Select observed targets using `batch["lnc"][batch["labeled"]]`.

## Distillation objective

[Models](src/canopy_rgb_lnc_kd/models.py) return `(prediction, features)` with `return_features=True`. RGB features follow the regression head's layer normalization, before dropout. HSI features follow masked mean pooling and layer normalization. For RGB head-only fitting use `freeze_backbone()`. For the second phase use `unfreeze_last_blocks()` to enable the last two transformer blocks and final backbone normalization.

[Losses](src/canopy_rgb_lnc_kd/losses.py) implement Eq. (1). The supervised term is the labeled MSE. The prediction term is 0.5 times the unlabeled prediction MSE. The distance term compares Euclidean distances over all unordered pairs of L2-normalized unlabeled feature vectors. Student and teacher feature widths may differ.

Compute the distance weight once per fit, labeling fraction and distance teacher. Use the initialized student and frozen teacher in evaluation mode over **all** fitting samples. Keep unlabeled rows in matching order.

```python
from canopy_rgb_lnc_kd.losses import calibrate_weight, student_loss

weight = calibrate_weight(
    initial_labeled_predictions, fitting_labels,
    initial_unlabeled_features, teacher_unlabeled_features,
)
```

The initial weighted distance loss equals 10% of the supervised loss. Reuse the weight when changing only the prediction teacher. For a mixed batch, the following example uses leaf RGB predictions and canopy HSI distances (LH). Use a batch from `mixed_loader(rows)` with the optional `leaf_rgb` path supplied for every sample. The student processes every row. Both fitted teachers see only the unlabeled suffix.

```python
import torch

labeled = batch["labeled"]
p, z = student(batch["canopy_rgb"], return_features=True)
with torch.no_grad():
    q = leaf_rgb_teacher.eval()(batch["leaf_rgb"][~labeled])
    hsi = {k: v[~labeled] for k, v in batch["canopy_hsi"].items()}
    _, t = canopy_hsi_teacher.eval()(**hsi, return_features=True)

loss = student_loss(
    p, z, batch["lnc"][labeled],
    teacher_prediction=q, teacher_features=t, distance_weight=weight,
)
```

Omit `teacher_prediction` for distance-only supervision. Omit both `teacher_features` and `distance_weight` for prediction-only supervision. Omit all three for supervised MSE.

## Scope

This repository provides the method components and synthetic tests. Examples illustrate interfaces and assume user-supplied observations, fitted models or tensors. The remaining study data, fitted weights, experiment runners, statistical analyses and figure-generation code are excluded. See Supplementary Tables S9 and S10 for preprocessing and model settings.

## License

The code and documentation are available under the [MIT License](LICENSE).
