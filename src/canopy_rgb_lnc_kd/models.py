"""Image regressors. Both expose features immediately after head normalization."""

import timm
import torch
from torch import Tensor, nn


class RGBRegressor(nn.Module):
    """Canopy student, supervised baseline or leaf RGB teacher."""

    def __init__(self, *, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch16_224.augreg_in21k_ft_in1k",
            pretrained=pretrained,
            pretrained_cfg_overlay={"hf_hub_id": None},
            num_classes=0,
        )
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.1), nn.Linear(384, 1))

    def freeze_backbone(self) -> None:
        self.backbone.requires_grad_(False)
        self.head.requires_grad_(True)

    def unfreeze_last_blocks(self) -> None:
        """Switch from head-only fitting to the paper's fine-tuning phase."""
        self.freeze_backbone()
        self.backbone.blocks[-2:].requires_grad_(True)
        self.backbone.norm.requires_grad_(True)

    def forward(self, image: Tensor, *, return_features: bool = False):
        features = self.head[0](self.backbone(image))
        prediction = self.head[2](self.head[1](features)).squeeze(-1)
        return (prediction, features) if return_features else prediction


class HSIRegressor(nn.Module):
    """Canopy or leaf HSI teacher. Inputs have an 8 x 8 patch grid."""

    def __init__(self):
        super().__init__()
        self.mean_encoder = nn.Sequential(nn.Linear(204, 128), nn.GELU())
        self.std_encoder = nn.Sequential(nn.Linear(204, 64), nn.GELU())
        self.roi_encoder = nn.Sequential(nn.Linear(16, 64), nn.GELU())
        self.token_norm = nn.LayerNorm(256)
        self.position = nn.Parameter(torch.zeros(1, 64, 256))
        block = nn.TransformerEncoderLayer(
            d_model=256, nhead=4, dim_feedforward=512, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=4, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 1))

    def forward(
        self,
        mean_spectrum: Tensor,
        std_spectrum: Tensor,
        roi_map_4x4: Tensor,
        valid_patch: Tensor,
        *,
        return_features: bool = False,
    ):
        n = mean_spectrum.shape[0]
        valid = valid_patch.reshape(n, 64).bool()
        if not valid.any(dim=1).all():
            raise ValueError("Each HSI sample needs at least one valid patch.")
        branches = (
            self.mean_encoder(mean_spectrum.reshape(n, 64, 204)),
            self.std_encoder(std_spectrum.reshape(n, 64, 204)),
            self.roi_encoder(roi_map_4x4.reshape(n, 64, 16)),
        )
        tokens = self.token_norm(torch.cat(branches, dim=-1)) + self.position
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        mask = valid.unsqueeze(-1)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1)
        features = self.head[0](pooled)
        prediction = self.head[1](features).squeeze(-1)
        return (prediction, features) if return_features else prediction
