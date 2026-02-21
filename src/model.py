"""MegaDescriptor backbone + embedding head for Jaguar Re-ID."""

import torch
import torch.nn as nn
import timm


class JaguarReIDModel(nn.Module):
    """
    MegaDescriptor-L-384 backbone with embedding head.

    Architecture:
        Swin-Large (384x384) → 1536-dim features
        → BatchNorm → Dropout → Linear(1536, 512) → BatchNorm
        → L2-normalized 512-dim embedding
    """

    def __init__(
        self,
        model_name="hf-hub:BVRA/MegaDescriptor-L-384",
        embed_dim=512,
        dropout=0.3,
        pretrained=True,
        use_grad_checkpoint=True,
    ):
        super().__init__()

        # Load backbone
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0,
        )
        backbone_dim = self.backbone.num_features

        # Enable gradient checkpointing for VRAM savings
        if use_grad_checkpoint and hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(enable=True)

        # Embedding head
        self.head = nn.Sequential(
            nn.BatchNorm1d(backbone_dim),
            nn.Dropout(dropout),
            nn.Linear(backbone_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.head(features)
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings


def build_model(cfg=None, use_fallback=False):
    """Build model with config defaults or fallback for low VRAM."""
    from src.config import (
        MODEL_NAME, FALLBACK_MODEL, EMBED_DIM, DROPOUT, DEVICE,
    )

    model_name = FALLBACK_MODEL if use_fallback else MODEL_NAME
    model = JaguarReIDModel(
        model_name=model_name,
        embed_dim=EMBED_DIM,
        dropout=DROPOUT,
        pretrained=True,
        use_grad_checkpoint=True,
    )
    return model.to(DEVICE)
