"""SubCenterArcFace loss with focal modulation for Jaguar Re-ID."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    """
    SubCenterArcFace with focal modulation.

    Args:
        in_features: embedding dimension (512)
        out_features: number of classes (31)
        scale: logit scale factor (64)
        margin: angular margin in radians (~0.5 = 28.6 degrees)
        sub_centers: number of sub-centers per class (3)
        focal_gamma: focal loss gamma (2.0), set 0 to disable
    """

    def __init__(
        self,
        in_features=512,
        out_features=31,
        scale=64.0,
        margin=0.5,
        sub_centers=3,
        focal_gamma=2.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = scale
        self.margin = margin
        self.sub_centers = sub_centers
        self.focal_gamma = focal_gamma

        # Weight: (out_features * sub_centers, in_features)
        self.weight = nn.Parameter(
            torch.FloatTensor(out_features * sub_centers, in_features)
        )
        nn.init.xavier_uniform_(self.weight)

        # Precompute margin terms
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        # Normalize weights and embeddings
        normed_weight = F.normalize(self.weight, p=2, dim=1)
        normed_embeddings = F.normalize(embeddings, p=2, dim=1)

        # Cosine similarity: (batch, out_features * sub_centers)
        cosine_all = F.linear(normed_embeddings, normed_weight)

        # Reshape to (batch, out_features, sub_centers) and take max
        cosine_all = cosine_all.view(-1, self.out_features, self.sub_centers)
        cosine = cosine_all.max(dim=2).values  # (batch, out_features)

        # ArcFace margin for target class
        sine = torch.sqrt(1.0 - cosine.pow(2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot target
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)

        # Apply margin only to target class
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale

        # Cross-entropy with optional focal modulation
        if self.focal_gamma > 0:
            loss = self._focal_loss(logits, labels)
        else:
            loss = F.cross_entropy(logits, labels)

        return loss

    def _focal_loss(self, logits, labels):
        """Cross-entropy with focal modulation."""
        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = (1.0 - pt) ** self.focal_gamma
        return (focal_weight * ce_loss).mean()
