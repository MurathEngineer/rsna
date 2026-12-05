"""Transfer Learning + CBAM Dikkat + ROI Box Pooling + 1.58-Bit Ternary Hibrit CV Mimarisi.

Birleştirilen prensipler:
- Doç. Dr. Ali Furkan Kamanlı (BMM 517): Pretrained ResNet/EfficientNet, CBAM/CPAM Dikkat,
  Weighted BCE / Focal Loss, AdamW + Cosine Annealing + Weight Decay.
- Kullanıcının V31–V52 İmzası: BitLinear158 ({-1, 0, +1} Ternary) + FP32 Ultra Dual Head.
- RSNA 1. Sıra (Team Kangaroo): In-Box Attention Pooling + EMA ağırlık takibi.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Kanal + Uzamsal Dikkat)."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_pool = x.mean(dim=(2, 3))
        max_pool = x.amax(dim=(2, 3))
        ch_att = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool)).view(b, c, 1, 1)
        x = x * ch_att

        avg_sp = x.mean(dim=1, keepdim=True)
        max_sp = x.amax(dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial(torch.cat([avg_sp, max_sp], dim=1)))
        return x * sp_att


class BitLinear158(nn.Module):
    """V31–V52 1.58-Bit Ternary ({-1, 0, +1}) AbsMean + Straight-Through Estimator (STE) katmanı."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        # AbsMean 1.58-bit ternary ağırlık kuantizasyonu (STE ile gradyan akışı)
        scale = self.weight.abs().mean().clamp(min=1e-5)
        w_q = torch.clamp(torch.round(self.weight / scale), -1.0, 1.0) * scale
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x_norm, w_ste, self.bias)


class ROIBoxAttentionPooling(nn.Module):
    """RSNA 1. Sıra tarzı In-Box Spatial Attention Pooling (her patoloji için öğrenilebilir uzamsal odak)."""

    def __init__(self, in_channels: int, num_classes: int = 12) -> None:
        super().__init__()
        # Zero-initialized 1x1 conv -> başlangıçta düz ortalama havuzlama gibi kararlı başlar
        self.attn_conv = nn.Conv2d(in_channels, num_classes, kernel_size=1, bias=True)
        nn.init.zeros_(self.attn_conv.weight)
        nn.init.zeros_(self.attn_conv.bias)

    def forward(self, feat_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # feat_map: (B, C, H, W)
        b, c, h, w = feat_map.shape
        scores = self.attn_conv(feat_map)  # (B, K, H, W)
        weights = torch.softmax(scores.view(b, scores.shape[1], -1), dim=-1)  # (B, K, H*W)
        flat_feat = feat_map.view(b, c, -1)  # (B, C, H*W)
        # Her patoloji k için ağırlıklı uzamsal özellik: (B, K, C)
        pooled = torch.einsum("bkn,bcn->bkc", weights, flat_feat)
        global_feat = feat_map.mean(dim=(2, 3))  # (B, C)
        return global_feat, pooled


class DualCoreClassifierHead(nn.Module):
    """FP32 Ultra Başlık + BitLinear158 Ternary Başlık hibrit füzyonu (V36–V56)."""

    def __init__(self, in_dim: int, num_classes: int = 12, hidden: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.fp32_head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, num_classes),
        )
        self.ternary_head = nn.Sequential(
            BitLinear158(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            BitLinear158(hidden, num_classes),
        )
        # Her sınıf için öğrenilebilir FP32 vs Ternary denge kapısı
        self.alpha_logit = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_fp32 = self.fp32_head(x)
        z_tern = self.ternary_head(x)
        gate = torch.sigmoid(self.alpha_logit).unsqueeze(0)
        logits = gate * z_fp32 + (1.0 - gate) * z_tern
        return {"logits": logits, "fp32_logits": z_fp32, "ternary_logits": z_tern, "gate": gate}


class KneeCVHybridNet(nn.Module):
    """Tam Uçtan Uca Bilgisayarlı Görü Modeli: Pretrained Backbone + CBAM + ROI Pooling + DualCore Head."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        num_classes: int = 12,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.features, self.out_channels = self._build_backbone(backbone_name, pretrained)
        self.cbam = CBAMBlock(self.out_channels)
        self.roi_pool = ROIBoxAttentionPooling(self.out_channels, num_classes=num_classes)
        self.dual_head = DualCoreClassifierHead(self.out_channels, num_classes=num_classes)
        # Patolojiye özel ROI ince-ayar lineer projeksiyonu
        self.roi_class_proj = nn.Parameter(torch.zeros(num_classes, self.out_channels))
        nn.init.normal_(self.roi_class_proj, std=0.02)

    @staticmethod
    def _build_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
        name = name.lower()
        try:
            if name == "resnet18":
                weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
                m = tvm.resnet18(weights=weights)
                feats = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
                return feats, 512
            if name == "convnext_tiny":
                weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
                m = tvm.convnext_tiny(weights=weights)
                return m.features, 768
            # Varsayılan: EfficientNet-B0 (BMM 517 + V52 standart, 4 GB VRAM dostu)
            weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            m = tvm.efficientnet_b0(weights=weights)
            return m.features, 1280
        except Exception:
            # İnternetsiz ortamda otomatik weights=None güvenli fallback
            m = tvm.efficientnet_b0(weights=None)
            return m.features, 1280

    def get_gradcam_target_layer(self) -> nn.Module:
        """Grad-CAM kancası için omurganın son uzamsal evrişim katmanını döndürür."""
        return self.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        fmap = self.cbam(fmap)
        global_feat, roi_feats = self.roi_pool(fmap)
        out = self.dual_head(global_feat)
        # ROI uzamsal katkısı (küçük kalıntı olarak)
        roi_delta = (roi_feats * self.roi_class_proj.unsqueeze(0)).sum(dim=-1)
        return out["logits"] + 0.25 * roi_delta

    def forward_detailed(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        fmap_raw = self.features(x)
        fmap = self.cbam(fmap_raw)
        global_feat, roi_feats = self.roi_pool(fmap)
        out = self.dual_head(global_feat)
        roi_delta = (roi_feats * self.roi_class_proj.unsqueeze(0)).sum(dim=-1)
        out["logits"] = out["logits"] + 0.25 * roi_delta
        out["embedding"] = fmap_raw.mean(dim=(2, 3))
        return out


class FocalBCELoss(nn.Module):
    """Sınıf dengesizliği için Focal + Pozitif Ağırlıklı BCE Kaybı (BMM 517 Prensibi)."""

    def __init__(self, gamma: float = 1.5, pos_weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_factor = (1.0 - pt).clamp(min=1e-4) ** self.gamma
        return (focal_factor * bce).mean()


class ModelEMA:
    """RSNA 1. Sıra Exponential Moving Average (EMA) kararlılık koruyucusu."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.data.mul_(d).add_(mp.data, alpha=1.0 - d)
