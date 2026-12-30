"""Açıklanabilir Yapay Zekâ (XAI) — Grad-CAM Isı Haritası & Klinik Sağlamlık Testi.

Doç. Dr. Ali Furkan Kamanlı'nın BMM 517 dersinde vurguladığı üzere, derin öğrenme
modellerinin "kara kutu" olmaktan çıkıp doktorların güvenebileceği klinik kanıt
üretmesi ve kısayol öğrenmeyi (shortcut learning) yakalaması için Grad-CAM zorunludur.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class GradCAMResult:
    target_class_idx: int
    target_class_name: str
    probability: float
    heatmap_u8: np.ndarray  # (H, W) 0..255
    overlay_rgb: np.ndarray  # (H, W, 3) uint8
    peak_xy_norm: Tuple[float, float]  # (0..1, 0..1)
    center_focus_score: float  # 0..1 (yüksekse model diz anatomisine odaklandı)
    sanity_status: str  # PASS | WARNING_DIFFUSE_FOCUS | WARNING_EDGE_FOCUS

    def to_base64_png(self) -> str:
        buf = io.BytesIO()
        Image.fromarray(self.overlay_rgb).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def center_focus_check(cam: np.ndarray, has_positive_evidence: bool = True) -> Tuple[float, str]:
    """Isının merkez kutudaki payını, kutunun alan payıyla karşılaştırır.

    Merkez kutu (%15-%85) görüntünün yaklaşık %49'unu kaplar, yani dümdüz bir harita da 0.49 alır.
    Bu yüzden sabit bir eşik yerine orana bakılır: 1.0 = rastgele düzey.
    """
    h, w = cam.shape
    y0, y1, x0, x1 = int(h * 0.15), int(h * 0.85), int(w * 0.15), int(w * 0.85)
    focus = float(cam[y0:y1, x0:x1].sum() / (float(cam.sum()) + 1e-6))
    ratio = focus / ((y1 - y0) * (x1 - x0) / float(h * w))
    if not has_positive_evidence:
        status = "WARNING_DIFFUSE_FOCUS"  # yedek harita gösteriliyor, kanıt sayılmaz
    elif ratio < 0.9:
        status = "WARNING_EDGE_FOCUS"
    elif ratio < 1.1:
        status = "WARNING_DIFFUSE_FOCUS"
    else:
        status = "PASS"
    return round(focus, 4), status


class GradCAMExplainer:
    """PyTorch forward/backward hook tabanlı gerçek Grad-CAM çıkarıcı."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

    def explain(
        self,
        input_tensor: torch.Tensor,
        rgb_image: np.ndarray,
        class_idx: int,
        class_name: str,
    ) -> GradCAMResult:
        """Verilen (1, 3, H, W) tensör ve hedef patoloji için Grad-CAM overlay üretir."""
        self.model.eval()
        self._activations = None
        self._gradients = None
        has_evidence = False

        def fwd_hook(_module, _inp, output):
            self._activations = output.detach()
            if output.requires_grad:
                output.register_hook(self._save_grad)

        handle = self.target_layer.register_forward_hook(fwd_hook)
        try:
            x = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            probs = torch.sigmoid(logits)[0]
            score = logits[0, class_idx]
            score.backward()

            prob_val = float(probs[class_idx].detach().cpu().item())

            if self._activations is not None and self._gradients is not None:
                acts = self._activations[0]  # (C, h, w)
                grads = self._gradients[0]  # (C, h, w)
                weights = grads.mean(dim=(1, 2), keepdim=True)  # Global Average Pooling
                cam_t = torch.relu((weights * acts).sum(dim=0))
                has_evidence = float(cam_t.max().item()) > 1e-8
                if not has_evidence:
                    # Eğitilmemiş ağırlıklarda tüm harita negatifse mutlak gradyan-aktivasyon enerjisi kullan
                    cam_t = (weights.abs() * acts.abs()).sum(dim=0)
                cam = cam_t.cpu().numpy()
            else:
                # Güvenli fallback: aktivasyon enerjisi
                cam = (
                    self._activations[0].abs().mean(dim=0).cpu().numpy()
                    if self._activations is not None
                    else np.zeros((7, 7), dtype=np.float32)
                )
        finally:
            handle.remove()

        h, w = rgb_image.shape[:2]
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam - cam_min) / (cam_max - cam_min)
        elif self._activations is not None:
            # Gradyan tamamen sabit/sıfırsa son evrişim aktivasyon enerjisini normalize et
            act_map = self._activations[0].abs().mean(dim=0).cpu().numpy()
            a_min, a_max = float(act_map.min()), float(act_map.max())
            cam_norm = (act_map - a_min) / (a_max - a_min + 1e-8)
        else:
            cam_norm = np.zeros_like(cam, dtype=np.float32)

        cam_resized = cv2.resize(cam_norm.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        heatmap_u8 = (cam_resized * 255.0).astype(np.uint8)

        # OpenCV JET colormap -> RGB
        heat_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        base_gray = rgb_image[:, :, 1] if rgb_image.ndim == 3 else rgb_image
        base_rgb = np.stack([base_gray, base_gray, base_gray], axis=-1)
        overlay_rgb = cv2.addWeighted(base_rgb, 0.58, heat_rgb, 0.42, 0)

        # Pik koordinatı ve merkez odak sağlamlık kontrolü (shortcut learning tespiti)
        py, px = np.unravel_index(int(np.argmax(cam_resized)), cam_resized.shape)
        peak_xy = (round(float(px) / max(w, 1), 3), round(float(py) / max(h, 1), 3))

        center_focus, sanity = center_focus_check(cam_resized, has_evidence)

        return GradCAMResult(
            target_class_idx=class_idx,
            target_class_name=class_name,
            probability=round(prob_val, 4),
            heatmap_u8=heatmap_u8,
            overlay_rgb=overlay_rgb,
            peak_xy_norm=peak_xy,
            center_focus_score=center_focus,
            sanity_status=sanity,
        )

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()
