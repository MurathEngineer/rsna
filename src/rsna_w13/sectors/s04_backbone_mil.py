"""IRIS S04 · Backbone & Attention (MIL) Sector (Derin Öğrenme Ekibi).

Sorumluluklar:
- RSNA 2026 Top-14 (+%20 sıçrama) çekirdek blokları:
  1. SliceAttentionMILHead: Seri içindeki 16-64 kesit üzerinde patolojiye özgü dikkat havuzlaması
  2. InBoxAttentionPool (Team Kangaroo 1. sıra): 3B ROI kutu örtüşmesi × exp(1x1 conv skoru)
  3. Test-Time Attention Sharpening (14. sıra / 2. Efficiency): tau=0.50 ile keskinleştirme
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def sharpen_attention_logits(
    slice_logits: np.ndarray,
    attn_scores: np.ndarray,
    tau: float = 0.50,
) -> np.ndarray:
    """14. Sıra (0.956) Test-Time Attention Temperature Sharpening (NumPy / inference).

    Args:
        slice_logits: (S, C) — S kesit, C=12 patoloji ham logitleri
        attn_scores:  (S, C) — Her kesitin her patoloji için dikkat skoru
        tau:          Dikkat sıcaklığı (eğitimde 1.0, testte 0.45-0.55 daha keskin odak)
    Returns:
        (C,) — Çalışma/seri düzeyinde ağırlıklı patoloji logitleri
    """
    tau = max(float(tau), 1e-3)
    scaled = attn_scores / tau
    scaled = scaled - scaled.max(axis=0, keepdims=True)
    w = np.exp(scaled)
    w = w / (w.sum(axis=0, keepdims=True) + 1e-8)
    return (w * slice_logits).sum(axis=0)


class SliceAttentionMILHead:
    """Patolojiye özgü Çoklu-Örnek Öğrenme (Per-Finding Slice Attention) bloğu.

    PyTorch varsa `to_torch()` ile uçtan uca (end-to-end) fine-tune edilebilir;
    NumPy ile hızlı V50-V61 ablasyon testlerinde doğrudan çalışır.
    """

    def __init__(self, in_dim: int, num_classes: int = 12, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.W_attn = (rng.standard_normal((in_dim, num_classes)) * 0.02).astype(np.float32)
        self.W_cls = (rng.standard_normal((in_dim, num_classes)) * 0.02).astype(np.float32)
        self.b_cls = np.zeros((num_classes,), dtype=np.float32)

    def forward_numpy(
        self,
        slice_feats: np.ndarray,
        tau: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(S, D) kesit özelliklerinden -> (C,) logit ve (S, C) dikkat ağırlıkları üretir."""
        attn_raw = slice_feats @ self.W_attn  # (S, C)
        scaled = (attn_raw / max(tau, 1e-3))
        scaled = scaled - scaled.max(axis=0, keepdims=True)
        weights = np.exp(scaled)
        weights = weights / (weights.sum(axis=0, keepdims=True) + 1e-8)
        pooled = weights.T @ slice_feats  # (C, D)
        logits = (pooled * self.W_cls.T).sum(axis=1) + self.b_cls
        return logits, weights


class InBoxAttentionPool:
    """Team Kangaroo (1. Sıra, 0.960) ROI Box Pooling + Sıfır-Başlatmalı In-Box Attention.

    Feature map üzerindeki her (h, w) hücresini patoloji k'nın ROI kutu örtüşmesiyle
    (overlap) ve sıfır-başlatmalı 1x1 skorla ağırlıklandırır:
        weight(k, s, y, x) ∝ overlap(k, s, y, x) * exp(score(k, s, y, x))
    """

    @staticmethod
    def pool_numpy(
        feat_maps: np.ndarray,
        roi_overlaps: np.ndarray,
        cell_scores: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Args:
            feat_maps:    (S, D, H, W) — S kesit, D kanal, HxW özellik haritası
            roi_overlaps: (C, S, H, W) — Her patoloji k için [0, 1] ROI kutu örtüşmesi
            cell_scores:  (C, S, H, W) — Opsiyonel 1x1 conv dikkat skoru (başlangıçta 0)
        Returns:
            (C, D) — Her patoloji k için kutu-odaklı özellik vektörü
        """
        c_dim = roi_overlaps.shape[0]
        d_dim = feat_maps.shape[1]
        if cell_scores is None:
            w_raw = roi_overlaps.astype(np.float32)
        else:
            s_clip = np.clip(cell_scores.astype(np.float32), -10.0, 10.0)
            w_raw = roi_overlaps.astype(np.float32) * np.exp(s_clip)

        out = np.zeros((c_dim, d_dim), dtype=np.float32)
        for k in range(c_dim):
            wk = w_raw[k]  # (S, H, W)
            denom = float(wk.sum())
            if denom < 1e-6:
                out[k] = feat_maps.mean(axis=(0, 2, 3))
            else:
                # (S, 1, H, W) * (S, D, H, W) -> sum over S, H, W -> (D,)
                out[k] = (wk[:, None, :, :] * feat_maps).sum(axis=(0, 2, 3)) / denom
        return out
